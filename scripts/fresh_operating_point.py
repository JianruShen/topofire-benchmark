import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
X60 = Path("data/processed/x60")
F60 = Path("data/processed/f60")
FEATURES = F60 / "fresh_features.parquet"
SELECTION = F60 / "selected_events.csv"
ENTRY13_JSON = F60 / "fresh_confirmation.json"
OUT_FROZEN = F60 / "frozen_operational.json"
OUT_CSV = F60 / "fresh_operating_events.csv"
OUT_JSON = F60 / "fresh_operating_point.json"

FULL9 = ["mst_med_over_s", "mst_q75_over_s", "mst_q90_over_s",
         "mst_max_over_s",
         "beta0_375_over_n", "beta0_750_over_n", "beta0_1500_over_n",
         "beta0_3000_over_n", "beta0_6000_over_n"]
DENSE_GRID_M = np.geomspace(187.5, 12000.0, 16)
DENSE = [f"dense_{e:.0f}" for e in DENSE_GRID_M]

KEYS = ["event_id", "ref_id", "family", "severity_idx", "replicate"]
FAMS = ["random", "block", "jitter"]
SCOPES = ["all"] + FAMS
LOGIT = dict(C=1.0, solver="lbfgs", max_iter=2000)
CLEAN_WEIGHT, REPLICATE_WEIGHT = 1.0, 0.1
QUANTILE = 0.95

MODEL_FULL, MODEL_DENSE = "Full-9", "Dense-H0-16"
MODELS = {MODEL_FULL: FULL9, MODEL_DENSE: DENSE}
SHORT = {MODEL_FULL: "full9", MODEL_DENSE: "dense"}

ANCHORS = {
    MODEL_FULL: {"clean_fpr": 0.057, "mild_fpr": 0.087,
                 "severe_tpr": 0.241},
    MODEL_DENSE: {"clean_fpr": 0.053, "mild_fpr": 0.086,
                  "severe_tpr": 0.301},
}
ANCHOR_TOL = 0.003

N_EVENTS = 60
CLEAN_PER_EVENT, MILD_PER_EVENT, SEVERE_PER_EVENT = 12, 360, 720
SEVERE_PER_FAMILY = 240
N_CLEAN = N_EVENTS * CLEAN_PER_EVENT
N_MILD = N_EVENTS * MILD_PER_EVENT
N_SEVERE = N_EVENTS * SEVERE_PER_EVENT
N_ROWS = N_CLEAN + N_MILD + N_SEVERE

ALPHA = 0.05
O4_BAND = (0.025, 0.100)
SMALL_REF_SIZE = 60
BOOT_RESAMPLES = 10000
BOOT_SEED = 14


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["git", *args], cwd=ROOT,
                              capture_output=True, text=True)
    except FileNotFoundError:
        sys.exit("[FATAL] git is not available, so the commit state of "
                 "this script cannot be checked")


def require_committed(path: Path) -> str:
    rel = path.resolve().relative_to(ROOT).as_posix()
    tracked = git("ls-files", "--error-unmatch", rel).returncode == 0
    clean = git("diff", "--quiet", "HEAD", "--", rel).returncode == 0
    if not (tracked and clean):
        sys.exit(f"[FATAL] {rel} is not committed in its current form. "
                 f"Commit it first, then run it. The commit fixes the "
                 f"criteria before the fresh events are scored.")
    return git("log", "-1", "--format=%H %cI", "--", rel).stdout.strip()


def operational_rows(t: pd.DataFrame) -> pd.DataFrame:
    ref = t["is_reference"].to_numpy()
    keep = ref | t["severity_idx"].isin([0, 2, 3]).to_numpy()
    op = t[keep].copy()
    ref = op["is_reference"].to_numpy()
    op["y"] = np.where(ref, 0, (op["severity_idx"] >= 2).astype(int))
    op["w"] = np.where(ref, CLEAN_WEIGHT, REPLICATE_WEIGHT)
    return op


def check_counts(op: pd.DataFrame, what: str) -> None:
    ref = op["is_reference"].to_numpy()
    n_clean = int(ref.sum())
    n_severe = int(op["y"].sum())
    n_mild = len(op) - n_clean - n_severe
    if (len(op), n_clean, n_mild, n_severe) != (N_ROWS, N_CLEAN, N_MILD,
                                                N_SEVERE):
        sys.exit(f"[FATAL] {what}: rows/clean/mild/severe = {len(op)}/"
                 f"{n_clean}/{n_mild}/{n_severe}, expected {N_ROWS}/"
                 f"{N_CLEAN}/{N_MILD}/{N_SEVERE}")
    if op["event_id"].nunique() != N_EVENTS:
        sys.exit(f"[FATAL] {what}: {op['event_id'].nunique()} events != "
                 f"{N_EVENTS}")
    if not np.isfinite(op[FULL9 + DENSE].to_numpy(dtype=float)).all():
        sys.exit(f"[FATAL] {what}: non-finite feature values")
    print(f"[check] {what}: rows={len(op):,}  clean={n_clean}  "
          f"mild={n_mild:,}  severe={n_severe:,}  events={N_EVENTS}")


def load_cohort() -> pd.DataFrame:
    on = KEYS + ["is_reference"]
    scored = pd.read_parquet(X60 / "scored_table.parquet",
                             columns=on + FULL9)
    regen = pd.read_parquet(X60 / "exp5_regen_features.parquet")
    missing = [c for c in DENSE if c not in regen.columns]
    if missing:
        sys.exit(f"[FATAL] dense columns missing from regen table: "
                 f"{missing}")
    t = scored.merge(regen[on + DENSE], on=on, how="inner",
                     validate="one_to_one")
    op = operational_rows(t)
    check_counts(op, "operational cohort rows")
    return op


def fit(train: pd.DataFrame, cols: list):
    scaler = StandardScaler().fit(train[cols])
    model = LogisticRegression(**LOGIT).fit(
        scaler.transform(train[cols]), train["y"],
        sample_weight=train["w"])
    return scaler, model


def lofo_rates(op: pd.DataFrame, cols: list) -> dict:
    tot = {k: 0 for k in ["clean_fp", "n_clean", "mild_fp", "n_mild",
                          "sev_tp", "n_sev"]
           + [f"tp_{f}" for f in FAMS] + [f"n_{f}" for f in FAMS]}
    for held in sorted(op["event_id"].unique()):
        tr, te = op[op["event_id"] != held], op[op["event_id"] == held]
        scaler, model = fit(tr, cols)
        s_tr = model.predict_proba(scaler.transform(tr[cols]))[:, 1]
        s_te = model.predict_proba(scaler.transform(te[cols]))[:, 1]
        thr = np.quantile(s_tr[tr["is_reference"].to_numpy()], QUANTILE)
        flag = s_te > thr
        clean = te["is_reference"].to_numpy()
        sev = (te["y"] == 1).to_numpy()
        mild = ~clean & ~sev
        tot["clean_fp"] += int(flag[clean].sum())
        tot["n_clean"] += int(clean.sum())
        tot["mild_fp"] += int(flag[mild].sum())
        tot["n_mild"] += int(mild.sum())
        tot["sev_tp"] += int(flag[sev].sum())
        tot["n_sev"] += int(sev.sum())
        for fam in FAMS:
            k = sev & (te["family"] == fam).to_numpy()
            tot[f"tp_{fam}"] += int(flag[k].sum())
            tot[f"n_{fam}"] += int(k.sum())
    out = {"clean_fpr": tot["clean_fp"] / tot["n_clean"],
           "mild_fpr": tot["mild_fp"] / tot["n_mild"],
           "severe_tpr": tot["sev_tp"] / tot["n_sev"]}
    for fam in FAMS:
        out[f"severe_tpr_{fam}"] = tot[f"tp_{fam}"] / tot[f"n_{fam}"]
    return {k: float(v) for k, v in out.items()}


def frozen_scores(model: dict, table: pd.DataFrame) -> np.ndarray:
    x = table[model["features"]].to_numpy(dtype=float)
    z = (x - np.array(model["scaler_mean"])) / np.array(
        model["scaler_scale"])
    lin = model["intercept"] + z @ np.array(model["coef"])
    return 1.0 / (1.0 + np.exp(-lin))


def freeze(op: pd.DataFrame, cols: list) -> dict:
    scaler, model = fit(op, cols)
    frozen = {
        "features": list(cols),
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "coef": [float(v) for v in model.coef_[0]],
        "intercept": float(model.intercept_[0]),
    }
    p_manual = frozen_scores(frozen, op)
    p_sklearn = model.predict_proba(scaler.transform(op[cols]))[:, 1]
    gap = float(np.abs(p_manual - p_sklearn).max())
    if gap > 1e-9:
        sys.exit(f"[FATAL] exported parameters do not reproduce sklearn "
                 f"probabilities (max gap {gap:.2e})")
    s_clean = p_manual[op["is_reference"].to_numpy()]
    frozen["threshold"] = float(np.quantile(s_clean, QUANTILE))
    frozen["cohort_clean_flagged"] = int(
        (s_clean > frozen["threshold"]).sum())
    return frozen


def load_fresh() -> pd.DataFrame:
    need = KEYS + ["is_reference", "n_points"] + FULL9 + DENSE
    op = operational_rows(pd.read_parquet(FEATURES, columns=need))
    check_counts(op, "operational fresh rows")
    sel_ids = set(pd.read_csv(SELECTION)["event_id"].astype(str))
    if set(op["event_id"].astype(str)) != sel_ids:
        sys.exit("[FATAL] events in fresh_features differ from the f60 "
                 "selection")
    if int(op["ref_id"].min()) < 720:
        sys.exit("[FATAL] a cohort ref_id appears in the fresh layer")
    return op


def event_table(op: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for eid, g in op.groupby("event_id", sort=True):
        clean = g["is_reference"].to_numpy()
        sev = (g["y"] == 1).to_numpy()
        mild = ~clean & ~sev
        fam = {f: sev & (g["family"] == f).to_numpy() for f in FAMS}
        fam["all"] = sev
        counts = (int(clean.sum()), int(mild.sum()), int(sev.sum()))
        if counts != (CLEAN_PER_EVENT, MILD_PER_EVENT, SEVERE_PER_EVENT):
            sys.exit(f"[FATAL] {eid}: clean/mild/severe rows {counts}")
        for f in FAMS:
            if int(fam[f].sum()) != SEVERE_PER_FAMILY:
                sys.exit(f"[FATAL] {eid} {f}: {int(fam[f].sum())} severe "
                         f"rows != {SEVERE_PER_FAMILY}")
        row = {"event_id": eid,
               "ref_size_median": float(g.loc[clean, "n_points"].median())}
        for short in SHORT.values():
            flag = g[f"flag_{short}"].to_numpy()
            mflag = g[f"mflag_{short}"].to_numpy()
            row[f"clean_fp_{short}"] = int(flag[clean].sum())
            row[f"mild_fp_{short}"] = int(flag[mild].sum())
            row[f"mclean_fp_{short}"] = int(mflag[clean].sum())
            for scope in SCOPES:
                row[f"tp_{short}_{scope}"] = int(flag[fam[scope]].sum())
                row[f"mtp_{short}_{scope}"] = int(mflag[fam[scope]].sum())
        row["dstar_all"] = (row["mtp_dense_all"] - row["mtp_full9_all"]
                            ) / SEVERE_PER_EVENT
        row["dstar_jitter"] = (row["mtp_dense_jitter"]
                               - row["mtp_full9_jitter"]
                               ) / SEVERE_PER_FAMILY
        row["dfrozen_all"] = (row["tp_dense_all"] - row["tp_full9_all"]
                              ) / SEVERE_PER_EVENT
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_median_ci(d: np.ndarray, rng: np.random.Generator) -> list:
    idx = rng.integers(0, len(d), size=(BOOT_RESAMPLES, len(d)))
    med = np.median(d[idx], axis=1)
    return [float(np.quantile(med, 0.025)), float(np.quantile(med, 0.975))]


def signed_rank_p(d: np.ndarray) -> float:
    if not np.any(d != 0):
        return 1.0
    return float(wilcoxon(d).pvalue)


def evaluate(ev: pd.DataFrame) -> dict:
    n = len(ev)
    need = math.ceil(2 * n / 3)
    rng = np.random.default_rng(BOOT_SEED)

    def sign_block(col: str, with_ci: bool) -> dict:
        d = ev[col].to_numpy(dtype=float)
        out = {"n_positive": int((d > 0).sum()),
               "n_zero": int((d == 0).sum()),
               "n_negative": int((d < 0).sum()),
               "needed_positive": need,
               "wilcoxon_p": signed_rank_p(d),
               "median_d": float(np.median(d))}
        if with_ci:
            out["median_d_ci95"] = bootstrap_median_ci(d, rng)
        return out

    o1 = sign_block("dstar_all", True)
    o1["pass"] = bool(o1["n_positive"] >= need
                      and o1["wilcoxon_p"] < ALPHA)
    o2 = sign_block("dstar_jitter", True)
    o2["median_exceeds_o1"] = bool(o2["median_d"] > o1["median_d"])
    o2["pass"] = bool(o2["n_positive"] >= need
                      and o2["wilcoxon_p"] < ALPHA
                      and o2["median_exceeds_o1"])

    def pooled(prefix: str, short: str) -> dict:
        out = {"severe_tpr": float(ev[f"{prefix}_{short}_all"].sum()
                                   / (n * SEVERE_PER_EVENT))}
        for fam in FAMS:
            out[f"severe_tpr_{fam}"] = float(
                ev[f"{prefix}_{short}_{fam}"].sum()
                / (n * SEVERE_PER_FAMILY))
        return out

    frozen, matched = {}, {}
    for name, short in SHORT.items():
        frozen[name] = {
            "clean_flagged": int(ev[f"clean_fp_{short}"].sum()),
            "clean_fpr": float(ev[f"clean_fp_{short}"].sum()
                               / (n * CLEAN_PER_EVENT)),
            "mild_fpr": float(ev[f"mild_fp_{short}"].sum()
                              / (n * MILD_PER_EVENT)),
            **pooled("tp", short)}
        matched[name] = {
            "clean_flagged": int(ev[f"mclean_fp_{short}"].sum()),
            **pooled("mtp", short)}

    gain = frozen[MODEL_DENSE]["severe_tpr"] - frozen[MODEL_FULL][
        "severe_tpr"]
    change = frozen[MODEL_DENSE]["clean_fpr"] - frozen[MODEL_FULL][
        "clean_fpr"]
    o3 = {"severe_tpr_gain": float(gain), "clean_fpr_change": float(change),
          "pass": bool(gain > change)}
    o4 = {"gating": False, "band": list(O4_BAND)}
    for name in SHORT:
        o4[name] = bool(O4_BAND[0] <= frozen[name]["clean_fpr"]
                        <= O4_BAND[1])
    o4["holds"] = bool(o4[MODEL_FULL] and o4[MODEL_DENSE])

    small = ev["ref_size_median"] <= SMALL_REF_SIZE
    by_size = {}
    for label, mask in (("small", small), ("other", ~small)):
        k = int(mask.sum())
        by_size[label] = {"n_events": k}
        for name, short in SHORT.items():
            by_size[label][name] = (
                float(ev.loc[mask, f"clean_fp_{short}"].sum()
                      / (k * CLEAN_PER_EVENT)) if k else None)

    return {"n_events": n, "O1": o1, "O2": o2, "O3": o3, "O4": o4,
            "confirmed": bool(o1["pass"] and o2["pass"] and o3["pass"]),
            "frozen_thresholds": frozen,
            "matched_thresholds": matched,
            "frozen_event_counts": sign_block("dfrozen_all", False),
            "clean_fpr_by_size": {"small_means_median_reference_size_"
                                  "at_most": SMALL_REF_SIZE, **by_size},
            "bootstrap": {"resamples": BOOT_RESAMPLES, "seed": BOOT_SEED,
                          "statistic": "median over events",
                          "interval": "percentile 2.5 to 97.5"}}


def write_once(path: Path, text: str) -> bool:
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            print(f"[frozen] {path} already exists and is IDENTICAL to "
                  f"this run; nothing written")
            return True
        sys.exit(f"[FATAL] {path} already exists and DIFFERS from this "
                 f"run. Outputs are never overwritten; investigate "
                 f"before doing anything else.")
    path.write_text(text, encoding="utf-8")
    print(f"[done] {path}")
    return False


def main():
    if not os.path.samefile(Path.cwd(), ROOT):
        sys.exit(f"[FATAL] run this script from the repository root "
                 f"{ROOT}")
    commit = require_committed(Path(__file__))
    print(f"[git] this script is committed and unmodified: {commit}")

    cohort = load_cohort()
    lofo = {}
    for name, cols in MODELS.items():
        got = lofo[name] = lofo_rates(cohort, cols)
        print(f"[anchor] {name:<12} cohort LOFO  clean FPR "
              f"{got['clean_fpr']:.4f}  mild FPR {got['mild_fpr']:.4f}  "
              f"severe TPR {got['severe_tpr']:.4f}  (random "
              f"{got['severe_tpr_random']:.4f}  block "
              f"{got['severe_tpr_block']:.4f}  jitter "
              f"{got['severe_tpr_jitter']:.4f})")
        for key, want in ANCHORS[name].items():
            if abs(got[key] - want) > ANCHOR_TOL:
                sys.exit(f"[FATAL] {name} {key}: {got[key]:.4f} is "
                         f"outside {want} +/- {ANCHOR_TOL}; the inputs do "
                         f"not match the reported cohort results. No f60 "
                         f"row has been scored.")
    print(f"[check] all anchors within {ANCHOR_TOL} of the reported "
          f"cohort numbers")

    models = {name: freeze(cohort, cols) for name, cols in MODELS.items()}
    for name, m in models.items():
        print(f"[frozen] {name:<12} threshold {m['threshold']:.6f}  "
              f"cohort clean flagged {m['cohort_clean_flagged']}/{N_CLEAN}")
    frozen_payload = {
        "record": "scripts/30_fresh_operating_point.py, docstring",
        "task": "operational: clean references and mild corruptions "
                "are negatives, severe corruptions are positives",
        "scoring_rule": "z = (x - scaler_mean) / scaler_scale; "
                        "p = 1 / (1 + exp(-(intercept + sum(coef * z)))); "
                        "flag when p > threshold",
        "threshold_rule": f"numpy.quantile of the {N_CLEAN} cohort clean "
                          f"scores at {QUANTILE}",
        "training": {"rows": N_ROWS, "events": N_EVENTS,
                     "n_clean": N_CLEAN, "n_mild": N_MILD,
                     "n_severe": N_SEVERE, "clean_weight": CLEAN_WEIGHT,
                     "replicate_weight": REPLICATE_WEIGHT},
        "logit": {"penalty": "l2", **LOGIT},
        "inputs_sha256": {
            "scored_table.parquet":
                sha256_file(X60 / "scored_table.parquet"),
            "exp5_regen_features.parquet":
                sha256_file(X60 / "exp5_regen_features.parquet"),
        },
        "cohort_lofo_operating_point": lofo,
        "versions": {"python": sys.version.split()[0],
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__},
        "models": models,
    }
    write_once(OUT_FROZEN,
               json.dumps(frozen_payload, indent=2, sort_keys=True) + "\n")
    frozen_sha = sha256_file(OUT_FROZEN)
    print(f"[sha256] {frozen_sha}  {OUT_FROZEN.name}")

    features_sha = sha256_file(FEATURES)
    with open(ENTRY13_JSON, "r", encoding="utf-8") as f:
        entry13_sha = json.load(f)["inputs_sha256"][
            "fresh_features.parquet"]
    if features_sha != entry13_sha:
        sys.exit(f"[FATAL] {FEATURES} is not the file that Entry 13 "
                 f"scored (sha256 {features_sha})")
    fresh = load_fresh()
    print("[check] fresh_features.parquet is the file that Entry 13 "
          "scored")

    matched = {}
    for name, short in SHORT.items():
        score = frozen_scores(models[name], fresh)
        clean = fresh["is_reference"].to_numpy()
        matched[name] = float(np.quantile(score[clean], QUANTILE))
        fresh[f"flag_{short}"] = score > models[name]["threshold"]
        fresh[f"mflag_{short}"] = score > matched[name]
    ev = event_table(fresh)
    res = evaluate(ev)
    o1, o2, o3, o4 = res["O1"], res["O2"], res["O3"], res["O4"]
    fz, mt = res["frozen_thresholds"], res["matched_thresholds"]

    def verdict(flag: bool) -> str:
        return "PASS" if flag else "FAIL"

    def rate_row(label: str, r: dict, with_fpr: bool) -> str:
        head = (f"{r['clean_fpr']:>10.4f}{r['mild_fpr']:>10.4f}"
                if with_fpr else " " * 20)
        return (f"  {label:<28}{head}{r['severe_tpr']:>12.4f}"
                + "".join(f"{r[f'severe_tpr_{f}']:>9.4f}" for f in FAMS))

    print(f"\n=== F60 OPERATING POINT: {res['n_events']} fresh events, "
          f"frozen models and thresholds, scored once ===")
    print(f"  {'':<28}{'clean FPR':>10}{'mild FPR':>10}"
          f"{'severe TPR':>12}{'random':>9}{'block':>9}{'jitter':>9}")
    print("at the frozen thresholds")
    for name in SHORT:
        print(rate_row(name, fz[name], True))
    for name in SHORT:
        print(rate_row(name + " cohort LOFO", lofo[name], True)
              + "   (reference only)")
    print(f"at the matched thresholds, clean flagged "
          f"{mt[MODEL_FULL]['clean_flagged']}/{N_CLEAN} and "
          f"{mt[MODEL_DENSE]['clean_flagged']}/{N_CLEAN}")
    for name in SHORT:
        print(rate_row(name, mt[name], False))

    def sign_line(tag: str, b: dict) -> str:
        return (f"{tag}: d* > 0 in {b['n_positive']}/{res['n_events']} "
                f"(need >= {b['needed_positive']}); "
                f"Wilcoxon p = {b['wilcoxon_p']:.2e}; "
                f"median d* = {b['median_d']:+.4f} "
                f"[{b['median_d_ci95'][0]:+.4f}, "
                f"{b['median_d_ci95'][1]:+.4f}]")

    print("\n" + sign_line("O1 matched overall", o1)
          + f"  -> {verdict(o1['pass'])}")
    print(sign_line("O2 matched jitter ", o2)
          + f"; median exceeds O1: {o2['median_exceeds_o1']}"
          + f"  -> {verdict(o2['pass'])}")
    print(f"O3 frozen thresholds: severe TPR gain "
          f"{o3['severe_tpr_gain']:+.4f} against clean FPR change "
          f"{o3['clean_fpr_change']:+.4f}  -> {verdict(o3['pass'])}")
    print(f"O4 non-gating: clean FPR Full-9 "
          f"{fz[MODEL_FULL]['clean_fpr']:.4f}, Dense "
          f"{fz[MODEL_DENSE]['clean_fpr']:.4f}; both in "
          f"[{O4_BAND[0]:.3f}, {O4_BAND[1]:.3f}]: {o4['holds']}  -> "
          f"{'HOLDS' if o4['holds'] else 'DOES NOT HOLD'}")
    fe = res["frozen_event_counts"]
    print(f"descriptive: at the frozen thresholds Dense has the higher "
          f"severe TPR in {fe['n_positive']}/{res['n_events']} events, "
          f"lower in {fe['n_negative']}, equal in {fe['n_zero']}")
    bs = res["clean_fpr_by_size"]
    for label, text in (("small", f"events with median reference size "
                                  f"<= {SMALL_REF_SIZE}"),
                        ("other", "all other events")):
        b = bs[label]
        if b["n_events"]:
            print(f"descriptive: clean FPR at the frozen thresholds, "
                  f"{text} (n={b['n_events']}): Full-9 "
                  f"{b[MODEL_FULL]:.4f}, Dense {b[MODEL_DENSE]:.4f}")
    if res["confirmed"]:
        print("\nVERDICT: operating point CONFIRMED on fresh events "
              "(O1, O2 and O3 hold).")
    else:
        print("\nVERDICT: operating point NOT CONFIRMED on fresh events. "
              "The paper reports the measured rates and claims no "
              "operational gain.")

    print()
    if write_once(OUT_CSV, ev.to_csv(index=False)) and OUT_JSON.exists():
        return
    payload = {
        "record": "scripts/30_fresh_operating_point.py, docstring",
        "script_commit": commit,
        "head_at_run": git("rev-parse", "HEAD").stdout.strip(),
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        **res,
        "matched_threshold_values": matched,
        "frozen_threshold_values": {name: m["threshold"]
                                    for name, m in models.items()},
        "cohort_lofo_operating_point_reference": lofo,
        "inputs_sha256": {
            "frozen_operational.json": frozen_sha,
            "fresh_features.parquet": features_sha,
            "selected_events.csv": sha256_file(SELECTION),
        },
        "versions": {"python": sys.version.split()[0],
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[done] {OUT_JSON}")


if __name__ == "__main__":
    main()
