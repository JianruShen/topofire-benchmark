import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

F60 = Path("data/processed/f60")
MODELS_JSON = F60 / "frozen_models.json"
FEATURES = F60 / "fresh_features.parquet"
SELECTION = F60 / "selected_events.csv"
OUT_CSV = F60 / "fresh_event_metrics.csv"
OUT_JSON = F60 / "fresh_confirmation.json"

FROZEN_SHA256 = ("24c7d91c2ae09abdedca65046b357deac"
                 "1bdc2852482dc3ffe7d3ff4483034bc")

MODEL_FULL, MODEL_DENSE = "Full-9", "Dense-H0-16"
SHORT = {MODEL_FULL: "full9", MODEL_DENSE: "dense"}
FAMS = ["random", "block", "jitter"]
SCOPES = ["all"] + FAMS

N_EVENTS = 60
ROWS_PER_EVENT, ROWS_PER_FAMILY = 1080, 360
ALPHA = 0.05
N3_BAND_ALL = (0.615, 0.715)
N3_BAND_JITTER = (0.725, 0.825)
N4_BLOCK_MAX = 0.60
BOOT_RESAMPLES = 10000
BOOT_SEED = 12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_scores(model: dict, table: pd.DataFrame) -> np.ndarray:
    x = table[model["features"]].to_numpy(dtype=float)
    z = (x - np.array(model["scaler_mean"])) / np.array(
        model["scaler_scale"])
    lin = model["intercept"] + z @ np.array(model["coef"])
    return 1.0 / (1.0 + np.exp(-lin))


def event_metrics(lab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for eid, g in lab.groupby("event_id", sort=True):
        if len(g) != ROWS_PER_EVENT:
            sys.exit(f"[FATAL] {eid}: {len(g)} labeled rows != "
                     f"{ROWS_PER_EVENT}")
        row = {"event_id": eid}
        for scope in SCOPES:
            k = g if scope == "all" else g[g["family"] == scope]
            if scope != "all" and len(k) != ROWS_PER_FAMILY:
                sys.exit(f"[FATAL] {eid} {scope}: {len(k)} rows != "
                         f"{ROWS_PER_FAMILY}")
            for name, short in SHORT.items():
                row[f"auroc_{short}_{scope}"] = float(
                    roc_auc_score(k["y"], k[f"p_{short}"]))
            row[f"d_{scope}"] = (row[f"auroc_dense_{scope}"]
                                 - row[f"auroc_full9_{scope}"])
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_median_ci(d: np.ndarray, rng: np.random.Generator) -> list:
    idx = rng.integers(0, len(d), size=(BOOT_RESAMPLES, len(d)))
    med = np.median(d[idx], axis=1)
    return [float(np.quantile(med, 0.025)), float(np.quantile(med, 0.975))]


def evaluate(met: pd.DataFrame) -> dict:
    n = len(met)
    need = math.ceil(2 * n / 3)
    rng = np.random.default_rng(BOOT_SEED)

    def sign_block(scope: str) -> dict:
        d = met[f"d_{scope}"].to_numpy()
        return {"scope": scope,
                "n_positive": int((d > 0).sum()),
                "n_zero": int((d == 0).sum()),
                "n_negative": int((d < 0).sum()),
                "needed_positive": need,
                "wilcoxon_p": float(wilcoxon(d).pvalue),
                "median_d": float(np.median(d)),
                "median_d_ci95": bootstrap_median_ci(d, rng)}

    n1 = sign_block("all")
    n1["pass"] = bool(n1["n_positive"] >= need
                      and n1["wilcoxon_p"] < ALPHA)
    n2 = sign_block("jitter")
    n2["median_exceeds_n1"] = bool(n2["median_d"] > n1["median_d"])
    n2["pass"] = bool(n2["n_positive"] >= need
                      and n2["wilcoxon_p"] < ALPHA
                      and n2["median_exceeds_n1"])

    macro = {name: {scope: float(met[f"auroc_{short}_{scope}"].mean())
                    for scope in SCOPES}
             for name, short in SHORT.items()}
    f_all, f_jit = macro[MODEL_FULL]["all"], macro[MODEL_FULL]["jitter"]
    n3 = {"gating": False,
          "full9_macro_all": f_all, "band_all": list(N3_BAND_ALL),
          "in_band_all": bool(N3_BAND_ALL[0] <= f_all <= N3_BAND_ALL[1]),
          "full9_macro_jitter": f_jit,
          "band_jitter": list(N3_BAND_JITTER),
          "in_band_jitter": bool(N3_BAND_JITTER[0] <= f_jit
                                 <= N3_BAND_JITTER[1])}
    n3["holds"] = bool(n3["in_band_all"] and n3["in_band_jitter"])
    n4 = {"gating": False, "ceiling": N4_BLOCK_MAX,
          "full9_macro_block": macro[MODEL_FULL]["block"],
          "dense_macro_block": macro[MODEL_DENSE]["block"]}
    n4["holds"] = bool(n4["full9_macro_block"] <= N4_BLOCK_MAX
                       and n4["dense_macro_block"] <= N4_BLOCK_MAX)

    return {"n_events": n, "N1": n1, "N2": n2, "N3": n3, "N4": n4,
            "confirmed": bool(n1["pass"] and n2["pass"]),
            "macro_auroc": macro,
            "bootstrap": {"resamples": BOOT_RESAMPLES, "seed": BOOT_SEED,
                          "statistic": "median over events",
                          "interval": "percentile 2.5 to 97.5"}}


def main():
    got_sha = sha256_file(MODELS_JSON)
    if got_sha != FROZEN_SHA256:
        sys.exit(f"[FATAL] {MODELS_JSON} has sha256 {got_sha}, not the "
                 f"hash frozen in c07675a ({FROZEN_SHA256}).")
    with open(MODELS_JSON, "r", encoding="utf-8") as f:
        frozen = json.load(f)
    models = frozen["models"]
    print(f"[check] frozen_models.json matches the committed hash "
          f"{FROZEN_SHA256[:12]}...")

    need_cols = (["event_id", "ref_id", "family", "severity_idx",
                  "replicate", "is_reference"]
                 + models[MODEL_FULL]["features"]
                 + models[MODEL_DENSE]["features"])
    t = pd.read_parquet(FEATURES, columns=need_cols)
    lab = t[(~t["is_reference"])
            & t["severity_idx"].isin([0, 2, 3])].copy()
    lab["y"] = (lab["severity_idx"] >= 2).astype(int)

    sel_ids = set(pd.read_csv(SELECTION)["event_id"].astype(str))
    lab_ids = set(lab["event_id"].astype(str))
    if len(lab) != N_EVENTS * ROWS_PER_EVENT or len(lab_ids) != N_EVENTS:
        sys.exit(f"[FATAL] {len(lab)} labeled rows over {len(lab_ids)} "
                 f"events; expected {N_EVENTS * ROWS_PER_EVENT} over "
                 f"{N_EVENTS}")
    if lab_ids != sel_ids:
        sys.exit("[FATAL] events in fresh_features differ from the f60 "
                 "selection")
    if int(lab["ref_id"].min()) < 720:
        sys.exit("[FATAL] a cohort ref_id appears in the fresh layer")
    print(f"[check] labeled fresh rows={len(lab):,}  events={N_EVENTS}  "
          f"mild={int((lab['y'] == 0).sum()):,}  "
          f"severe={int((lab['y'] == 1).sum()):,}")

    for name, short in SHORT.items():
        lab[f"p_{short}"] = frozen_scores(models[name], lab)
    met = event_metrics(lab)
    res = evaluate(met)
    n1, n2, n3, n4 = res["N1"], res["N2"], res["N3"], res["N4"]
    macro = res["macro_auroc"]

    def verdict(flag: bool) -> str:
        return "PASS" if flag else "FAIL"

    def holds(flag: bool) -> str:
        return "HOLDS" if flag else "DOES NOT HOLD"

    cohort = frozen["anchors_lofo_macro_auroc"]
    print(f"\n=== F60 CONFIRMATION [Entry 12]: {res['n_events']} fresh "
          f"events, frozen models, scored once ===")
    print(f"{'macro AUROC on F60':<28}{'all':>8}{'random':>8}"
          f"{'block':>8}{'jitter':>8}")
    for name in (MODEL_FULL, MODEL_DENSE):
        print(f"  {name:<26}" + "".join(
            f"{macro[name][s]:>8.3f}" for s in SCOPES))
    for name in (MODEL_FULL, MODEL_DENSE):
        print(f"  {name + ' cohort LOFO':<26}" + "".join(
            f"{cohort[name][s]:>8.3f}" for s in SCOPES)
            + "   (reference only, not pooled)")

    def sign_line(tag: str, b: dict) -> str:
        return (f"{tag}: d > 0 in {b['n_positive']}/{res['n_events']} "
                f"(need >= {b['needed_positive']}); "
                f"Wilcoxon p = {b['wilcoxon_p']:.2e}; "
                f"median d = {b['median_d']:+.4f} "
                f"[{b['median_d_ci95'][0]:+.4f}, "
                f"{b['median_d_ci95'][1]:+.4f}]")

    print("\n" + sign_line("N1 overall", n1) + f"  -> {verdict(n1['pass'])}")
    print(sign_line("N2 jitter ", n2)
          + f"; median exceeds N1: {n2['median_exceeds_n1']}"
          + f"  -> {verdict(n2['pass'])}")
    print(f"N3 non-gating: Full-9 macro all {n3['full9_macro_all']:.3f} "
          f"in [{N3_BAND_ALL[0]}, {N3_BAND_ALL[1]}]: {n3['in_band_all']}; "
          f"jitter {n3['full9_macro_jitter']:.3f} in "
          f"[{N3_BAND_JITTER[0]}, {N3_BAND_JITTER[1]}]: "
          f"{n3['in_band_jitter']}  -> {holds(n3['holds'])}")
    print(f"N4 non-gating: block macro Full-9 "
          f"{n4['full9_macro_block']:.3f}, Dense "
          f"{n4['dense_macro_block']:.3f}; both <= {N4_BLOCK_MAX}: "
          f"{n4['holds']}  -> {holds(n4['holds'])}")
    if res["confirmed"]:
        print("\nVERDICT: dense grid CONFIRMED on fresh events "
              "(N1 and N2 both hold).")
    else:
        print("\nVERDICT: dense grid NOT CONFIRMED on fresh events. "
              "The paper keeps Full-9 [Entry 12, failure handling].")

    csv_text = met.to_csv(index=False)
    if OUT_CSV.exists():
        if OUT_CSV.read_text(encoding="utf-8") == csv_text:
            print(f"\n[frozen] {OUT_CSV} already exists and is IDENTICAL "
                  f"to this run; nothing written")
            return
        sys.exit(f"\n[FATAL] {OUT_CSV} already exists and DIFFERS from "
                 f"this run. Results are never overwritten; investigate "
                 f"and log before doing anything else.")
    payload = {
        "entry": "docs/amendments_log.md Entry 12",
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        **res,
        "cohort_lofo_macro_auroc_reference": cohort,
        "inputs_sha256": {
            "frozen_models.json": got_sha,
            "fresh_features.parquet": sha256_file(FEATURES),
            "selected_events.csv": sha256_file(SELECTION),
        },
        "versions": {"python": sys.version.split()[0],
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__},
    }
    OUT_CSV.write_text(csv_text, encoding="utf-8")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[done] {OUT_CSV}")
    print(f"[done] {OUT_JSON}")


if __name__ == "__main__":
    main()
