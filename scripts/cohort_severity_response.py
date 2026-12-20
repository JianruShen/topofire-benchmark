import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

X60 = Path("data/processed/x60")
REGEN = X60 / "exp5_regen_features.parquet"
SCORED = X60 / "scored_table.parquet"
VARIANTS = X60 / "exp5_variant_metrics.csv"
ABLATION = X60 / "exp4_ablation.csv"
SEVERITY = X60 / "exp4_severity_scores.csv"
TRANSFER = X60 / "exp4_family_transfer.csv"
OUT_CSV = X60 / "exp8_severity_response.csv"
OUT_JSON = X60 / "exp8_severity_response.json"

KEYS = ["event_id", "ref_id", "family", "severity_idx", "replicate"]
FULL9 = ["mst_med_over_s", "mst_q75_over_s", "mst_q90_over_s",
         "mst_max_over_s", "beta0_375_over_n", "beta0_750_over_n",
         "beta0_1500_over_n", "beta0_3000_over_n", "beta0_6000_over_n"]
DENSE = [f"dense_{e:.0f}" for e in np.geomspace(187.5, 12000.0, 16)]
MODELS = {"full9": FULL9, "dense": DENSE}
NAMES = {"full9": "Full-9", "dense": "Dense-H0-16"}
FAMS = ["random", "block", "jitter"]
SCOPES = ["all"] + FAMS
LEVELS = [1, 2, 3, 4]
N_EVENTS, N_REFS, N_ROWS, N_LABELLED = 60, 720, 87120, 64800
REFS_PER_EVENT = 12
LOGIT = dict(C=1.0, solver="lbfgs", max_iter=2000)
HOOK_TOL = 1e-6


def write_once(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            print(f"[frozen] {path} already exists and is IDENTICAL to "
                  f"this run; nothing written")
            return
        sys.exit(f"[FATAL] {path} already exists and DIFFERS from this "
                 f"run. Outputs are never overwritten; investigate "
                 f"before doing anything else.")
    path.write_text(text, encoding="utf-8")
    print(f"[done] {path}")


def load() -> pd.DataFrame:
    regen = pd.read_parquet(REGEN, columns=KEYS + ["is_reference"] + DENSE)
    scored = pd.read_parquet(SCORED, columns=KEYS + FULL9)
    t = regen.merge(scored, on=KEYS, how="left", validate="one_to_one")
    if len(t) != N_ROWS or t[FULL9 + DENSE].isna().any().any():
        sys.exit("[FATAL] the two cohort feature tables do not align")
    if int(t["is_reference"].sum()) != N_REFS:
        sys.exit(f"[FATAL] {int(t['is_reference'].sum())} references "
                 f"!= {N_REFS}")
    if t["event_id"].nunique() != N_EVENTS:
        sys.exit(f"[FATAL] {t['event_id'].nunique()} events != {N_EVENTS}")
    corrupted = t[~t["is_reference"]]
    if set(corrupted["family"].unique()) != set(FAMS):
        sys.exit(f"[FATAL] unexpected families "
                 f"{sorted(corrupted['family'].unique())}")
    if sorted(corrupted["severity_idx"].unique()) != [0, 1, 2, 3]:
        sys.exit("[FATAL] unexpected severity levels")
    t["labelled"] = (~t["is_reference"]) & t["severity_idx"].isin([0, 2, 3])
    t["y"] = (t["severity_idx"] >= 2).astype(int)
    if int(t["labelled"].sum()) != N_LABELLED:
        sys.exit(f"[FATAL] {int(t['labelled'].sum())} labelled rows "
                 f"!= {N_LABELLED}")
    return t


def fit(tr: pd.DataFrame, cols: list):
    sc = StandardScaler().fit(tr[cols])
    m = LogisticRegression(**LOGIT).fit(
        sc.transform(tr[cols]), tr["y"],
        sample_weight=np.full(len(tr), 0.1))
    return sc, m


def score(model, te: pd.DataFrame, cols: list) -> np.ndarray:
    sc, m = model
    return m.predict_proba(sc.transform(te[cols]))[:, 1]


def run(t: pd.DataFrame):
    lab = t[t["labelled"]]
    events = sorted(t["event_id"].unique())
    rows, long_rows, t0 = [], [], time.time()
    for i, held in enumerate(events, start=1):
        tr = lab[lab["event_id"] != held]
        te = t[t["event_id"] == held]
        te_lab = te[te["labelled"]]
        row = {"event_id": held}
        for key, cols in MODELS.items():
            model = fit(tr, cols)
            s = pd.Series(score(model, te, cols), index=te.index)
            y = te_lab["y"].to_numpy()
            s_lab = s[te_lab.index].to_numpy()
            row[f"{key}_auroc_all"] = roc_auc_score(y, s_lab)
            for fam in FAMS:
                mk = (te_lab["family"] == fam).to_numpy()
                row[f"{key}_auroc_{fam}"] = roc_auc_score(y[mk], s_lab[mk])

            refs = te[te["is_reference"]]
            if len(refs) != REFS_PER_EVENT:
                sys.exit(f"[FATAL] {held} has {len(refs)} references")
            clean = s[refs.index]
            row[f"{key}_clean"] = float(clean.mean())
            for ref_id, v in zip(refs["ref_id"], clean):
                long_rows.append((key, held, int(ref_id), "clean", 0,
                                  float(v)))
            corr = te[~te["is_reference"]].assign(score=s)
            med = (corr.groupby(["ref_id", "family", "severity_idx"])
                   ["score"].median().unstack("severity_idx"))
            for (ref_id, fam), r in med.iterrows():
                for k in LEVELS:
                    long_rows.append((key, held, int(ref_id), fam, k,
                                      float(r[k - 1])))
            for fam in FAMS:
                m4 = med.xs(fam, level="family").to_numpy()
                if m4.shape != (REFS_PER_EVENT, 4):
                    sys.exit(f"[FATAL] {held} {fam}: grid {m4.shape}")
                for k in LEVELS:
                    row[f"{key}_{fam}_L{k}"] = float(m4[:, k - 1].mean())
                between = (m4[:, 0] <= m4[:, 1]) & (m4[:, 1] <= m4[:, 2])
                row[f"{key}_{fam}_n_between"] = int(between.sum())
                row[f"{key}_{fam}_n_monotone"] = int(
                    (between & (m4[:, 2] <= m4[:, 3])).sum())

            for fam in FAMS:
                unseen = fit(tr[tr["family"] != fam], cols)
                te_fam = te_lab[te_lab["family"] == fam]
                row[f"{key}_unseen_{fam}"] = roc_auc_score(
                    te_fam["y"].to_numpy(), score(unseen, te_fam, cols))
        rows.append(row)
        if i % 10 == 0:
            print(f"  fold {i}/{N_EVENTS} done, "
                  f"{time.time() - t0:.0f} s", flush=True)
    long = pd.DataFrame(long_rows, columns=["model", "event_id", "ref_id",
                                            "family", "lam", "score"])
    return pd.DataFrame(rows), long


def check_hooks(res: pd.DataFrame, long: pd.DataFrame) -> dict:
    mine = res.set_index("event_id")
    gaps = {}

    v = pd.read_csv(VARIANTS)
    v = v[v["variant"] == "Dense-H0-16"].set_index("event_id")
    a = pd.read_csv(ABLATION)
    a = a[a["variant"] == "Full-9"].set_index("event_id")
    for name, key, ref in [("dense_auroc_vs_exp5_variant_metrics",
                            "dense", v),
                           ("full9_auroc_vs_exp4_ablation", "full9", a)]:
        if len(ref) != N_EVENTS:
            sys.exit(f"[FATAL] hook {name}: {len(ref)} rows")
        gaps[name] = max(
            float((mine[f"{key}_auroc_{s}"]
                   - ref.loc[mine.index, f"auroc_{s}"]).abs().max())
            for s in SCOPES)

    stored = pd.read_csv(SEVERITY)
    f9 = long[long["model"] == "full9"]
    j = f9.merge(stored, on=["event_id", "ref_id", "family", "lam"],
                 how="outer", validate="one_to_one")
    if len(j) != len(stored) or j[["score", "risk"]].isna().any().any():
        sys.exit("[FATAL] hook severity: the keys do not align")
    gaps["full9_scores_vs_exp4_severity_scores"] = float(
        (j["score"] - j["risk"]).abs().max())

    tr = pd.read_csv(TRANSFER)
    worst = 0.0
    for fam in FAMS:
        ref = tr[tr["held_family"] == fam].set_index("event_id")["auroc"]
        if len(ref) != N_EVENTS:
            sys.exit(f"[FATAL] hook transfer: {len(ref)} rows for {fam}")
        worst = max(worst, float(
            (mine[f"full9_unseen_{fam}"] - ref.loc[mine.index])
            .abs().max()))
    gaps["full9_unseen_vs_exp4_family_transfer"] = worst

    for name, gap in gaps.items():
        if not gap <= HOOK_TOL:
            sys.exit(f"[FATAL] hook {name} failed (max gap {gap:.2e})")
    return gaps


def summarize(res: pd.DataFrame, key: str) -> dict:
    out = {"macro_auroc": {s: float(res[f"{key}_auroc_{s}"].mean())
                           for s in SCOPES},
           "mean_score_clean": float(res[f"{key}_clean"].mean()),
           "mean_score": {}, "share_level2_between": {},
           "share_monotone": {}, "n_events_level4_above_level1": {},
           "n_events_level2_between": {}, "unseen_family": {}}
    for fam in FAMS:
        lv = [res[f"{key}_{fam}_L{k}"] for k in LEVELS]
        out["mean_score"][fam] = [float(x.mean()) for x in lv]
        out["share_level2_between"][fam] = float(
            res[f"{key}_{fam}_n_between"].sum() / N_REFS)
        out["share_monotone"][fam] = float(
            res[f"{key}_{fam}_n_monotone"].sum() / N_REFS)
        out["n_events_level4_above_level1"][fam] = int(
            (lv[3] > lv[0]).sum())
        out["n_events_level2_between"][fam] = int(
            ((lv[0] < lv[1]) & (lv[1] < lv[2])).sum())
        seen = res[f"{key}_auroc_{fam}"]
        unseen = res[f"{key}_unseen_{fam}"]
        out["unseen_family"][fam] = {
            "unseen": float(unseen.mean()), "seen": float(seen.mean()),
            "n_events_unseen_above_half": int((unseen > 0.5).sum())}
    return out


def main():
    t = load()
    print(f"[data] {len(t):,} cohort rows, {N_EVENTS} events, "
          f"{N_REFS} references, {int(t['labelled'].sum()):,} labelled")
    res, long = run(t)
    gaps = check_hooks(res, long)
    for name, gap in gaps.items():
        print(f"[hook] {name}: max gap {gap:.2e}")

    summary = {"n_events": N_EVENTS, "n_references": N_REFS,
               "logit_settings": LOGIT, "hook_max_gaps": gaps,
               "models": {NAMES[k]: summarize(res, k) for k in MODELS},
               "versions": {"python": platform.python_version(),
                            "numpy": np.__version__,
                            "pandas": pd.__version__,
                            "sklearn": sklearn.__version__}}

    for key in ["dense", "full9"]:
        s = summary["models"][NAMES[key]]
        print(f"\n=== {NAMES[key]}, cohort, leave-one-event-out, macro "
              f"AUROC {s['macro_auroc']['all']:.3f} ===")
        print(f"  A. mean score, clean references: "
              f"{s['mean_score_clean']:.3f}")
        print(f"  {'family':<8}{'L1':>7}{'L2':>7}{'L3':>7}{'L4':>7}"
              f"{'s1<=s2<=s3':>13}{'monotone':>10}{'L4>L1':>9}"
              f"{'L2 between':>12}")
        for fam in FAMS:
            ms = s["mean_score"][fam]
            print(f"  {fam:<8}" + "".join(f"{x:>7.3f}" for x in ms)
                  + f"{s['share_level2_between'][fam]:>12.1%}"
                  + f"{s['share_monotone'][fam]:>10.1%}"
                  + f"{s['n_events_level4_above_level1'][fam]:>6}/60"
                  + f"{s['n_events_level2_between'][fam]:>9}/60")
        print("  B. family unseen in training, macro AUROC")
        for fam in FAMS:
            u = s["unseen_family"][fam]
            print(f"  {fam:<8}unseen {u['unseen']:.3f}   seen "
                  f"{u['seen']:.3f}   unseen above 0.5 in "
                  f"{u['n_events_unseen_above_half']}/60 events")
    print("\n  s1<=s2<=s3 and monotone are shares of the 720 references; "
          "L4>L1 and L2 between count events on event means")
    print(f"\nversions: python {summary['versions']['python']}, "
          f"numpy {np.__version__}, pandas {pd.__version__}, "
          f"sklearn {sklearn.__version__}\n")

    write_once(OUT_CSV, res.to_csv(index=False, float_format="%.10f"))
    write_once(OUT_JSON, json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
