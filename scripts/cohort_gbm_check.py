import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

X60 = Path("data/processed/x60")
REGEN = X60 / "exp5_regen_features.parquet"
VARIANTS = X60 / "exp5_variant_metrics.csv"
OUT_CSV = X60 / "exp7_gbm_check.csv"
OUT_JSON = X60 / "exp7_gbm_check.json"

DENSE = [f"dense_{e:.0f}" for e in np.geomspace(187.5, 12000.0, 16)]
FAMS = ["random", "block", "jitter"]
SCOPES = ["all"] + FAMS
N_EVENTS, N_LABELLED, ROWS_PER_EVENT = 60, 64800, 1080
LOGIT = dict(C=1.0, solver="lbfgs", max_iter=2000)
GBM = dict(early_stopping=False, random_state=0)
SENSITIVITY_ITERS = [30, 300]
ANCHOR_TOL = 1e-6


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


def aurocs(prefix: str, te: pd.DataFrame, s: np.ndarray) -> dict:
    y = te["y"].to_numpy()
    out = {f"{prefix}_all": roc_auc_score(y, s)}
    for fam in FAMS:
        mk = (te["family"] == fam).to_numpy()
        out[f"{prefix}_{fam}"] = roc_auc_score(y[mk], s[mk])
    return out


def load_labelled() -> pd.DataFrame:
    t = pd.read_parquet(REGEN, columns=["event_id", "family",
                                        "severity_idx", "is_reference"]
                        + DENSE)
    lab = t[(~t["is_reference"])
            & t["severity_idx"].isin([0, 2, 3])].copy()
    lab["y"] = (lab["severity_idx"] >= 2).astype(int)
    if len(lab) != N_LABELLED:
        sys.exit(f"[FATAL] {len(lab)} labelled rows != {N_LABELLED}")
    if lab["event_id"].nunique() != N_EVENTS:
        sys.exit(f"[FATAL] {lab['event_id'].nunique()} events "
                 f"!= {N_EVENTS}")
    if set(lab.groupby("event_id").size()) != {ROWS_PER_EVENT}:
        sys.exit("[FATAL] an event does not have 1,080 labelled rows")
    if set(lab["family"].unique()) != set(FAMS):
        sys.exit(f"[FATAL] unexpected families "
                 f"{sorted(lab['family'].unique())}")
    return lab


def run(lab: pd.DataFrame) -> pd.DataFrame:
    rows, t0 = [], time.time()
    events = sorted(lab["event_id"].unique())
    for i, held in enumerate(events, start=1):
        tr = lab[lab["event_id"] != held]
        te = lab[lab["event_id"] == held]
        sc = StandardScaler().fit(tr[DENSE])
        logit = LogisticRegression(**LOGIT).fit(
            sc.transform(tr[DENSE]), tr["y"],
            sample_weight=np.full(len(tr), 0.1))
        s_logit = logit.predict_proba(sc.transform(te[DENSE]))[:, 1]
        gbm = HistGradientBoostingClassifier(**GBM).fit(
            tr[DENSE].to_numpy(), tr["y"].to_numpy())
        s_gbm = gbm.predict_proba(te[DENSE].to_numpy())[:, 1]
        row = {"event_id": held, **aurocs("logit", te, s_logit),
               **aurocs("gbm", te, s_gbm)}
        for n_iter in SENSITIVITY_ITERS:
            alt = HistGradientBoostingClassifier(
                **GBM, max_iter=n_iter).fit(
                tr[DENSE].to_numpy(), tr["y"].to_numpy())
            s_alt = alt.predict_proba(te[DENSE].to_numpy())[:, 1]
            row.update(aurocs(f"gbm{n_iter}", te, s_alt))
        rows.append(row)
        if i % 10 == 0:
            print(f"  fold {i}/{N_EVENTS} done, "
                  f"{time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(rows)


def check_anchor(res: pd.DataFrame) -> float:
    v = pd.read_csv(VARIANTS)
    v = v[v["variant"] == "Dense-H0-16"].set_index("event_id")
    if len(v) != N_EVENTS:
        sys.exit(f"[FATAL] {len(v)} Dense-H0-16 rows != {N_EVENTS}")
    mine = res.set_index("event_id")
    gap = 0.0
    for scope in SCOPES:
        d = (mine[f"logit_{scope}"] - v.loc[mine.index, f"auroc_{scope}"])
        gap = max(gap, float(d.abs().max()))
    if gap > ANCHOR_TOL:
        sys.exit(f"[FATAL] the logistic anchor differs from "
                 f"{VARIANTS} (max gap {gap:.2e})")
    return gap


def main():
    lab = load_labelled()
    print(f"[data] {len(lab):,} labelled cohort rows, {N_EVENTS} events, "
          f"{len(DENSE)} features")
    res = run(lab)
    gap = check_anchor(res)
    print(f"[anchor] logistic model reproduces the Dense-H0-16 rows of "
          f"script 18, max gap {gap:.2e}")

    macro = {m: {s: float(res[f"{m}_{s}"].mean()) for s in SCOPES}
             for m in ["logit", "gbm"]}
    diff = {s: res[f"gbm_{s}"] - res[f"logit_{s}"] for s in SCOPES}
    summary = {
        "n_events": N_EVENTS, "n_labelled_rows": int(len(lab)),
        "features": DENSE, "logit_settings": LOGIT,
        "gbm_settings": {**GBM, "other": "scikit-learn defaults"},
        "anchor_max_gap": gap,
        "macro_auroc": macro,
        "gbm_minus_logit": {s: {
            "mean": float(diff[s].mean()),
            "min": float(diff[s].min()), "max": float(diff[s].max()),
            "n_events_gbm_higher": int((diff[s] > 0).sum())}
            for s in SCOPES},
        "sensitivity_macro_auroc": {
            f"gbm_{n}_iterations": {
                s: float(res[f"gbm{n}_{s}"].mean()) for s in SCOPES}
            for n in SENSITIVITY_ITERS},
        "versions": {"python": platform.python_version(),
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__}}

    print(f"\n=== cohort, leave-one-event-out, macro AUROC over "
          f"{N_EVENTS} events ===")
    print(f"  {'scope':<8}{'logit':>8}{'gbm':>8}{'gbm-logit':>11}"
          f"{'gbm higher in':>16}")
    for s in SCOPES:
        d = summary["gbm_minus_logit"][s]
        print(f"  {s:<8}{macro['logit'][s]:>8.3f}{macro['gbm'][s]:>8.3f}"
              f"{d['mean']:>+11.3f}"
              f"{d['n_events_gbm_higher']:>10} of {N_EVENTS}")
    print("\nsensitivity to the number of iterations, not reported in "
          "the paper:")
    for n in SENSITIVITY_ITERS:
        m = summary["sensitivity_macro_auroc"][f"gbm_{n}_iterations"]
        print(f"  gbm with {n:>3} iterations: all {m['all']:.3f}, "
              f"random {m['random']:.3f}, block {m['block']:.3f}, "
              f"jitter {m['jitter']:.3f}")
    print(f"\nversions: python {summary['versions']['python']}, "
          f"numpy {np.__version__}, pandas {pd.__version__}, "
          f"sklearn {sklearn.__version__}\n")

    write_once(OUT_CSV, res.to_csv(index=False, float_format="%.10f"))
    write_once(OUT_JSON, json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
