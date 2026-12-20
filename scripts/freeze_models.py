import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

X60 = Path("data/processed/x60")
F60 = Path("data/processed/f60")
OUT = F60 / "frozen_models.json"

FULL9 = ["mst_med_over_s", "mst_q75_over_s", "mst_q90_over_s",
         "mst_max_over_s",
         "beta0_375_over_n", "beta0_750_over_n", "beta0_1500_over_n",
         "beta0_3000_over_n", "beta0_6000_over_n"]
BASE_GRID_M = (375.0, 750.0, 1500.0, 3000.0, 6000.0)
DENSE_GRID_M = np.geomspace(187.5, 12000.0, 16)
DENSE = [f"dense_{e:.0f}" for e in DENSE_GRID_M]

KEYS = ["event_id", "ref_id", "family", "severity_idx", "replicate"]
FAMS = ["random", "block", "jitter"]
LOGIT = dict(C=1.0, solver="lbfgs", max_iter=2000)
REPLICATE_WEIGHT = 0.1

MODELS = {"Full-9": FULL9, "Dense-H0-16": DENSE}
ANCHORS = {"Full-9": {"all": 0.665, "jitter": 0.775},
           "Dense-H0-16": {"all": 0.699, "jitter": 0.848}}
ANCHOR_TOL = 0.003

N_ROWS, N_EVENTS, N_REFS = 64800, 60, 720
N_MILD, N_SEVERE = 21600, 43200


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_labeled() -> pd.DataFrame:
    scored = pd.read_parquet(X60 / "scored_table.parquet",
                             columns=KEYS + ["is_reference"] + FULL9)
    regen = pd.read_parquet(X60 / "exp5_regen_features.parquet")
    missing = [c for c in DENSE if c not in regen.columns]
    if missing:
        sys.exit(f"[FATAL] dense columns missing from regen table: "
                 f"{missing}")
    regen = regen[KEYS + ["is_reference"] + DENSE]

    def labeled(t: pd.DataFrame) -> pd.DataFrame:
        keep = (~t["is_reference"]) & t["severity_idx"].isin([0, 2, 3])
        return t[keep].drop(columns="is_reference")

    lab = labeled(scored).merge(labeled(regen), on=KEYS, how="inner",
                                validate="one_to_one")
    lab["y"] = (lab["severity_idx"] >= 2).astype(int)
    lab["w"] = REPLICATE_WEIGHT

    if len(lab) != N_ROWS:
        sys.exit(f"[FATAL] {len(lab)} labeled rows != {N_ROWS}")
    if lab["event_id"].nunique() != N_EVENTS:
        sys.exit(f"[FATAL] {lab['event_id'].nunique()} events != {N_EVENTS}")
    if lab["ref_id"].nunique() != N_REFS:
        sys.exit(f"[FATAL] {lab['ref_id'].nunique()} references != {N_REFS}")
    n_severe = int(lab["y"].sum())
    if n_severe != N_SEVERE or len(lab) - n_severe != N_MILD:
        sys.exit(f"[FATAL] class counts {len(lab) - n_severe}/{n_severe} "
                 f"!= {N_MILD}/{N_SEVERE}")
    if not np.isfinite(lab[FULL9 + DENSE].to_numpy()).all():
        sys.exit("[FATAL] non-finite feature values")
    print(f"[check] labeled rows={len(lab):,}  events={N_EVENTS}  "
          f"references={N_REFS}  mild={N_MILD:,}  severe={N_SEVERE:,}")
    return lab


def fit(train: pd.DataFrame, cols: list):
    scaler = StandardScaler().fit(train[cols])
    model = LogisticRegression(**LOGIT).fit(
        scaler.transform(train[cols]), train["y"],
        sample_weight=train["w"])
    return scaler, model


def lofo_macro(lab: pd.DataFrame, cols: list) -> dict:
    rows = []
    for held in sorted(lab["event_id"].unique()):
        tr, te = lab[lab["event_id"] != held], lab[lab["event_id"] == held]
        scaler, model = fit(tr, cols)
        p = model.predict_proba(scaler.transform(te[cols]))[:, 1]
        row = {"all": roc_auc_score(te["y"], p)}
        for fam in FAMS:
            k = (te["family"] == fam).to_numpy()
            row[fam] = roc_auc_score(te["y"].to_numpy()[k], p[k])
        rows.append(row)
    return {k: float(v) for k, v in pd.DataFrame(rows).mean().items()}


def freeze(lab: pd.DataFrame, cols: list) -> dict:
    scaler, model = fit(lab, cols)
    frozen = {
        "features": list(cols),
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "coef": [float(v) for v in model.coef_[0]],
        "intercept": float(model.intercept_[0]),
    }
    x = lab[cols].to_numpy(dtype=float)
    z = (x - np.array(frozen["scaler_mean"])) / np.array(
        frozen["scaler_scale"])
    lin = frozen["intercept"] + z @ np.array(frozen["coef"])
    p_manual = 1.0 / (1.0 + np.exp(-lin))
    p_sklearn = model.predict_proba(scaler.transform(lab[cols]))[:, 1]
    gap = float(np.abs(p_manual - p_sklearn).max())
    if gap > 1e-9:
        sys.exit(f"[FATAL] exported parameters do not reproduce sklearn "
                 f"probabilities (max gap {gap:.2e})")
    return frozen


def main():
    lab = load_labeled()

    anchors = {}
    for name, cols in MODELS.items():
        got = lofo_macro(lab, cols)
        anchors[name] = got
        print(f"[anchor] {name:<12} LOFO macro AUROC  "
              f"all {got['all']:.4f}  random {got['random']:.4f}  "
              f"block {got['block']:.4f}  jitter {got['jitter']:.4f}")
        for scope, want in ANCHORS[name].items():
            if abs(got[scope] - want) > ANCHOR_TOL:
                sys.exit(f"[FATAL] {name} {scope}: {got[scope]:.4f} is "
                         f"outside {want} +/- {ANCHOR_TOL}; the inputs do "
                         f"not match the reported results")
    print(f"[check] all anchors within {ANCHOR_TOL} of the published "
          f"cohort numbers")

    payload = {
        "entry": "docs/amendments_log.md Entry 12, protocol item 1",
        "task": "severe (severity_idx >= 2) versus mild (severity_idx == 0)"
                " with severity_idx == 1 excluded",
        "scoring_rule": "z = (x - scaler_mean) / scaler_scale; "
                        "p = 1 / (1 + exp(-(intercept + sum(coef * z))))",
        "training": {"rows": N_ROWS, "events": N_EVENTS,
                     "references": N_REFS, "n_mild": N_MILD,
                     "n_severe": N_SEVERE,
                     "replicate_weight": REPLICATE_WEIGHT},
        "logit": {"penalty": "l2", **LOGIT},
        "grids_m": {"base": list(BASE_GRID_M),
                    "dense": [float(e) for e in DENSE_GRID_M]},
        "inputs_sha256": {
            "scored_table.parquet":
                sha256_file(X60 / "scored_table.parquet"),
            "exp5_regen_features.parquet":
                sha256_file(X60 / "exp5_regen_features.parquet"),
        },
        "anchors_lofo_macro_auroc": anchors,
        "versions": {"python": sys.version.split()[0],
                     "numpy": np.__version__, "pandas": pd.__version__,
                     "sklearn": sklearn.__version__},
        "models": {name: freeze(lab, cols)
                   for name, cols in MODELS.items()},
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    print("\n=== FROZEN STANDARDIZED COEFFICIENTS ===")
    for name, m in payload["models"].items():
        print(f"{name}  (intercept {m['intercept']:+.4f})")
        for feat, c in zip(m["features"], m["coef"]):
            print(f"    {feat:<20} {c:+.4f}")

    if OUT.exists():
        old = OUT.read_text(encoding="utf-8")
        if old == text:
            print(f"\n[frozen] {OUT} already exists and is IDENTICAL to "
                  f"this run; nothing written")
        else:
            sys.exit(f"\n[FATAL] {OUT} already exists and DIFFERS from "
                     f"this run. The frozen file is never overwritten; "
                     f"investigate before doing anything else.")
    else:
        F60.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text, encoding="utf-8")
        print(f"\n[done] {OUT}")
    print(f"[sha256] {sha256_file(OUT)}  {OUT.name}")
    print("Commit this file BEFORE fetching any fresh newfirepix data.")


if __name__ == "__main__":
    main()
