import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from topofire.perturbation import (FAMILIES, JITTER_SIGMA_M, OMISSION_P,
                                   R_OUTER, apply_corruption, make_rng)
from topofire.probes import topo_features
from topofire.topology import EPS_GRID_M, compute_signature

X60 = Path("data/processed/x60")
F60 = Path("data/processed/f60")
OUT = F60 / "fresh_features.parquet"
META = F60 / "fresh_features_meta.json"

FULL9 = ["mst_med_over_s", "mst_q75_over_s", "mst_q90_over_s",
         "mst_max_over_s",
         "beta0_375_over_n", "beta0_750_over_n", "beta0_1500_over_n",
         "beta0_3000_over_n", "beta0_6000_over_n"]
DENSE_GRID_M = np.geomspace(187.5, 12000.0, 16)
DENSE = [f"dense_{e:.0f}" for e in DENSE_GRID_M]
KEYS = ["event_id", "ref_id", "family", "severity_idx", "replicate"]

N_SEVERITIES = 4
REF_ID_OFFSET = 720
ALIGN_STEP = 9
ALIGN_TOL = 1e-6
N_EVENTS, K_REFS = 60, 12
N_REFS = N_EVENTS * K_REFS
ROWS_PER_REF = 1 + len(FAMILIES) * N_SEVERITIES * R_OUTER


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cloud_features(xy: np.ndarray) -> dict:
    sig = compute_signature(xy)
    cached = topo_features(sig)
    w = sig.mst_w
    above = len(w) - np.searchsorted(w, DENSE_GRID_M, side="right")
    dense = (1.0 + above) / sig.n
    out = {"n_points": int(sig.n)}
    out.update({c: float(cached[c]) for c in FULL9})
    out.update({c: float(v) for c, v in zip(DENSE, dense)})
    return out


def process_reference(task: dict) -> list:
    xy = task["xy"]
    ref_id = task["ref_id"]
    n = len(xy)
    base = {"ref_id": ref_id, "event_id": task["event_id"],
            "fireid": task["fireid"], "t": task["t"]}
    rows = [{**base, "is_reference": True, "family": "none",
             "severity_idx": -1, "replicate": -1, **cloud_features(xy)}]
    for fi, fam in enumerate(FAMILIES):
        for si in range(N_SEVERITIES):
            sev_val = (JITTER_SIGMA_M[si] if fam == "jitter"
                       else OMISSION_P[si])
            for r in range(R_OUTER):
                rng = make_rng("outer", ref_id, fi, si, r)
                pert = apply_corruption(xy, fam, si, rng)
                if fam == "jitter" and len(pert.xy) != n:
                    raise RuntimeError(f"ref {ref_id}: jitter changed n")
                if fam == "block":
                    k = int(np.ceil(sev_val * n))
                    if len(pert.xy) != n - k:
                        raise RuntimeError(
                            f"ref {ref_id}: block retained "
                            f"{len(pert.xy)} != n-k = {n - k}")
                rows.append({**base, "is_reference": False, "family": fam,
                             "severity_idx": si, "replicate": r,
                             **cloud_features(pert.xy)})
    return rows


def load_tasks(ddir: Path, ref_offset: int) -> list:
    ref = pd.read_csv(ddir / "reference_set.csv", parse_dates=["t"])
    ref = ref.sort_values(["event_id", "t"]).reset_index(drop=True)
    points = pd.read_parquet(ddir / "snapshots.parquet")
    points["t"] = pd.to_datetime(points["t"])
    clouds = {(str(eid), pd.Timestamp(t).isoformat()):
              g[["x_m", "y_m"]].to_numpy()
              for (eid, t), g in points.groupby(["event_id", "t"],
                                                sort=False)}
    tasks = []
    for pos, r in enumerate(ref.itertuples(index=False)):
        key = (str(r.event_id), pd.Timestamp(r.t).isoformat())
        if key not in clouds:
            sys.exit(f"[FATAL] {key} missing from {ddir}/snapshots.parquet")
        xy = clouds[key]
        if len(xy) != int(r.n_points):
            sys.exit(f"[FATAL] {key}: {len(xy)} points != reference "
                     f"n_points {r.n_points}")
        tasks.append({"ref_id": ref_offset + pos,
                      "event_id": str(r.event_id),
                      "fireid": str(r.fireid), "t": pd.Timestamp(r.t),
                      "xy": xy})
    return tasks


def run(tasks: list, label: str) -> pd.DataFrame:
    rows = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        futures = [ex.submit(process_reference, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            rows.extend(fut.result())
            if i % 60 == 0 or i == len(tasks):
                print(f"[progress] {label}: {i:>3}/{len(tasks)} references "
                      f"({time.perf_counter() - t0:.0f}s elapsed)")
    df = pd.DataFrame(rows).sort_values(
        ["ref_id", "is_reference", "family", "severity_idx", "replicate"],
        ascending=[True, False, True, True, True]).reset_index(drop=True)
    return df


def alignment_check() -> dict:
    tasks = load_tasks(X60, 0)
    if len(tasks) != N_REFS:
        sys.exit(f"[FATAL] cohort layer has {len(tasks)} references")
    sample = tasks[::ALIGN_STEP]
    got = run(sample, "alignment")
    if len(got) != len(sample) * ROWS_PER_REF:
        sys.exit(f"[FATAL] alignment sample produced {len(got)} rows")

    scored = pd.read_parquet(X60 / "scored_table.parquet",
                             columns=KEYS + FULL9)
    regen = pd.read_parquet(X60 / "exp5_regen_features.parquet",
                            columns=KEYS + DENSE)
    gaps = {}
    for name, cached, cols in (("Full-9", scored, FULL9),
                               ("Dense-16", regen, DENSE)):
        m = got[KEYS + cols].merge(cached, on=KEYS, how="inner",
                                   suffixes=("", "_cached"),
                                   validate="one_to_one")
        if len(m) != len(got):
            sys.exit(f"[FATAL] alignment {name}: only {len(m)} of "
                     f"{len(got)} rows found in the cached cohort table")
        gap = max(float((m[c] - m[c + "_cached"]).abs().max())
                  for c in cols)
        gaps[name] = gap
        print(f"[align] {name:<8} max |recomputed - cached| = {gap:.2e} "
              f"over {len(m):,} cohort rows")
        if not gap <= ALIGN_TOL:
            sys.exit(f"[FATAL] alignment {name}: gap {gap:.2e} exceeds "
                     f"{ALIGN_TOL}; corruption seeds or feature code do "
                     f"not reproduce the cohort. Nothing written.")
    print(f"[check] alignment passed on {len(sample)} cohort references "
          f"(tolerance {ALIGN_TOL})")
    return gaps


def main():
    t_start = time.perf_counter()
    for p in (F60 / "reference_set.csv", F60 / "snapshots.parquet"):
        if not p.exists():
            sys.exit(f"[FATAL] {p} not found; build the f60 layer first")

    gaps = alignment_check()

    tasks = load_tasks(F60, REF_ID_OFFSET)
    per_event = pd.Series([t["event_id"] for t in tasks]).value_counts()
    if (len(tasks) != N_REFS or len(per_event) != N_EVENTS
            or not (per_event == K_REFS).all()):
        sys.exit(f"[FATAL] f60 layer has {len(tasks)} references over "
                 f"{len(per_event)} events; expected {N_EVENTS} x {K_REFS}")
    print(f"[info] f60: {len(tasks)} references; grid = 1 + "
          f"{len(FAMILIES)} x {N_SEVERITIES} x {R_OUTER} = "
          f"{ROWS_PER_REF} rows each; expected total = "
          f"{len(tasks) * ROWS_PER_REF:,}")

    df = run(tasks, "f60")

    if len(df) != N_REFS * ROWS_PER_REF:
        sys.exit(f"[FATAL] {len(df)} rows != {N_REFS * ROWS_PER_REF}")
    corr = df[~df["is_reference"]]
    cell = corr.groupby(["family", "severity_idx"]).size()
    if len(cell) != 12 or not (cell == N_REFS * R_OUTER).all():
        sys.exit(f"[FATAL] uneven grid cells:\n{cell}")
    labeled = int(corr["severity_idx"].isin([0, 2, 3]).sum())
    if labeled != 64800:
        sys.exit(f"[FATAL] {labeled} labeled rows != 64800")
    ids = np.sort(df["ref_id"].unique())
    if not np.array_equal(ids, np.arange(REF_ID_OFFSET,
                                         REF_ID_OFFSET + N_REFS)):
        sys.exit("[FATAL] ref_id does not cover 720..1439 exactly")
    if df["event_id"].nunique() != N_EVENTS:
        sys.exit(f"[FATAL] {df['event_id'].nunique()} events != {N_EVENTS}")
    if not np.isfinite(df[FULL9 + DENSE].to_numpy()).all():
        sys.exit("[FATAL] non-finite feature values")
    if df.duplicated(subset=KEYS).any():
        sys.exit("[FATAL] duplicate key rows")
    print(f"\n[check] rows={len(df):,}  corrupted={len(corr):,}  "
          f"labeled={labeled:,}  grid cells uniform at "
          f"{N_REFS * R_OUTER}  ref_id {ids[0]}..{ids[-1]}  "
          f"features finite")

    df.to_parquet(OUT, index=False)
    wall = time.perf_counter() - t_start
    meta = {
        "entry": "docs/amendments_log.md Entry 12, protocol items 4-5",
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "wall_seconds": round(wall, 1),
        "workers": os.cpu_count(),
        "n_events": N_EVENTS,
        "n_references": N_REFS,
        "rows": int(len(df)),
        "ref_id_offset": REF_ID_OFFSET,
        "alignment": {"cohort_references": N_REFS // ALIGN_STEP,
                      "tolerance": ALIGN_TOL,
                      "max_abs_gap": gaps},
        "frozen": {"eps_grid_m": list(EPS_GRID_M),
                   "dense_grid_m": [float(e) for e in DENSE_GRID_M],
                   "omission_p": list(OMISSION_P),
                   "jitter_sigma_m": list(JITTER_SIGMA_M),
                   "r_outer": R_OUTER},
        "inputs_sha256": {
            "f60/reference_set.csv":
                sha256_file(F60 / "reference_set.csv"),
            "f60/snapshots.parquet":
                sha256_file(F60 / "snapshots.parquet"),
        },
        "versions": {"python": sys.version.split()[0],
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open(META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[timing] wall={wall / 60:.1f} min on {os.cpu_count()} workers")
    print(f"[done] {OUT}")
    print(f"[done] {META}")


if __name__ == "__main__":
    main()
