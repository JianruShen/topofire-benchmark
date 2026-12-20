import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from topofire.topology import mst_edge_weights

X60 = Path("data/processed/x60")
SNAPSHOTS = X60 / "snapshots.parquet"
SCORED = X60 / "scored_table.parquet"
REGEN = X60 / "exp5_regen_features.parquet"
OUT_JSON = X60 / "exp6_edge_signature.json"
OUT_CSV = X60 / "exp6_edge_band_shares.csv"

PITCH_M = 375.0
DENSE_GRID_M = np.geomspace(187.5, 12000.0, 16)
DENSE = [f"dense_{e:.0f}" for e in DENSE_GRID_M]
FAMS = ["random", "block", "jitter"]
N_EVENTS, N_REFS, N_MIN = 60, 720, 20
A_BINS = [("at_most_350", 0.0, 350.0), ("350_to_450", 350.0, 450.0),
          ("450_to_562.5", 450.0, 562.5), ("above_562.5", 562.5, np.inf)]
BAND_NAMES = (["0-188"]
              + [f"{DENSE_GRID_M[k - 1]:.0f}-{DENSE_GRID_M[k]:.0f}"
                 for k in range(1, 16)]
              + ["above-12000"])
SUMMARY = {"below_pitch_bin": BAND_NAMES[0:3],
           "pitch_bin": BAND_NAMES[3:4],
           "gap_band": BAND_NAMES[5:7]}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def part_a() -> dict:
    snaps = pd.read_parquet(SNAPSHOTS, columns=["event_id", "t", "x_m",
                                                "y_m"])
    snaps["t"] = pd.to_datetime(snaps["t"])
    scored = pd.read_parquet(SCORED, columns=["event_id", "t", "ref_id",
                                              "is_reference"])
    refs = scored[scored["is_reference"]].copy()
    refs["t"] = pd.to_datetime(refs["t"])
    ref_id = {(e, t): int(r) for e, t, r in
              zip(refs["event_id"], refs["t"], refs["ref_id"])}
    if len(ref_id) != N_REFS:
        sys.exit(f"[FATAL] {len(ref_id)} references != {N_REFS}")
    cached = (pd.read_parquet(REGEN, columns=["ref_id", "is_reference"]
                              + DENSE)
              .query("is_reference").set_index("ref_id")[DENSE])

    pooled, gap, n_refs_seen = [], 0.0, 0
    for (eid, t), g in snaps.groupby(["event_id", "t"], sort=True):
        if len(g) < N_MIN:
            sys.exit(f"[FATAL] {eid} {t}: {len(g)} points < {N_MIN}")
        w = mst_edge_weights(g[["x_m", "y_m"]].to_numpy())
        pooled.append(w)
        if (eid, t) in ref_id:
            n_refs_seen += 1
            mine = np.array([(1 + np.count_nonzero(w > e)) / len(g)
                             for e in DENSE_GRID_M])
            theirs = cached.loc[ref_id[(eid, t)]].to_numpy(dtype=float)
            gap = max(gap, float(np.abs(mine - theirs).max()))
    if n_refs_seen != N_REFS:
        sys.exit(f"[FATAL] found {n_refs_seen} references among the "
                 f"snapshots, expected {N_REFS}")
    if gap > 1e-6:
        sys.exit(f"[FATAL] recomputed Dense-16 fractions differ from the "
                 f"cached features (max gap {gap:.2e})")
    print(f"[align] Dense-16 fractions of the {N_REFS} references match "
          f"the cached features, max gap {gap:.2e}")

    w = np.concatenate(pooled)
    out = {"n_snapshots": len(pooled), "n_edges": int(len(w)),
           "n_events": int(snaps["event_id"].nunique()),
           "median_edge_m": float(np.median(w)),
           "alignment_max_gap": gap,
           "share": {name: float(np.mean((w > lo) & (w <= hi)))
                     for name, lo, hi in A_BINS}}
    if out["n_events"] != N_EVENTS:
        sys.exit(f"[FATAL] {out['n_events']} events != {N_EVENTS}")
    return out


def band_shares() -> pd.DataFrame:
    t = pd.read_parquet(REGEN, columns=["event_id", "family",
                                        "severity_idx", "is_reference",
                                        "n_regen"] + DENSE)
    n = t["n_regen"].to_numpy(dtype=float)
    longer = t[DENSE].to_numpy(dtype=float) * n[:, None] - 1.0
    edges = n - 1.0
    share = np.empty((len(t), len(BAND_NAMES)))
    share[:, 0] = (edges - longer[:, 0]) / edges
    for k in range(1, 16):
        share[:, k] = (longer[:, k - 1] - longer[:, k]) / edges
    share[:, 16] = longer[:, 15] / edges
    if not np.allclose(share.sum(axis=1), 1.0) or share.min() < -1e-9:
        sys.exit("[FATAL] band shares are not a distribution")
    out = pd.DataFrame(share, columns=BAND_NAMES)
    for name, cols in SUMMARY.items():
        out[name] = out[cols].sum(axis=1)
    for col in ["event_id", "family", "severity_idx", "is_reference"]:
        out[col] = t[col].to_numpy()
    return out


def part_b():
    s = band_shares()
    value_cols = BAND_NAMES + list(SUMMARY)
    ref = s["is_reference"].to_numpy()
    if int(ref.sum()) != N_REFS or s["event_id"].nunique() != N_EVENTS:
        sys.exit("[FATAL] unexpected reference or event count in the "
                 "regen table")
    per_event = {"clean": s[ref].groupby("event_id")[value_cols].mean()}
    for fam in FAMS:
        for sev in range(4):
            k = (~ref) & (s["family"] == fam).to_numpy() & (
                s["severity_idx"] == sev).to_numpy()
            per_event[f"{fam}_level{sev + 1}"] = (
                s[k].groupby("event_id")[value_cols].mean())
    rows = []
    for cond, df in per_event.items():
        if len(df) != N_EVENTS:
            sys.exit(f"[FATAL] {cond}: {len(df)} events != {N_EVENTS}")
        rows.append({"condition": cond, **df.mean().to_dict()})
    table = pd.DataFrame(rows)

    signs = {}
    clean = per_event["clean"]
    for fam in FAMS:
        top = per_event[f"{fam}_level4"].loc[clean.index]
        signs[fam] = {
            "gap_band_higher_than_clean": int(
                (top["gap_band"] > clean["gap_band"]).sum()),
            "pitch_bin_lower_than_clean": int(
                (top["pitch_bin"] < clean["pitch_bin"]).sum())}
    return table, signs


def main():
    a = part_a()
    sh = a["share"]
    print(f"\n=== A. clean cohort snapshots: {a['n_snapshots']:,} "
          f"snapshots, {a['n_edges']:,} MST edges, pooled ===")
    print(f"median edge {a['median_edge_m']:.1f} m against a pixel pitch "
          f"of {PITCH_M:.0f} m")
    for name, lo, hi in A_BINS:
        top = "inf" if np.isinf(hi) else f"{hi:g}"
        print(f"  edges in ({lo:g}, {top}] m: {100 * sh[name]:5.1f} %")

    table, signs = part_b()
    print(f"\n=== B. share of MST edges per band, percent, mean over "
          f"{N_EVENTS} events ===")
    print(f"  {'condition':<16}{'up to 326 m':>13}{'326-431 m':>12}"
          f"{'568-990 m':>12}")
    for _, r in table.iterrows():
        print(f"  {r['condition']:<16}{100 * r['below_pitch_bin']:>13.1f}"
              f"{100 * r['pitch_bin']:>12.1f}{100 * r['gap_band']:>12.1f}")
    print("\nhighest severity against clean, number of events out of "
          f"{N_EVENTS}:")
    for fam in FAMS:
        print(f"  {fam:<7} gap band higher in "
              f"{signs[fam]['gap_band_higher_than_clean']}, pitch bin "
              f"lower in {signs[fam]['pitch_bin_lower_than_clean']}")

    print()
    write_once(OUT_CSV, table.to_csv(index=False))
    payload = {
        "status": "cohort only, post hoc, descriptive",
        "pixel_pitch_m": PITCH_M,
        "dense_grid_m": [float(e) for e in DENSE_GRID_M],
        "clean_snapshots_pooled": a,
        "summary_bands": {k: [v[0].split("-")[0], v[-1].split("-")[-1]]
                          for k, v in SUMMARY.items()},
        "band_shares_event_macro": {
            r["condition"]: {k: float(r[k]) for k in SUMMARY}
            for _, r in table.iterrows()},
        "events_moving_at_highest_severity": signs,
        "inputs_sha256": {p.name: sha256_file(p)
                          for p in (SNAPSHOTS, SCORED, REGEN)},
    }
    write_once(OUT_JSON, json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
