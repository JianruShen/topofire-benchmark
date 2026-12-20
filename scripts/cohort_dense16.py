import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial import Delaunay, ConvexHull, cKDTree, QhullError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from topofire.perturbation import apply_corruption, make_rng

D = Path("data/processed/x60")
FAM_IDX = {"random": 0, "block": 1, "jitter": 2}
FAMS = ["random", "block", "jitter"]
CACHED_Q = ["mst_med_over_s", "mst_q75_over_s", "mst_q90_over_s",
            "mst_max_over_s"]
BASE = np.array([375.0, 750.0, 1500.0, 3000.0, 6000.0])
ALPHAS = [0.5, 0.75, 1.5, 2.0]
DENSE = np.geomspace(187.5, 12000.0, 16)
LOGIT = dict(C=1.0, solver="lbfgs", max_iter=2000)
EPS = 1e-9
KEYS = ["event_id", "ref_id", "family", "severity_idx", "replicate"]


def mst_edges(xy: np.ndarray) -> np.ndarray:
    n = len(xy)
    try:
        tri = Delaunay(xy)
        s = set()
        for simplex in tri.simplices:
            for a in range(3):
                i, j = simplex[a], simplex[(a + 1) % 3]
                s.add((min(i, j), max(i, j)))
        ii, jj = np.array(sorted(s)).T
        w = np.linalg.norm(xy[ii] - xy[jj], axis=1)
        g = coo_matrix((w, (ii, jj)), shape=(n, n))
    except (QhullError, ValueError):
        diff = xy[:, None, :] - xy[None, :, :]
        dm = np.linalg.norm(diff, axis=2)
        g = coo_matrix(np.triu(dm, 1))
    t = minimum_spanning_tree(g)
    return np.sort(t.data)


def robust_scale(xy: np.ndarray) -> float:
    med = np.median(xy, axis=0)
    r = np.linalg.norm(xy - med, axis=1)
    return max(float(np.quantile(r, 0.95)), 375.0)


def hull_geom(xy: np.ndarray):
    try:
        h = ConvexHull(xy)
        return float(h.volume), float(h.area)
    except (QhullError, ValueError):
        d = xy.max(axis=0) - xy.min(axis=0)
        return 0.0, float(2.0 * np.linalg.norm(d))


def features(xy: np.ndarray) -> dict:
    n = len(xy)
    s = robust_scale(xy)
    w = mst_edges(xy)
    def beta_over_n(grid):
        return (1.0 + (len(w) - np.searchsorted(w, grid, side="right"))) / n
    area, perim = hull_geom(xy)
    med = np.median(xy, axis=0)
    rad = np.linalg.norm(xy - med, axis=1)
    nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    cov = np.cov(xy.T)
    ev = np.linalg.eigvalsh(cov)
    out = {
        "n_regen": n, "s_regen": s,
        "mst_med_raw": float(np.quantile(w, 0.50)),
        "mst_q75_raw": float(np.quantile(w, 0.75)),
        "mst_q90_raw": float(np.quantile(w, 0.90)),
        "mst_max_raw": float(w.max()),
        "g_log_n": float(np.log(n)), "g_log_s": float(np.log(s)),
        "g_hull_area": area / s**2, "g_hull_perim": perim / s,
        "g_aniso": float((ev[-1] - ev[0]) / (ev[-1] + ev[0] + EPS)),
        "g_nn_med": float(np.quantile(nn, 0.50)) / s,
        "g_nn_q75": float(np.quantile(nn, 0.75)) / s,
        "g_nn_q90": float(np.quantile(nn, 0.90)) / s,
        "g_rad_med": float(np.quantile(rad, 0.50)) / s,
    }
    for e, b in zip(DENSE, beta_over_n(DENSE)):
        out[f"dense_{int(round(e))}"] = float(b)
    for a in ALPHAS:
        for e, b in zip(BASE * a, beta_over_n(BASE * a)):
            out[f"a{a}_{int(round(e))}"] = float(b)
    return out


def build_ref_table(cache: pd.DataFrame) -> pd.DataFrame:
    ref = pd.read_csv(D / "reference_set.csv", parse_dates=["t"])
    clean = cache[cache["is_reference"]][["event_id", "t", "ref_id"]].copy()
    clean["t"] = pd.to_datetime(clean["t"])
    m = ref.merge(clean, on=["event_id", "t"], how="inner")
    assert len(m) == 720, f"ref/cache time merge matched {len(m)}"
    per_event_max = m.groupby("event_id")["ref_idx"].max().max()
    print(f"[map] 720 references mapped; ref_idx is per-event "
          f"(max {per_event_max}), global ref_id 0..{m['ref_id'].max()}")
    return m


def probe_convention(refmap: pd.DataFrame, cache: pd.DataFrame,
                     pts: pd.DataFrame) -> str:
    nonfirst = refmap[refmap["ref_id"] >= 12]
    probes = nonfirst.sample(3, random_state=1)
    cc = cache.set_index(KEYS)["mst_med_over_s"]
    verdict = {}
    for conv in ["global", "per_event"]:
        ok = True
        for _, r in probes.iterrows():
            g = pts[(pts["event_id"] == r["event_id"]) & (pts["t"] == r["t"])]
            xy = g[["x_m", "y_m"]].to_numpy()
            rid = int(r["ref_id"]) if conv == "global" else int(r["ref_idx"])
            for fam in FAMS:
                fi = FAM_IDX[fam]
                xc = apply_corruption(xy, fam, 2,
                                      make_rng("outer", rid, fi, 2, 0)).xy
                ratio = float(np.quantile(mst_edges(xc), 0.5)) \
                    / robust_scale(xc)
                cached = cc.loc[(r["event_id"], int(r["ref_id"]),
                                 fam, 2, 0)]
                if abs(ratio - cached) > 1e-6:
                    ok = False
        verdict[conv] = ok
        print(f"[probe] convention {conv:>9}: "
              f"{'MATCH' if ok else 'mismatch'}")
    assert sum(verdict.values()) == 1, f"probe inconclusive: {verdict}"
    return "global" if verdict["global"] else "per_event"


def regenerate(refmap: pd.DataFrame, pts: pd.DataFrame,
               conv: str) -> pd.DataFrame:
    rows = []
    for i, (_, r) in enumerate(refmap.iterrows()):
        g = pts[(pts["event_id"] == r["event_id"]) & (pts["t"] == r["t"])]
        xy = g[["x_m", "y_m"]].to_numpy()
        rid = int(r["ref_id"]) if conv == "global" else int(r["ref_idx"])
        base = {"event_id": r["event_id"], "ref_id": int(r["ref_id"])}
        rows.append({**base, "family": "none", "severity_idx": -1,
                     "replicate": -1, "is_reference": True,
                     **features(xy)})
        for fam in FAMS:
            fi = FAM_IDX[fam]
            for sev in range(4):
                for rep in range(10):
                    xc = apply_corruption(
                        xy, fam, sev,
                        make_rng("outer", rid, fi, sev, rep)).xy
                    rows.append({**base, "family": fam,
                                 "severity_idx": sev, "replicate": rep,
                                 "is_reference": False, **features(xc)})
        if (i + 1) % 60 == 0:
            print(f"  [regen] {i + 1}/720 references done")
    return pd.DataFrame(rows)


def align_check(regen: pd.DataFrame, cache: pd.DataFrame):
    cc = cache[~cache["is_reference"]][KEYS + ["mst_med_over_s"]]
    rr = regen[~regen["is_reference"]].copy()
    rr["ratio"] = rr["mst_med_raw"] / rr["s_regen"]
    m = rr.merge(cc, on=KEYS, how="inner")
    assert len(m) == len(cc), f"key merge {len(m)} vs cache {len(cc)}"
    samp = m.sample(500, random_state=0)
    err = (samp["ratio"] - samp["mst_med_over_s"]).abs()
    cl = regen[regen["is_reference"]].merge(
        cache[cache["is_reference"]][["event_id", "ref_id",
                                      "mst_med_over_s"]],
        on=["event_id", "ref_id"])
    err_c = (cl["mst_med_raw"] / cl["s_regen"]
             - cl["mst_med_over_s"]).abs()
    print(f"[align] corrupted sample max err {err.max():.2e}   "
          f"clean max err {err_c.max():.2e}   rows matched {len(m)}")
    assert err.max() < 1e-6 and err_c.max() < 1e-6, "alignment failed"


def fit_variants(regen: pd.DataFrame, cache: pd.DataFrame) -> pd.DataFrame:
    cc = cache[(~cache["is_reference"])
               & cache["severity_idx"].isin([0, 2, 3])][KEYS + CACHED_Q]
    lab = cc.merge(regen[~regen["is_reference"]], on=KEYS, how="inner")
    assert len(lab) == len(cc), "label merge lost rows"
    lab["y"] = (lab["severity_idx"] >= 2).astype(int)
    cond = lab.groupby(["event_id", "ref_id", "family",
                        "severity_idx"]).size()
    lab["w"] = 1.0 / cond.iloc[0]

    G9 = ["g_log_n", "g_log_s", "g_hull_area", "g_hull_perim", "g_aniso",
          "g_nn_med", "g_nn_q75", "g_nn_q90", "g_rad_med"]
    RAW = ["mst_med_raw", "mst_q75_raw", "mst_q90_raw", "mst_max_raw"]
    DN = sorted([c for c in regen.columns if c.startswith("dense_")],
                key=lambda c: int(c.split("_")[1]))
    variants = {"G9-geometry": G9, "Raw-MST": RAW, "Dense-H0-16": DN}
    for a in ALPHAS:
        ac = sorted([c for c in regen.columns if c.startswith(f"a{a}_")],
                    key=lambda c: int(c.split("_")[1]))
        assert len(ac) == 5, f"alpha {a}: found {ac}"
        variants[f"alpha-{a}"] = CACHED_Q + ac

    rows = []
    events = sorted(lab["event_id"].unique())
    for name, cols in variants.items():
        for held in events:
            tr, te = lab[lab["event_id"] != held], lab[lab["event_id"] == held]
            sc = StandardScaler().fit(tr[cols])
            m = LogisticRegression(**LOGIT).fit(
                sc.transform(tr[cols]), tr["y"], sample_weight=tr["w"])
            s = m.predict_proba(sc.transform(te[cols]))[:, 1]
            row = {"variant": name, "event_id": held,
                   "auroc_all": roc_auc_score(te["y"], s)}
            for fam in FAMS:
                mk = (te["family"] == fam).to_numpy()
                row[f"auroc_{fam}"] = roc_auc_score(te["y"][mk], s[mk])
            rows.append(row)
    return pd.DataFrame(rows)


def operational_family_tpr(cache: pd.DataFrame) -> pd.DataFrame:
    F3A = CACHED_Q + ["beta0_375_over_n", "beta0_750_over_n",
                      "beta0_1500_over_n", "beta0_3000_over_n",
                      "beta0_6000_over_n"]
    lab = cache[(cache["is_reference"])
                | ((~cache["is_reference"])
                   & cache["severity_idx"].isin([0, 2, 3]))].copy()
    lab["y"] = np.where(lab["is_reference"], 0,
                        (lab["severity_idx"] >= 2).astype(int))
    lab["w"] = np.where(lab["is_reference"].to_numpy(), 1.0, 0.1)
    rows = []
    for held in sorted(lab["event_id"].unique()):
        tr, te = lab[lab["event_id"] != held], lab[lab["event_id"] == held]
        sc = StandardScaler().fit(tr[F3A])
        m = LogisticRegression(**LOGIT).fit(
            sc.transform(tr[F3A]), tr["y"], sample_weight=tr["w"])
        s_tr = m.predict_proba(sc.transform(tr[F3A]))[:, 1]
        s_te = m.predict_proba(sc.transform(te[F3A]))[:, 1]
        thr = np.quantile(s_tr[tr["is_reference"].to_numpy()], 0.95)
        for fam in FAMS:
            mk = ((te["y"] == 1) & (te["family"] == fam)).to_numpy()
            rows.append({"event_id": held, "family": fam,
                         "n_sev": int(mk.sum()),
                         "tp": int((s_te[mk] > thr).sum())})
    df = pd.DataFrame(rows)
    print("\n=== operational severe TPR at t95, per family ===")
    for fam, g in df.groupby("family"):
        print(f"  {fam:>7}: TPR {g['tp'].sum() / g['n_sev'].sum():.3f}")
    return df


def main():
    cache = pd.read_parquet(D / "scored_table.parquet")
    pts = pd.read_parquet(D / "snapshots.parquet")
    pts["t"] = pd.to_datetime(pts["t"])
    print("[1/5] seed-convention probe")
    refmap = build_ref_table(cache)
    conv = probe_convention(refmap, cache, pts)
    print(f"[1/5] winning convention: {conv}")
    print("[2/5] regenerating 87,120 clouds")
    regen = regenerate(refmap, pts, conv)
    regen.to_parquet(D / "exp5_regen_features.parquet", index=False)
    print("[3/5] alignment check")
    align_check(regen, cache)
    print("[4/5] fitting variant models")
    met = fit_variants(regen, cache)
    met.to_csv(D / "exp5_variant_metrics.csv", index=False)
    print("\n=== variants, event-macro means ===")
    for v, g in met.groupby("variant"):
        print(f"  {v:>12}: all {g['auroc_all'].mean():.3f}  "
              f"rand {g['auroc_random'].mean():.3f}  "
              f"block {g['auroc_block'].mean():.3f}  "
              f"jit {g['auroc_jitter'].mean():.3f}")
    print("[5/5] operational per-family TPR")
    tpr = operational_family_tpr(cache)
    tpr.to_csv(D / "exp5_operational_family_tpr.csv", index=False)
    print("\n[done] exp5_* written")


if __name__ == "__main__":
    main()
