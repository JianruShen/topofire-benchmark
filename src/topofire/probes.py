import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from topofire.perturbation import FAMILIES, Q_INNER, apply_probe, make_rng
from topofire.topology import (EPS_GRID_M, TopoSignature, bottleneck_m,
                               compute_signature)

PROBE_FAMILY_IDX = {f: i for i, f in enumerate(FAMILIES)}


def probe_instabilities(xy: np.ndarray, sig: TopoSignature = None, *,
                        seed_ctx: tuple, q_inner: int = Q_INNER) -> dict:
    xy = np.asarray(xy, dtype=float)
    if sig is None:
        sig = compute_signature(xy)
    out = {}
    for fam in FAMILIES:
        fi = PROBE_FAMILY_IDX[fam]
        vals = []
        for q in range(q_inner):
            rng = make_rng("inner", *seed_ctx, fi, q)
            pert = apply_probe(xy, fam, rng)
            psig = compute_signature(pert.xy)
            vals.append(bottleneck_m(sig.mst_w, psig.mst_w) / sig.s)
        out[f"z_{fam}"] = float(np.median(vals))
    return out


def topo_features(sig: TopoSignature) -> dict:
    w = sig.mst_w
    feats = {
        "log_n": float(np.log(sig.n)),
        "log_s": float(np.log(sig.s)),
        "mst_med_over_s": float(np.median(w) / sig.s),
        "mst_q75_over_s": float(np.quantile(w, 0.75) / sig.s),
        "mst_q90_over_s": float(np.quantile(w, 0.90) / sig.s),
        "mst_max_over_s": float(w.max() / sig.s),
    }
    for e, b in zip(EPS_GRID_M, sig.betti):
        feats[f"beta0_{int(e)}_over_n"] = float(b) / sig.n
    return feats


def _two_clusters(rng, n_half=25, d=4000.0, spread=30.0):
    a = rng.normal(0.0, spread, size=(n_half, 2))
    b = rng.normal(0.0, spread, size=(n_half, 2)) + np.array([d, 0.0])
    return np.vstack([a, b])


def _sparse_blob(rng, n=50, radius=2000.0):
    r = radius * np.sqrt(rng.random(n))
    th = rng.random(n) * 2 * np.pi
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=1)


def _selftest():
    ok = True
    rng0 = np.random.default_rng(11)

    xy = rng0.uniform(0, 8000, size=(300, 2))
    z1 = probe_instabilities(xy, seed_ctx=(4, 0, 1, 2))
    z2 = probe_instabilities(xy, seed_ctx=(4, 0, 1, 2))
    same = z1 == z2
    print(f"[{'PASS' if same else 'FAIL'}] determinism: identical "
          f"seed_ctx -> identical z")
    ok &= same

    z3 = probe_instabilities(xy, seed_ctx=(4, 0, 1, 3))
    diff = any(z1[k] != z3[k] for k in z1)
    print(f"[{'PASS' if diff else 'FAIL'}] context sensitivity: "
          f"different seed_ctx -> different z")
    ok &= diff

    zb = probe_instabilities(2.0 * xy, seed_ctx=(4, 0, 1, 2))
    for key in ("z_random", "z_block"):
        close = np.isclose(z1[key], zb[key], rtol=1e-9)
        print(f"[{'PASS' if close else 'FAIL'}] scale equivariance: "
              f"{key}(2X) == {key}(X)  ({zb[key]:.6f} vs {z1[key]:.6f})")
        ok &= close

    xy_cl = _two_clusters(np.random.default_rng(21))
    xy_bl = _sparse_blob(np.random.default_rng(22))
    s_cl = compute_signature(xy_cl).s
    s_bl = compute_signature(xy_bl).s
    matched = 0.75 <= s_cl / s_bl <= 1.33
    print(f"[{'PASS' if matched else 'FAIL'}] matched normalization: "
          f"s_clusters={s_cl:.0f} m vs s_blob={s_bl:.0f} m")
    ok &= matched
    z_cl = probe_instabilities(xy_cl, seed_ctx=(7, 0, 0, 0))
    z_bl = probe_instabilities(xy_bl, seed_ctx=(7, 0, 0, 1))
    ordered = z_bl["z_random"] > 2.0 * z_cl["z_random"]
    print(f"[{'PASS' if ordered else 'FAIL'}] redundancy ordering: "
          f"z_random(blob)={z_bl['z_random']:.4f} > "
          f"2 x z_random(clusters)={z_cl['z_random']:.4f}")
    ok &= ordered

    xy20 = np.random.default_rng(31).uniform(0, 3000, size=(20, 2))
    z20 = probe_instabilities(xy20, seed_ctx=(9, 3, 2, 5))
    fine = all(np.isfinite(v) and v >= 0.0 for v in z20.values())
    print(f"[{'PASS' if fine else 'FAIL'}] boundary n=20: all z finite "
          f"and >= 0  ({ {k: round(v, 4) for k, v in z20.items()} })")
    ok &= fine

    xs = np.arange(11, dtype=float) * 500.0
    chain = np.stack([xs, np.zeros(11)], axis=1)
    f = topo_features(compute_signature(chain))
    checks = [
        ("mst_med_over_s == 0.2", np.isclose(f["mst_med_over_s"], 0.2)),
        ("mst_max_over_s == 0.2", np.isclose(f["mst_max_over_s"], 0.2)),
        ("beta0_375_over_n == 1.0",
         np.isclose(f["beta0_375_over_n"], 1.0)),
        ("beta0_750_over_n == 1/11",
         np.isclose(f["beta0_750_over_n"], 1.0 / 11.0)),
    ]
    for label, passed in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] chain feature: {label}")
        ok &= passed

    count_ok = len(f) == 11
    print(f"[{'PASS' if count_ok else 'FAIL'}] feature count == 11 "
          f"(got {len(f)})")
    ok &= count_ok

    print("\nALL PASS" if ok else "\nSELF-TEST FAILURES -- do not proceed")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _selftest()
