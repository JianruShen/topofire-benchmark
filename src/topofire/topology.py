from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import Delaunay, QhullError
from scipy.spatial.distance import pdist, squareform

import gudhi

EPS_GRID_M = (375.0, 750.0, 1500.0, 3000.0, 6000.0)
S_FLOOR_M = 375.0
_DENSE_FALLBACK_MAX_N = 5000


def mst_edge_weights(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    if n < 2:
        return np.empty(0)
    if n <= 3:
        return _mst_dense(xy)
    try:
        tri = Delaunay(xy)
    except QhullError:
        return _mst_dense(xy)
    s = tri.simplices
    i = np.concatenate([s[:, 0], s[:, 1], s[:, 2]])
    j = np.concatenate([s[:, 1], s[:, 2], s[:, 0]])
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)
    w = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    g = coo_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    t = minimum_spanning_tree(g)
    weights = np.sort(t.data)
    if len(weights) != n - 1:
        raise RuntimeError(
            f"MST has {len(weights)} edges for n={n}; expected {n - 1}")
    return weights


def _mst_dense(xy: np.ndarray) -> np.ndarray:
    n = len(xy)
    if n < 2:
        return np.empty(0)
    if n > _DENSE_FALLBACK_MAX_N:
        raise RuntimeError(f"dense MST fallback refused for n={n}")
    d = squareform(pdist(xy))
    t = minimum_spanning_tree(d)
    weights = np.sort(t.data)
    if len(weights) != n - 1:
        raise RuntimeError(
            f"dense MST has {len(weights)} edges for n={n}")
    return weights


def betti0(mst_weights: np.ndarray, eps: float) -> int:
    return 1 + int(np.count_nonzero(mst_weights > eps))


def betti0_curve(mst_weights: np.ndarray,
                 eps_grid=EPS_GRID_M) -> np.ndarray:
    return np.array([betti0(mst_weights, e) for e in eps_grid], dtype=int)


def robust_scale(xy: np.ndarray) -> float:
    xy = np.asarray(xy, dtype=float)
    med = np.median(xy, axis=0)
    r = np.linalg.norm(xy - med, axis=1)
    return float(max(np.quantile(r, 0.95), S_FLOOR_M))


def bottleneck_m(deaths_x, deaths_y) -> float:
    dx = [(0.0, float(d)) for d in np.asarray(deaths_x, dtype=float)]
    dy = [(0.0, float(d)) for d in np.asarray(deaths_y, dtype=float)]
    return float(gudhi.bottleneck_distance(dx, dy))


def normalized_bottleneck(deaths_x, deaths_y, s_x: float) -> float:
    return bottleneck_m(deaths_x, deaths_y) / s_x


def betti_curve_error(beta_x, beta_y) -> float:
    bx = np.asarray(beta_x, dtype=float)
    by = np.asarray(beta_y, dtype=float)
    denom = np.maximum.reduce([bx, by, np.ones_like(bx)])
    return float(np.mean(np.abs(bx - by) / denom))


@dataclass(frozen=True)
class TopoSignature:
    n: int
    mst_w: np.ndarray
    s: float
    betti: np.ndarray


def compute_signature(xy: np.ndarray) -> TopoSignature:
    xy = np.asarray(xy, dtype=float)
    w = mst_edge_weights(xy)
    return TopoSignature(n=len(xy), mst_w=w,
                         s=robust_scale(xy), betti=betti0_curve(w))


def _selftest():
    rng = np.random.default_rng(42)
    ok = True

    for n in (50, 200, 800):
        xy = rng.uniform(0, 10_000, size=(n, 2))
        wd = mst_edge_weights(xy)
        wf = _mst_dense(xy)
        same = np.allclose(wd, wf)
        print(f"[{'PASS' if same else 'FAIL'}] Delaunay-MST == dense-MST "
              f"(n={n}, total length {wd.sum():.1f} m)")
        ok &= same

    xy = rng.uniform(0, 5_000, size=(300, 2))
    w = mst_edge_weights(xy)
    d = squareform(pdist(xy))
    for eps in (200.0, 500.0, 1000.0, 2500.0):
        adj = coo_matrix((d <= eps).astype(int)
                         - np.eye(len(xy), dtype=int))
        ncc = connected_components(adj, directed=False)[0]
        same = ncc == betti0(w, eps)
        print(f"[{'PASS' if same else 'FAIL'}] beta0 identity at "
              f"eps={eps:.0f} m (components={ncc})")
        ok &= same

    cases = [
        (([2000.0], []), 1000.0),
        (([2000.0], [3000.0]), 1000.0),
        (([2000.0, 5000.0], [2000.0, 5000.0]), 0.0),
    ]
    for (a, b), expect in cases:
        got = bottleneck_m(a, b)
        same = abs(got - expect) < 1e-6
        print(f"[{'PASS' if same else 'FAIL'}] bottleneck({a}, {b}) "
              f"= {got:.1f} (expect {expect:.1f})")
        ok &= same

    xy_tiny = rng.normal(0, 10, size=(50, 2))
    s = robust_scale(xy_tiny)
    same = s == S_FLOOR_M
    print(f"[{'PASS' if same else 'FAIL'}] robust-scale floor "
          f"({s:.1f} m == {S_FLOOR_M:.0f} m)")
    ok &= same

    xs = np.sort(rng.uniform(0, 1000, size=10))
    xy_line = np.stack([xs, np.zeros(10)], axis=1)
    w_line = mst_edge_weights(xy_line)
    same = np.allclose(np.sort(w_line), np.sort(np.diff(xs)))
    print(f"[{'PASS' if same else 'FAIL'}] collinear fallback: "
          f"MST == consecutive gaps")
    ok &= same

    print("\nALL PASS" if ok else "\nSELF-TEST FAILURES -- do not proceed")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _selftest()
