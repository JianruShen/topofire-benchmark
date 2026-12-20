from dataclasses import dataclass

import numpy as np

GLOBAL_SEED = 42
_POOL_IDS = {"outer": 0, "inner": 1}

FAMILIES = ("random", "block", "jitter")
OMISSION_P = (0.10, 0.20, 0.30, 0.40)
JITTER_SIGMA_M = (93.75, 187.5, 281.25, 375.0)
R_OUTER = 10
PROBE_P = 0.10
PROBE_SIGMA_M = 93.75
Q_INNER = 10


def make_rng(pool: str, *indices: int) -> np.random.Generator:
    if pool not in _POOL_IDS:
        raise ValueError(f"unknown seed pool: {pool!r}")
    if any((not isinstance(i, (int, np.integer))) or i < 0 for i in indices):
        raise ValueError(f"indices must be non-negative ints: {indices!r}")
    ss = np.random.SeedSequence(
        [GLOBAL_SEED, _POOL_IDS[pool], *[int(i) for i in indices]])
    return np.random.default_rng(ss)


@dataclass(frozen=True)
class Perturbed:
    xy: np.ndarray
    retained_idx: np.ndarray
    meta: dict


def _validate(xy: np.ndarray, context: str) -> None:
    if len(xy) < 3:
        raise ValueError(f"{context}: only {len(xy)} points retained "
                         f"(minimum 3) [14.4]")
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError(f"{context}: duplicate coordinates after "
                         f"perturbation [14.4]")


def random_omission(xy: np.ndarray, p: float,
                    rng: np.random.Generator) -> Perturbed:
    xy = np.asarray(xy, dtype=float)
    keep = rng.random(len(xy)) >= p
    idx = np.flatnonzero(keep)
    out = xy[idx].copy()
    _validate(out, f"random_omission(p={p})")
    return Perturbed(out, idx, {"family": "random", "p": p})


def localized_omission(xy: np.ndarray, p: float,
                       rng: np.random.Generator) -> Perturbed:
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    k = int(np.ceil(p * n))
    if n - k < 3:
        raise ValueError(f"localized_omission(p={p}): n={n} leaves "
                         f"{n - k} points (minimum 3) [14.4]")
    seed = int(rng.integers(n))
    d = np.linalg.norm(xy - xy[seed], axis=1)
    order = np.lexsort((np.arange(n), d))
    deleted = order[:k]
    idx = np.setdiff1d(np.arange(n), deleted)
    out = xy[idx].copy()
    _validate(out, f"localized_omission(p={p})")
    return Perturbed(out, idx,
                     {"family": "block", "p": p,
                      "seed_idx": seed, "k": k})


def jitter(xy: np.ndarray, sigma: float,
           rng: np.random.Generator) -> Perturbed:
    xy = np.asarray(xy, dtype=float)
    out = xy + rng.normal(0.0, sigma, size=xy.shape)
    _validate(out, f"jitter(sigma={sigma})")
    return Perturbed(out, np.arange(len(xy)),
                     {"family": "jitter", "sigma_m": sigma})


def apply_corruption(xy: np.ndarray, family: str, severity_idx: int,
                     rng: np.random.Generator) -> Perturbed:
    if family == "random":
        return random_omission(xy, OMISSION_P[severity_idx], rng)
    if family == "block":
        return localized_omission(xy, OMISSION_P[severity_idx], rng)
    if family == "jitter":
        return jitter(xy, JITTER_SIGMA_M[severity_idx], rng)
    raise ValueError(f"unknown family: {family!r}")


def apply_probe(xy: np.ndarray, family: str,
                rng: np.random.Generator) -> Perturbed:
    if family == "random":
        return random_omission(xy, PROBE_P, rng)
    if family == "block":
        return localized_omission(xy, PROBE_P, rng)
    if family == "jitter":
        return jitter(xy, PROBE_SIGMA_M, rng)
    raise ValueError(f"unknown family: {family!r}")


def _selftest():
    ok = True
    rng0 = np.random.default_rng(7)
    xy = rng0.uniform(0, 10_000, size=(2000, 2))

    print(f"[frozen] OMISSION_P={OMISSION_P}  "
          f"JITTER_SIGMA_M={JITTER_SIGMA_M}")
    print(f"[frozen] R_OUTER={R_OUTER}  PROBE_P={PROBE_P}  "
          f"PROBE_SIGMA_M={PROBE_SIGMA_M}  Q_INNER={Q_INNER}\n")

    a = random_omission(xy, 0.3, make_rng("outer", 5, 0, 2, 3))
    b = random_omission(xy, 0.3, make_rng("outer", 5, 0, 2, 3))
    same = np.array_equal(a.retained_idx, b.retained_idx)
    print(f"[{'PASS' if same else 'FAIL'}] determinism: same (pool, "
          f"indices) -> identical omission")
    ok &= same

    c = random_omission(xy, 0.3, make_rng("inner", 5, 0, 2, 3))
    diff = not np.array_equal(a.retained_idx, c.retained_idx)
    print(f"[{'PASS' if diff else 'FAIL'}] pool disjointness: outer vs "
          f"inner streams differ")
    ok &= diff

    means = [len(random_omission(xy, 0.2, make_rng("outer", 9, r)).xy)
             for r in range(50)]
    m = float(np.mean(means))
    close = abs(m - 1600.0) < 10.0
    print(f"[{'PASS' if close else 'FAIL'}] random omission retention "
          f"mean {m:.1f} (expect ~1600)")
    ok &= close

    p = 0.25
    r = localized_omission(xy, p, make_rng("outer", 11, 4))
    k = r.meta["k"]
    seed_xy = xy[r.meta["seed_idx"]]
    d_all = np.linalg.norm(xy - seed_xy, axis=1)
    deleted = np.setdiff1d(np.arange(len(xy)), r.retained_idx)
    contiguous = d_all[deleted].max() <= d_all[r.retained_idx].min()
    exact_k = (len(deleted) == k == int(np.ceil(p * len(xy))))
    print(f"[{'PASS' if exact_k else 'FAIL'}] localized omission deletes "
          f"exactly k={k}")
    print(f"[{'PASS' if contiguous else 'FAIL'}] deleted set is the "
          f"k nearest to the seed (max deleted dist "
          f"{d_all[deleted].max():.1f} <= min retained "
          f"{d_all[r.retained_idx].min():.1f})")
    ok &= exact_k and contiguous

    sigma = 100.0
    xy5 = rng0.uniform(0, 10_000, size=(5000, 2))
    j = jitter(xy5, sigma, make_rng("inner", 3, 2))
    ids_ok = np.array_equal(j.retained_idx, np.arange(len(xy5)))
    disp = float(np.mean(np.linalg.norm(j.xy - xy5, axis=1)))
    expect = sigma * np.sqrt(np.pi / 2.0)
    disp_ok = abs(disp - expect) < 4.0
    print(f"[{'PASS' if ids_ok else 'FAIL'}] jitter preserves point "
          f"count and identities")
    print(f"[{'PASS' if disp_ok else 'FAIL'}] jitter mean displacement "
          f"{disp:.1f} m (expect ~{expect:.1f})")
    ok &= ids_ok and disp_ok

    tiny5 = rng0.uniform(0, 100, size=(5, 2))
    passed_5 = len(localized_omission(
        tiny5, 0.4, make_rng("outer", 1, 1)).xy) == 3
    print(f"[{'PASS' if passed_5 else 'FAIL'}] boundary case n=5, p=0.4 "
          f"retains exactly 3")
    ok &= passed_5
    tiny4 = rng0.uniform(0, 100, size=(4, 2))
    try:
        localized_omission(tiny4, 0.4, make_rng("outer", 1, 2))
        raised = False
    except ValueError:
        raised = True
    print(f"[{'PASS' if raised else 'FAIL'}] n=4, p=0.4 raises "
          f"(validity contract [14.4])")
    ok &= raised

    grid_ok = True
    for fam in FAMILIES:
        for s in range(4):
            r = apply_corruption(xy[:200], fam, s,
                                 make_rng("outer", 2, FAMILIES.index(fam), s, 0))
            grid_ok &= len(r.xy) >= 3
    print(f"[{'PASS' if grid_ok else 'FAIL'}] full 3x4 corruption grid "
          f"dispatch")
    ok &= grid_ok

    print("\nALL PASS" if ok else "\nSELF-TEST FAILURES -- do not proceed")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _selftest()
