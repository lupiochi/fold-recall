"""Pair scores and unit-level inference.

Why units: pairs from the same domain, and domains from the same homology cluster, are not independent.
Every interval and every test here therefore treats the UNIT (a column of the items file) as the
independent observation: each unit is weighted equally, bootstrap intervals resample units (never
pairs), and p-values come from an exact or Monte Carlo sign-flip randomisation test on per-unit
differences. There is deliberately no bootstrap p-value: in this project those were anti-conservative,
so decisions are made with the randomisation test and the bootstrap is used for intervals only.

All random functions take a seed and are deterministic for a fixed seed.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

_CHUNK = 20_000   # rows per Monte Carlo / bootstrap block, bounds memory


def _as_1d_float(x, name: str) -> np.ndarray:
    """A finite 1-D float array; NaN would silently score as a loss, so it is an error."""
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or inf; decide how to handle missing answers before scoring")
    return a


def _unit_index(units, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sorted unique unit labels and, for each element, the index of its unit."""
    u = np.asarray(units)
    if u.ndim != 1 or len(u) != n:
        raise ValueError(f"units must be 1-D with {n} entries, got shape {u.shape}")
    if n == 0:
        raise ValueError("no values")
    labels, inv = np.unique(u, return_inverse=True)
    return labels, inv.ravel()


def pair_scores(p_tol, p_brk) -> np.ndarray:
    """1 if the tolerated variant gets the higher p_fold, 0.5 on an exact tie, 0 otherwise.

    Ties are exact float equality: a model that returns the same number for both sequences has not
    told them apart, and that is worth exactly chance."""
    t = _as_1d_float(p_tol, "p_tol")
    b = _as_1d_float(p_brk, "p_brk")
    if t.shape != b.shape:
        raise ValueError(f"p_tol and p_brk differ in length: {t.shape} vs {b.shape}")
    return np.where(t > b, 1.0, np.where(t == b, 0.5, 0.0))


def unit_means(values, units) -> tuple[np.ndarray, float]:
    """Per-unit means (ordered by sorted unit label) and their unweighted mean.

    Each unit counts once, however many pairs it contributes, so a large cluster cannot dominate."""
    v = _as_1d_float(values, "values")
    _, inv = _unit_index(units, len(v))
    per_unit = np.bincount(inv, weights=v) / np.bincount(inv)
    return per_unit, float(per_unit.mean())


def _bootstrap_means(per_unit: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Means of n_boot resamples of the units with replacement (equal unit weights)."""
    rng = np.random.default_rng(seed)
    k = len(per_unit)
    out = np.empty(n_boot)
    for start in range(0, n_boot, _CHUNK):
        m = min(_CHUNK, n_boot - start)
        idx = rng.integers(0, k, size=(m, k))
        out[start:start + m] = per_unit[idx].mean(axis=1)
    return out


def _percentile_ci(per_unit: np.ndarray, n_boot: int, seed: int, alpha: float) -> tuple[float, float]:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if len(per_unit) < 2:
        # One unit carries no information about between-unit spread: an interval would be fake.
        return float("nan"), float("nan")
    boots = _bootstrap_means(per_unit, n_boot, seed)
    lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def unit_bootstrap_ci(values, units, n_boot: int = 10000, seed: int = 0,
                      alpha: float = 0.05) -> tuple[float, float]:
    """Percentile interval of the unit-weighted mean, resampling UNITS with replacement.

    Resampling pairs would treat correlated pairs as independent and give an interval that is too
    narrow (see tests/test_stats.py). With fewer than 2 units the interval is (nan, nan). With few units
    the percentile interval is known to under-cover somewhat; report n_units next to it."""
    per_unit, _ = unit_means(values, units)
    return _percentile_ci(per_unit, n_boot, seed, alpha)


class SignFlipResult(NamedTuple):
    p: float
    mean: float
    n_units: int
    method: str      # "exact" or "monte_carlo"
    n_draws: int     # 2**n_units for exact, n_mc for Monte Carlo


def sign_flip_test(unit_deltas, n_mc: int = 200000, seed: int = 0, exact_max_units: int = 16) -> SignFlipResult:
    """Two-sided randomisation test of H0: per-unit deltas are symmetric about 0.

    Under H0 each unit's sign is exchangeable, so the reference distribution is |sum(s * d)| over sign
    vectors s. Exact enumeration of all 2**n vectors when n <= exact_max_units, otherwise n_mc random
    vectors with the +1 correction p = (1 + count) / (1 + n_mc), which keeps the test valid (never 0)."""
    d = _as_1d_float(unit_deltas, "unit_deltas")
    n = len(d)
    if n == 0:
        raise ValueError("no units")
    obs = abs(float(d.sum()))
    tol = 1e-9 * max(1.0, float(np.abs(d).sum()))     # floating-point ties count as "as extreme"
    if n <= exact_max_units:
        codes = np.arange(2 ** n, dtype=np.int64)[:, None]
        signs = 1.0 - 2.0 * ((codes >> np.arange(n, dtype=np.int64)) & 1)
        count = int(np.count_nonzero(np.abs(signs @ d) >= obs - tol))
        return SignFlipResult(count / 2 ** n, float(d.mean()), n, "exact", 2 ** n)
    if n_mc < 1:
        raise ValueError("n_mc must be >= 1")
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0, n_mc, _CHUNK):
        m = min(_CHUNK, n_mc - start)
        signs = 1.0 - 2.0 * rng.integers(0, 2, size=(m, n))
        count += int(np.count_nonzero(np.abs(signs @ d) >= obs - tol))
    return SignFlipResult((1 + count) / (1 + n_mc), float(d.mean()), n, "monte_carlo", n_mc)


class PairedDifference(NamedTuple):
    n_pairs: int
    n_units: int
    mean_a: float
    mean_b: float
    diff: float              # mean over units of (unit mean of a - unit mean of b)
    ci_low: float
    ci_high: float
    p: float                 # sign-flip test on the per-unit differences
    p_method: str
    unit_labels: np.ndarray
    unit_deltas: np.ndarray


def paired_difference(values_a, values_b, units, *, ids_a=None, ids_b=None, n_boot: int = 10000,
                      seed: int = 0, alpha: float = 0.05, n_mc: int = 200000,
                      exact_max_units: int = 16) -> PairedDifference:
    """Compare two methods scored on the SAME pairs: per-unit difference, unit bootstrap CI, sign-flip p.

    Pairing is what makes the comparison powerful, so misalignment must be impossible to miss: lengths
    must agree, and when pair identifiers are given (strongly advised) they must match position by
    position and be unique. Without ids only the lengths can be checked."""
    a = _as_1d_float(values_a, "values_a")
    b = _as_1d_float(values_b, "values_b")
    if a.shape != b.shape:
        raise ValueError(f"values_a and values_b are not aligned: {a.shape} vs {b.shape}")
    if (ids_a is None) != (ids_b is None):
        raise ValueError("give pair ids for both methods or for neither")
    if ids_a is not None:
        ia = np.asarray(ids_a)
        ib = np.asarray(ids_b)
        if ia.shape != a.shape or ib.shape != a.shape:
            raise ValueError("pair ids must have one entry per value")
        if not np.array_equal(ia, ib):
            raise ValueError(f"pairs are not aligned: {int(np.sum(ia != ib))} positions carry different ids")
        if len(np.unique(ia)) != len(ia):
            raise ValueError("pair ids are not unique")
    labels, _ = _unit_index(units, len(a))
    per_a, mean_a = unit_means(a, units)
    per_b, mean_b = unit_means(b, units)
    deltas = per_a - per_b
    lo, hi = _percentile_ci(deltas, n_boot, seed, alpha)
    sf = sign_flip_test(deltas, n_mc=n_mc, seed=seed, exact_max_units=exact_max_units)
    return PairedDifference(len(a), len(labels), mean_a, mean_b, float(deltas.mean()), lo, hi, sf.p,
                            sf.method, labels, deltas)


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values: monotone in the sorted order and capped at 1."""
    p = _as_1d_float(pvals, "pvals")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(p)
    order = np.argsort(p, kind="stable")
    scaled = (m - np.arange(m)) * p[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty(m)
    out[order] = adj_sorted
    return out


def summary_row(values, units, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> dict:
    """n, unit-weighted mean, unit-bootstrap CI and the per-unit distribution in one row.

    Every aggregate in this project is reported with its n and its spread, never as a bare mean."""
    per_unit, grand = unit_means(values, units)
    lo, hi = _percentile_ci(per_unit, n_boot, seed, alpha)
    q = np.quantile(per_unit, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "n_pairs": int(len(np.asarray(values))),
        "n_units": int(len(per_unit)),
        "mean": grand,
        "ci_low": lo,
        "ci_high": hi,
        "unit_min": float(q[0]),
        "unit_q1": float(q[1]),
        "unit_median": float(q[2]),
        "unit_q3": float(q[3]),
        "unit_max": float(q[4]),
    }
