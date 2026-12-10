"""Unit-level statistics: hand-computed cases, exactness of the randomisation test, and a coverage
simulation showing why pairs must never be resampled when they are clustered."""

import itertools

import numpy as np
import pytest

from foldrecall import stats


def test_pair_scores_hand():
    s = stats.pair_scores([0.9, 0.5, 0.2, 0.7], [0.1, 0.5, 0.3, 0.7])
    assert s.tolist() == [1.0, 0.5, 0.0, 0.5]


def test_pair_scores_reject_nan_and_mismatch():
    with pytest.raises(ValueError):
        stats.pair_scores([0.5, np.nan], [0.1, 0.2])
    with pytest.raises(ValueError):
        stats.pair_scores([0.5, 0.4], [0.1])


def test_unit_means_weight_units_equally():
    per_unit, grand = stats.unit_means([1, 0, 1, 1], ["a", "a", "b", "c"])
    assert per_unit.tolist() == [0.5, 1.0, 1.0]
    assert grand == pytest.approx(2.5 / 3)  # the pair mean would be 0.75


def test_unit_means_order_is_sorted_labels():
    per_unit, _ = stats.unit_means([0.0, 1.0, 0.5], ["z", "a", "m"])
    assert per_unit.tolist() == [1.0, 0.5, 0.0]


def test_bootstrap_resamples_units_not_pairs():
    # Unit "a" has 9 pairs at 1.0, unit "b" one pair at 0.0. Resampling units gives means in {0, .5, 1};
    # resampling pairs would almost never reach 0.
    v = [1.0] * 9 + [0.0]
    u = ["a"] * 9 + ["b"]
    lo, hi = stats.unit_bootstrap_ci(v, u, n_boot=4000, seed=1)
    assert lo == 0.0 and hi == 1.0


def test_bootstrap_single_unit_has_no_interval():
    lo, hi = stats.unit_bootstrap_ci([1.0, 0.0, 1.0], ["a", "a", "a"])
    assert np.isnan(lo) and np.isnan(hi)


def test_bootstrap_deterministic_for_seed():
    rng = np.random.default_rng(3)
    v = rng.random(60)
    u = rng.integers(0, 20, 60)
    a = stats.unit_bootstrap_ci(v, u, n_boot=2000, seed=7)
    b = stats.unit_bootstrap_ci(v, u, n_boot=2000, seed=7)
    c = stats.unit_bootstrap_ci(v, u, n_boot=2000, seed=8)
    assert a == b
    assert a != c


def test_sign_flip_hand_case():
    # sums of +-1 +-2 +-3: 6, 0, 2, -4, 4, -2, 0, -6 -> |sum| >= 6 in 2 of 8 patterns.
    r = stats.sign_flip_test([1.0, 2.0, 3.0])
    assert r.method == "exact" and r.n_draws == 8
    assert r.p == pytest.approx(0.25)
    assert r.mean == pytest.approx(2.0)


def test_sign_flip_all_zero_and_single_unit():
    assert stats.sign_flip_test([0.0, 0.0, 0.0]).p == 1.0
    assert stats.sign_flip_test([0.3]).p == 1.0  # one unit can never be significant


def _brute_force_p(d):
    d = np.asarray(d, dtype=float)
    obs = abs(d.sum())
    hits = sum(abs(np.dot(s, d)) >= obs - 1e-12 for s in itertools.product([1.0, -1.0], repeat=len(d)))
    return hits / 2 ** len(d)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exact_equals_brute_force(seed):
    rng = np.random.default_rng(seed)
    d = rng.normal(0.15, 0.3, size=10)
    d[3] = -d[1]  # include a tie-prone structure
    assert stats.sign_flip_test(d).p == pytest.approx(_brute_force_p(d), abs=1e-15)


def test_exact_counts_ties_as_extreme():
    # Every sign pattern gives |sum| in {0, 2}; with observed 2, half of them tie -> p = 0.5 exactly.
    assert stats.sign_flip_test([1.0, 1.0]).p == pytest.approx(0.5)


def test_monte_carlo_agrees_with_exact_on_14_units():
    rng = np.random.default_rng(11)
    d = rng.normal(0.2, 0.4, size=14)
    exact = stats.sign_flip_test(d)
    mc = stats.sign_flip_test(d, n_mc=200000, seed=3, exact_max_units=0)
    assert exact.method == "exact" and mc.method == "monte_carlo"
    assert 0.005 < exact.p < 0.5  # a regime where the comparison means something
    assert abs(mc.p - exact.p) < 0.005  # MC standard error here is about 0.001


def test_monte_carlo_plus_one_correction():
    # 20 identical positive deltas: only the all-plus and all-minus patterns are as extreme (2 / 2**20).
    r = stats.sign_flip_test(np.ones(20), n_mc=1000, seed=0)
    assert r.method == "monte_carlo"
    assert r.p >= 1 / 1001  # never zero
    assert r.p == pytest.approx(1 / 1001, abs=2 / 1001)


def test_sign_flip_deterministic():
    d = np.random.default_rng(5).normal(0.1, 1, 30)
    assert stats.sign_flip_test(d, n_mc=5000, seed=4) == stats.sign_flip_test(d, n_mc=5000, seed=4)


def test_holm_hand_example():
    # sorted 0.005, 0.01, 0.03, 0.04 -> 4*.005=.02, 3*.01=.03, 2*.03=.06, 1*.04=.04 -> monotone .06
    adj = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_is_monotone():
    assert stats.holm([0.5, 0.6]).tolist() == [1.0, 1.0]
    p = np.array([0.2, 0.001, 0.04, 0.03, 0.9])
    adj = stats.holm(p)
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= 0)
    assert np.all(adj >= p) and np.all(adj <= 1)


def test_paired_difference_hand():
    a = [1, 1, 0, 1, 1, 1]
    b = [0, 1, 0, 0, 0, 1]
    u = ["x", "x", "y", "y", "z", "z"]
    r = stats.paired_difference(a, b, u, ids_a=list("pqrstu"), ids_b=list("pqrstu"), n_boot=2000)
    assert r.n_pairs == 6 and r.n_units == 3
    assert r.unit_deltas.tolist() == [0.5, 0.5, 0.5]
    assert r.diff == pytest.approx(0.5)
    assert r.mean_a == pytest.approx(5 / 6) and r.mean_b == pytest.approx(1 / 3)
    assert r.p == pytest.approx(0.25) and r.p_method == "exact"  # 2 of 8 sign patterns
    assert r.ci_low == r.ci_high == pytest.approx(0.5)


def test_paired_difference_rejects_misalignment():
    with pytest.raises(ValueError):
        stats.paired_difference([1, 0], [1], ["a", "b"])
    with pytest.raises(ValueError):
        stats.paired_difference([1, 0], [1, 1], ["a", "b"], ids_a=["p1", "p2"], ids_b=["p2", "p1"])
    with pytest.raises(ValueError):
        stats.paired_difference([1, 0], [1, 1], ["a", "b"], ids_a=["p1", "p2"])
    with pytest.raises(ValueError):
        stats.paired_difference([1, 0], [1, 1], ["a", "b"], ids_a=["p1", "p1"], ids_b=["p1", "p1"])


def test_summary_row_reports_n_and_distribution():
    row = stats.summary_row([1, 0, 1, 1, 0.5, 0.5], ["a", "a", "b", "c", "d", "d"], n_boot=1000)
    assert row["n_pairs"] == 6 and row["n_units"] == 4
    assert row["mean"] == pytest.approx((0.5 + 1 + 1 + 0.5) / 4)
    assert row["unit_min"] == 0.5 and row["unit_max"] == 1.0
    assert row["unit_median"] == pytest.approx(0.75)
    assert row["unit_q1"] == pytest.approx(0.5) and row["unit_q3"] == pytest.approx(1.0)
    assert row["ci_low"] <= row["mean"] <= row["ci_high"]


def _pair_bootstrap_ci(v, rng, n_boot, alpha=0.05):
    """The WRONG interval: pairs resampled as if independent (only used to show it fails)."""
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    return np.quantile(v[idx].mean(axis=1), [alpha / 2, 1 - alpha / 2])


def test_clustered_simulation_unit_bootstrap_covers_pair_bootstrap_does_not():
    """40 units x 8 binary pair scores; each unit has its own success rate p_u ~ Beta(0.3, 0.3), so pairs
    in a unit are strongly correlated (ICC 0.625). True mean 0.5. 400 replicates, 1000 resamples each."""
    rng = np.random.default_rng(2026)
    n_units, per_unit, reps, n_boot = 40, 8, 400, 1000
    units = np.repeat(np.arange(n_units), per_unit)
    cover_unit = cover_pair = 0
    width_unit = width_pair = 0.0
    for r in range(reps):
        p_u = rng.beta(0.3, 0.3, size=n_units)
        v = (rng.random((n_units, per_unit)) < p_u[:, None]).astype(float).ravel()
        lo, hi = stats.unit_bootstrap_ci(v, units, n_boot=n_boot, seed=r)
        cover_unit += lo <= 0.5 <= hi
        width_unit += hi - lo
        plo, phi = _pair_bootstrap_ci(v, rng, n_boot)
        cover_pair += plo <= 0.5 <= phi
        width_pair += phi - plo
    cov_u, cov_p = cover_unit / reps, cover_pair / reps
    print(f"coverage unit={cov_u:.3f} pair={cov_p:.3f} width ratio pair/unit={width_pair / width_unit:.3f}")
    # Achieved with this seed (cluster run 8 Dec 2026): unit 0.948, pair 0.565, width ratio 0.431.
    assert 0.90 <= cov_u <= 0.99
    assert cov_p < 0.75
    assert width_pair / width_unit < 0.6
