"""Offline tests of the non-plotting functions of the exploratory analyses A1-A5 (steps/analyze_a*.py)."""

import importlib.util
import math
import pathlib

import numpy as np
import pandas as pd
import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "steps"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a1 = _load("analyze_a1_ensemble")
a2 = _load("analyze_a2_item_level")
a3 = _load("analyze_a3_added_value")
a4 = _load("analyze_a4_esm2_sizes")
a5 = _load("analyze_a5_errors")


# ------------------------------------------------------------------------------------------------ A1
def test_a1_configurations_are_the_twelve_fixed_ones():
    cfg = a1.configurations()
    assert len(cfg) == 12
    assert sum(len(v) == 1 for v in cfg.values()) == 6
    assert cfg["fable_ML"] == ["p_fable_M", "p_fable_L"]
    assert sorted(cfg["all6"]) == sorted(c for v in cfg.values() if len(v) == 1 for c in v)
    assert cfg["all3_M"] == ["p_fable_M", "p_opus_M", "p_sonnet_M"]


def test_a1_combine_skips_missing_and_is_nan_only_when_all_missing():
    f = pd.DataFrame({"a": [0.2, np.nan, np.nan], "b": [0.4, 0.6, np.nan]})
    out = a1.combine(f, ["a", "b"])
    assert out.iloc[0] == pytest.approx(0.3) and out.iloc[1] == 0.6 and np.isnan(out.iloc[2])


def test_a1_combine_makes_decimal_ties_exact_whatever_the_order():
    # 0.1 + 0.7 != 0.3 + 0.5 in floating point; the mean must still be a tie (worth 0.5), not a decision
    f = pd.DataFrame({"a": [0.1, 0.3], "b": [0.7, 0.5]})
    assert (0.1 + 0.7) / 2 != (0.3 + 0.5) / 2
    out = a1.combine(f, ["a", "b"])
    assert out.iloc[0] == out.iloc[1]
    f3 = pd.DataFrame({"a": [0.1], "b": [0.2], "c": [0.3]})
    assert a1.combine(f3, ["a", "b", "c"]).iloc[0] == a1.combine(f3, ["c", "a", "b"]).iloc[0]


# ------------------------------------------------------------------------------------------------ A2
def test_a2_compare_ties_and_missing_are_half():
    assert a2.compare([0.9, 0.5, 0.1, np.nan], [0.1, 0.5, 0.9, 0.3]).tolist() == [1.0, 0.5, 0.0, 0.5]


def test_a2_weighted_auc_unit_weights_is_the_mean_and_weights_multiply():
    c = np.array([[1.0, 0.0], [1.0, 0.5]])
    assert a2.weighted_auc(c, np.ones(2), np.ones(2)) == pytest.approx(0.625)
    # doubling the first positive counts its row twice
    assert a2.weighted_auc(c, np.array([2.0, 1.0]), np.ones(2)) == pytest.approx((2 * 1.0 + 1.5) / 6)


def test_a2_spearman_handles_ties_and_constants():
    assert a2.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert a2.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(a2.spearman([1, 1, 1], [1, 2, 3]))


def test_a2_between_share():
    assert a2.between_share(np.array([1.0, 1.0, 5.0, 5.0]), np.array(["a", "a", "b", "b"])) == pytest.approx(
        1.0
    )
    assert a2.between_share(np.array([1.0, 5.0, 1.0, 5.0]), np.array(["a", "a", "b", "b"])) == pytest.approx(
        0.0
    )


def _a2_frame(score_tol, score_brk):
    """Three one-domain units, two pairs each; pair p of a domain has items tol/brk."""
    rows = []
    for u in ("u1", "u2", "u3"):
        for p in (0, 1):
            for kind, s, dg in (("tolerated", score_tol, 3.0 + p), ("broken", score_brk, -1.0 + 0.5 * p)):
                rows.append(
                    {
                        "unit": u,
                        "domain": f"D{u}",
                        "pair_id": f"D{u}#{p}",
                        "kind": kind,
                        "dg": dg,
                        "score": s(u, p),
                    }
                )
    return pd.DataFrame(rows)


def test_a2_perfect_separator_scores_one_everywhere():
    df = _a2_frame(lambda u, p: 10.0 + p, lambda u, p: 0.0 + p)
    r = a2.analyse(df, "score", n_boot=200)
    assert r["matched"] == 1.0 and r["unmatched"] == 1.0 and r["pooled_auc"] == 1.0
    assert r["spearman_within"] == pytest.approx(1.0)


def test_a2_domain_offset_hurts_pooled_but_not_pairs():
    off = {"u1": 0.0, "u2": 100.0, "u3": 200.0}
    df = _a2_frame(lambda u, p: off[u] + 1.0, lambda u, p: off[u])
    r = a2.analyse(df, "score", n_boot=200)
    assert r["matched"] == 1.0
    # across domains a broken item of a high-offset domain beats tolerated items of lower ones
    # tolerated items of u1/u2/u3 beat the broken items of 1/2/3 units: 6 of 9 unit combinations, 4 items each
    assert r["pooled_auc"] == pytest.approx(24 / 36)
    assert r["pooled_minus_matched"] < 0


def test_a2_missing_scores_count_half():
    df = _a2_frame(lambda u, p: 1.0, lambda u, p: 0.0)
    df.loc[(df["unit"] == "u1") & (df["kind"] == "tolerated"), "score"] = np.nan
    r = a2.analyse(df, "score", n_boot=50)
    assert r["n_missing_items"] == 2
    assert r["matched"] == pytest.approx((0.5 + 1 + 1) / 3)


# ------------------------------------------------------------------------------------------------ A3
def test_a3_logistic_solution_has_zero_gradient_and_is_antisymmetric():
    rng = np.random.default_rng(0)
    x = rng.normal(0.5, 1.0, size=(80, 2))
    w = a3.fit_logistic_no_intercept(x, lam=1.0)
    z = x @ w
    grad = -(x / (1 + np.exp(z))[:, None]).sum(axis=0) + w
    assert np.max(np.abs(grad)) < 1e-8
    # p(x) = sigma(x.w) and p(-x) = 1 - p(x): swapping the variants flips the call
    p = 1 / (1 + np.exp(-z))
    assert np.allclose(1 / (1 + np.exp(x @ w)), 1 - p)


def test_a3_logistic_ignores_a_feature_without_signal():
    rng = np.random.default_rng(1)
    signal = np.abs(rng.normal(1.0, 0.5, 2000)) * np.where(rng.random(2000) < 0.9, 1, -1)
    noise = rng.normal(0.0, 1.0, 2000)  # symmetric about 0: no information on the direction
    w = a3.fit_logistic_no_intercept(np.c_[signal, noise])
    assert w[0] > 1.0 and abs(w[1]) < 0.3


def test_a3_rms_is_orientation_free_and_signed_rank():
    x = np.array([[1.0, -2.0], [-3.0, 0.0]])
    assert np.allclose(a3.rms(x), a3.rms(-x))
    assert np.allclose(a3.rms(np.zeros((3, 1))), [1.0])
    ref = np.array([1.0, -2.0, 3.0, -4.0])
    assert a3.signed_rank(np.array([-2.0, 0.5, 4.0]), ref).tolist() == [-0.5, 0.0, 1.0]


def test_a3_louo_holds_out_whole_units_once():
    units = np.array(["a", "a", "b", "c", "c", "c"])
    seen = []
    for u, train, test in a3.louo_folds(units):
        assert not np.any(train & test) and np.all(train | test)
        assert set(units[test]) == {u} and u not in set(units[train])
        seen.extend(np.flatnonzero(test))
    assert sorted(seen) == list(range(6))


def test_a3_louo_logistic_and_nofit_give_held_out_values():
    rng = np.random.default_rng(2)
    x = np.c_[np.abs(rng.normal(1, 0.3, 60)), rng.normal(0, 1, 60)]
    units = np.repeat(np.arange(30), 2)
    m, w = a3.louo_logistic(x, units)
    assert np.isfinite(m).all() and w.shape == (30, 2)
    assert (a3.pair_score_from_margin(m) == 1.0).mean() > 0.9
    z = a3.louo_nofit(x, units, "z")
    r = a3.louo_nofit(x, units, "rank")
    assert np.isfinite(z).all() and np.isfinite(r).all()


def test_a3_margin_helpers():
    assert a3.pair_score_from_margin(np.array([1.0, 0.0, -2.0])).tolist() == [1.0, 0.5, 0.0]
    assert a3.log_loss_from_margin(np.array([0.0]))[0] == pytest.approx(math.log(2))
    assert np.isfinite(a3.log_loss_from_margin(np.array([-1000.0, 1000.0]))).all()


def test_a3_pair_features_missing_llm_score_gives_no_signal():
    pf = pd.DataFrame(
        {
            "item_id": ["t0", "b0", "t1", "b1"],
            "pair_id": ["D#0", "D#0", "D#1", "D#1"],
            "unit": "u",
            "stratum": "natural",
            "kind": ["tolerated", "broken"] * 2,
            "p_all6": [0.8, 0.2, np.nan, 0.4],
        }
    )
    esm = pd.Series({"t0": -1.0, "b0": -2.0, "t1": -1.5, "b1": -1.0})
    f = a3.pair_features(pf, esm).set_index("pair_id")
    assert f.loc["D#0", "d_esm"] == pytest.approx(1.0) and f.loc["D#0", "d_llm"] == pytest.approx(0.6)
    assert f.loc["D#1", "d_llm"] == 0.0 and bool(f.loc["D#1", "llm_missing"])


# ------------------------------------------------------------------------------------------------ A4
def test_a4_labels_and_sizes():
    assert a4.label("facebook/esm2_t6_8M_UR50D") == "8M"
    assert a4.label("facebook/esm2_t36_3B_UR50D") == "3B"
    assert sorted(a4.SIZES.values()) == list(a4.SIZES.values())


def test_a4_reproduction_check():
    ref = pd.Series({"a": -1.0, "b": -2.0, "c": 0.0})
    assert a4.check_reproduction(pd.Series({"a": -1.0, "b": -2.0}), ref) == 0.0
    with pytest.raises(ValueError):
        a4.check_reproduction(pd.Series({"a": -1.1, "b": -2.0}), ref)
    with pytest.raises(ValueError):
        a4.check_reproduction(pd.Series({"z": -1.0}), ref)


def test_a4_test_pair_items():
    items = pd.DataFrame(
        {"split": ["test", "test", "test", "dev"], "kind": ["broken", "wt", "tolerated", "broken"]}
    )
    assert a4.test_pair_items(items)["kind"].tolist() == ["broken", "tolerated"]


# ------------------------------------------------------------------------------------------------ A5
def test_a5_entropy_end_distance_tertile():
    assert a5.entropy_bits("AAAA") == 0.0
    assert a5.entropy_bits("ACDEFGHIKLMNPQRSTVWY") == pytest.approx(math.log2(20))
    assert (
        a5.end_distance("L1P", 40) == 0
        and a5.end_distance("L40P", 40) == 0
        and a5.end_distance("L10P", 40) == 9
    )
    with pytest.raises(ValueError):
        a5.end_distance("L41P", 40)
    t = a5.tertile(pd.Series([1, 2, 3, 4, 5, 6]))
    assert t.tolist() == ["low", "low", "mid", "mid", "high", "high"]
