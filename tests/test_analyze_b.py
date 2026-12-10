"""Offline tests of the reusable logic of the exploratory analyses B1 and B3 (steps/analyze_b1_shortcuts.py,
steps/analyze_b3_dependence.py). No network, key or GPU."""

import importlib.util
import math
import pathlib

import numpy as np
import pandas as pd
import pytest

from foldrecall import analysis, baselines, stats

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "steps"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b1 = _load("analyze_b1_shortcuts")
b3 = _load("analyze_b3_dependence")
a5 = _load("analyze_a5_errors")

WT = "MKLVAEGSTRDWQNPFYHIC"[:19] + "A"  # 20 residues, no repeated trouble


def _items(wt=WT, domain="2JWT.pdb", unit="c155", muts=(("broken", 0, 10, "P"), ("tolerated", 0, 1, "P"))):
    """A wild-type row plus variant rows (kind, pair, 1-based position, new residue) in the items_private layout."""
    rows = [
        {
            "domain": domain,
            "unit": unit,
            "stratum": "natural",
            "split": "test",
            "dg_wt": 3.0,
            "kind": "wt",
            "pair": -1,
            "seq": wt,
            "mutation": "",
            "dg": 3.0,
            "length": len(wt),
            "item_id": f"{domain}-wt",
        }
    ]
    for kind, pair, pos, new in muts:
        m = f"{wt[pos - 1]}{pos}{new}"
        seq = baselines.apply_mutation(wt, baselines.parse_mutation(m))
        rows.append(
            {
                "domain": domain,
                "unit": unit,
                "stratum": "natural",
                "split": "test",
                "dg_wt": 3.0,
                "kind": kind,
                "pair": pair,
                "seq": seq,
                "mutation": m,
                "dg": -0.5 if kind == "broken" else 3.1,
                "length": len(wt),
                "item_id": f"{domain}-{kind}-{pair}",
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ B1 features
def test_b1_position_features_match_a5_and_end_plus_middle_is_constant():
    n = 17
    for pos in range(1, n + 1):
        f = b1.position_features(f"A{pos}G", n)
        assert f["pos"] == pos
        assert f["end_distance"] == a5.end_distance(f"A{pos}G", n)
        # within one chain (one length) rules (i) and (iii) are the same ranking: their sum is fixed
        assert f["end_distance"] + f["middle_distance"] == pytest.approx((n - 1) / 2)
    assert b1.position_features("A1G", n)["relative_position"] == 0.0
    assert b1.position_features(f"A{n}G", n)["relative_position"] == 1.0
    with pytest.raises(ValueError):
        b1.position_features("A18G", n)
    with pytest.raises(ValueError):
        b1.position_features("A0G", n)


def test_b1_kd_window_is_cut_at_the_ends():
    kd = baselines.KYTE_DOOLITTLE
    seq = "IIIRRRRRRRRRRRRRRRRK"
    assert b1.kd_window(seq, 10) == pytest.approx(kd["R"])  # full 7-residue window
    assert b1.kd_window(seq, 1) == pytest.approx((3 * kd["I"] + kd["R"]) / 4)  # positions 1..4 only
    assert b1.kd_window(seq, 20) == pytest.approx((3 * kd["R"] + kd["K"]) / 4)  # positions 17..20 only
    assert b1.kd_window(seq, 3) == pytest.approx((3 * kd["I"] + 3 * kd["R"]) / 6)
    with pytest.raises(ValueError):
        b1.kd_window(seq, 21)


def test_b1_item_features_wild_type_window_differs_only_by_the_replaced_residue():
    items = _items()
    f = b1.item_features(items)
    assert set(f.index) == {"2JWT.pdb-broken-0", "2JWT.pdb-tolerated-0"}
    kd = baselines.KYTE_DOOLITTLE
    r = f.loc["2JWT.pdb-broken-0"]  # position 10, full window of 7
    assert r["kd_window_wt"] - r["kd_window_variant"] == pytest.approx((kd[WT[9]] - kd["P"]) / 7)
    t = f.loc["2JWT.pdb-tolerated-0"]  # position 1, window of 4
    assert t["kd_window_wt"] - t["kd_window_variant"] == pytest.approx((kd[WT[0]] - kd["P"]) / 4)
    assert r["end_distance"] == 9 and t["end_distance"] == 0


def test_b1_item_features_refuse_a_sequence_that_is_not_the_stated_substitution():
    items = _items()
    i = items.index[items["kind"] == "broken"][0]
    items.loc[i, "seq"] = WT  # the wild type, not the variant
    with pytest.raises(ValueError):
        b1.item_features(items)


def test_b1_rule_directions_on_a_central_broken_and_terminal_tolerated_pair():
    items = _items()
    pairs = analysis.pair_table(items)
    scores = {
        k: analysis.score_pairs(pairs, s) for k, s in b1.rule_item_scores(b1.item_features(items)).items()
    }
    assert scores["end_distance"].tolist() == [1.0]  # broken site is farther from the ends
    assert scores["middle_distance"].tolist() == [1.0]
    assert scores["relative_position"].tolist() == [1.0]  # broken site is later
    d = b1.pair_differences(pairs, b1.item_features(items), ["end_distance", "pos"])
    assert d.tolist() == [[0 - 9, 1 - 10]]


def test_b1_rules_cover_the_five_named_rules_and_only_one_needs_the_wild_type():
    assert list(b1.RULES) == [
        "end_distance",
        "relative_position",
        "middle_distance",
        "kd_window_variant",
        "kd_window_wt",
    ]
    assert [k for k, v in b1.RULES.items() if v[2]] == ["kd_window_wt"]
    assert "kd_window_wt" not in b1.LR_FEATURES and len(b1.LR_FEATURES) == 4


def test_b1_corrected_units_merge_cluster_and_same_protein():
    wt = pd.DataFrame(
        {"domain": ["2JWT.pdb", "v2_2HDZ.pdb", "5UYO.pdb", "HEEH_rd4_0097.pdb", "HHH_rd1_0142.pdb"]}
    )
    clusters = pd.Series(
        {
            "2JWT.pdb": "155",
            "v2_2HDZ.pdb": "155",
            "5UYO.pdb": "7",
            "HEEH_rd4_0097.pdb": "HEEH",
            "HHH_rd1_0142.pdb": "HHH",
        }
    )
    u = b1.corrected_units(wt, clusters)
    assert u["2JWT.pdb"] == u["v2_2HDZ.pdb"] == "c155"  # same numeric cluster across registered strata
    assert u["5UYO.pdb"] == u["HEEH_rd4_0097.pdb"] == "c7"  # same protein under two names
    assert u["HHH_rd1_0142.pdb"] == "HHH_rd1_0142.pdb"  # a design without a numeric cluster is its own unit
    with pytest.raises(ValueError):
        b1.corrected_units(wt, clusters.drop("2JWT.pdb"))


def test_b1_labelled_pairs_carry_corrected_unit_and_provenance():
    items = pd.concat(
        [_items(), _items(domain="HHH_rd1_0142.pdb", unit="HHH_rd1_0142.pdb")], ignore_index=True
    )
    clusters = pd.Series({"2JWT.pdb": "155", "HHH_rd1_0142.pdb": "HHH"})
    p = b1.labelled_pairs(items, clusters)
    assert p.set_index("domain")["unit_corrected"].to_dict() == {
        "2JWT.pdb": "c155",
        "HHH_rd1_0142.pdb": "HHH_rd1_0142.pdb",
    }
    assert p.set_index("domain")["provenance"].to_dict() == {
        "2JWT.pdb": "natural",
        "HHH_rd1_0142.pdb": "design",
    }


def test_b1_overlap_counts_ties_are_not_right():
    rule = np.array([1.0, 1.0, 0.0, 0.5, 0.0])
    model = np.array([1.0, 0.5, 1.0, 1.0, 0.0])
    c = b1.overlap_counts(rule, model)
    assert (c["both_right"], c["rule_only_right"], c["model_only_right"], c["neither_right"]) == (1, 1, 2, 1)
    assert c["rule_ties"] == 1 and c["model_ties"] == 1
    assert c["p_model_right_given_rule_right"] == 0.5
    assert c["p_model_right_given_rule_not_right"] == pytest.approx(2 / 3)
    assert sum(c[k] for k in ("both_right", "rule_only_right", "model_only_right", "neither_right")) == 5


# ------------------------------------------------------------------------------------------------ B3
def test_b3_tertile_matches_a5_with_ties():
    rng = np.random.default_rng(1)
    v = pd.Series(rng.integers(30, 45, size=100).astype(float))
    lab, cuts = b3.tertile(v)
    assert lab.tolist() == a5.tertile(v).tolist()
    assert cuts == tuple(np.quantile(v, [1 / 3, 2 / 3]))
    for level in b3.BIN_ORDER:  # tied values stay in one bin
        vals = set(v[lab == level])
        assert not vals & set(v[lab != level])


def test_b3_bin_difference_point_equals_unit_means_of_each_bin():
    scores = np.array([1, 0, 1, 1, 0.5, 0, 1, 0], float)
    units = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    bins = np.array(["low", "high", "low", "high", "low", "high", "low", "low"])
    d, lo, hi = b3.bin_difference(scores, units, bins, n_boot=2000)
    m_hi = stats.unit_means(scores[bins == "high"], units[bins == "high"])[1]
    m_lo = stats.unit_means(scores[bins == "low"], units[bins == "low"])[1]
    assert d == pytest.approx(m_hi - m_lo)
    assert lo <= d <= hi
    assert b3.bin_difference(scores, units, bins, n_boot=2000) == (d, lo, hi)  # deterministic for a seed


def test_b3_bin_difference_degenerate_cases():
    units = np.repeat(np.arange(10), 2).astype(str)
    bins = np.tile(["low", "high"], 10)
    scores = np.where(bins == "high", 1.0, 0.0)
    assert b3.bin_difference(scores, units, bins, n_boot=500) == (1.0, 1.0, 1.0)
    one = np.array(["low", "low", "high", "low"])
    d, lo, hi = b3.bin_difference(np.array([1.0, 0, 1, 0]), np.array(["a", "b", "c", "d"]), one, n_boot=100)
    assert d == pytest.approx(1.0 - 1 / 3) and math.isnan(lo) and math.isnan(hi)


def test_b3_unit_bootstrap_spearman():
    x = np.arange(12, dtype=float)
    units = np.repeat(["u1", "u2", "u3", "u4", "u5", "u6"], 2)
    rho, lo, hi = b3.unit_bootstrap_spearman(x, 2 * x + 1, units, n_boot=300)
    assert [rho, lo, hi] == pytest.approx([1.0, 1.0, 1.0])
    rho, lo, hi = b3.unit_bootstrap_spearman(x, -x, units, n_boot=300)
    assert rho == pytest.approx(-1.0) and hi == pytest.approx(-1.0)
    rng = np.random.default_rng(3)
    y = rng.normal(size=12)
    first = b3.unit_bootstrap_spearman(x, y, units, n_boot=300, seed=5)
    assert first == b3.unit_bootstrap_spearman(x, y, units, n_boot=300, seed=5)
    assert first[1] <= first[0] <= first[2]
    one = b3.unit_bootstrap_spearman(x, y, np.repeat("u", 12), n_boot=10)
    assert math.isnan(one[1]) and math.isnan(one[2])


def test_b3_impute_median_counts_missing():
    v, n = b3.impute_median([0.2, np.nan, 0.6, 0.4])
    assert n == 1 and v.tolist() == [0.2, 0.4, 0.6, 0.4]
    v, n = b3.impute_median([0.1, 0.3])
    assert n == 0 and v.tolist() == [0.1, 0.3]


def test_b3_sets_and_factors_are_the_fixed_ones():
    assert b3.LLM_SETS == b1.LLM_SETS
    assert list(b3.FACTORS) == ["gap", "dg_wt", "length"]
    assert b3.MIN_UNITS == 20 and (b3.N_BOOT, b3.SEED) == (10000, 0)
