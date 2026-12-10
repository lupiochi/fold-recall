"""Measurement C: the tables and the statistic of foldrecall.exposure, on hand-made cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from foldrecall import exposure as X
from foldrecall import stats


def srow(item, w, counted, nonzero, errors=0, max_count=0, form="ids"):
    return {
        "id": item,
        "form": form,
        "w": w,
        "n_windows": counted + errors,
        "n_counted": counted,
        "n_error": errors,
        "n_skipped": 0,
        "n_nonzero": nonzero,
        "frac_nonzero": nonzero / counted if counted else None,
        "max_count": max_count,
        "median_count": 0,
        "longest_covered": 0,
    }


def ids_frame(pairs):
    return pd.DataFrame(pairs, columns=["item_id", "kind"])


# ---------------------------------------------------------------- sequences


def test_found_covered_and_complete():
    summary = pd.DataFrame(
        [srow("a", 16, 4, 1, max_count=7), srow("b", 16, 4, 4, max_count=90), srow("c", 16, 4, 0)]
    )
    table = X.sequence_table(summary, ids_frame([("a", "wt"), ("b", "wt"), ("c", "shuffled")]), lengths=(16,))
    got = table.set_index("item_id")
    assert got["complete"].tolist() == [True, True, True]
    assert got["found"].tolist() == [True, True, False]
    assert got["covered"].tolist() == [False, True, False]
    assert got.loc["a", "frac_nonzero"] == 0.25 and got.loc["b", "max_count"] == 90


def test_a_failed_query_is_never_a_zero():
    summary = pd.DataFrame([srow("a", 16, 3, 0, errors=1), srow("b", 16, 0, 0)])
    table = X.sequence_table(summary, ids_frame([("a", "wt"), ("b", "wt"), ("c", "wt")]), lengths=(16,))
    assert not table["complete"].any()  # a: one failed window; b: nothing counted; c: absent
    assert table["found"].isna().all() and table["covered"].isna().all()
    assert np.isnan(table["frac_nonzero"]).all()


def test_only_the_token_id_form_is_read_and_each_length_has_its_row():
    summary = pd.DataFrame([srow("a", 16, 4, 0), srow("a", 16, 4, 4, form="text"), srow("a", 24, 3, 2)])
    table = X.sequence_table(summary, ids_frame([("a", "wt")]))
    assert table["w"].tolist() == [16, 24]
    assert table["found"].tolist() == [False, True]


def test_malformed_inputs_are_refused():
    ids = ids_frame([("a", "wt")])
    with pytest.raises(ValueError, match="two rows"):
        X.sequence_table(pd.DataFrame([srow("a", 16, 4, 0), srow("a", 16, 4, 1)]), ids)
    with pytest.raises(ValueError, match="more windows found"):
        X.sequence_table(pd.DataFrame([srow("a", 16, 2, 3)]), ids)
    with pytest.raises(ValueError, match="listed twice"):
        X.sequence_table(pd.DataFrame([srow("a", 16, 2, 1)]), ids_frame([("a", "wt"), ("a", "wt")]))
    with pytest.raises(ValueError, match="unknown kinds"):
        X.sequence_table(pd.DataFrame([srow("a", 16, 2, 1)]), ids_frame([("a", "broken")]))


def small_world():
    """Three domains: d1 found, d2 not found, d3 not searched at all."""
    items = pd.DataFrame(
        {
            "item_id": ["w1", "s1", "w2", "s2", "w3", "s3"],
            "domain": ["d1", "d1", "d2", "d2", "d3", "d3"],
            "kind": ["wt", "shuffled"] * 3,
            "split": ["test"] * 4 + ["dev"] * 2,
        }
    )
    strata = pd.DataFrame(
        {
            "domain": ["d1", "d2", "d3"],
            "provenance": ["natural", "design", "natural"],
            "unit_corrected": ["u1", "u2", "u3"],
            "registered_unit": ["r1", "r2", "r3"],
        }
    )
    summary = pd.DataFrame(
        [
            srow("w1", 16, 4, 4, max_count=50),
            srow("s1", 16, 4, 0),
            srow("w2", 16, 4, 0),
            srow("s2", 16, 4, 1, max_count=2),
        ]
    )
    ids = ids_frame([("w1", "wt"), ("s1", "shuffled"), ("w2", "wt"), ("s2", "shuffled")])
    return X.sequence_table(summary, ids, lengths=(16,)), items, strata


def test_domain_table_joins_wild_type_shuffle_units_and_provenance():
    seqs, items, strata = small_world()
    table = X.domain_table(seqs, items, strata).set_index("domain")
    assert table.loc["d1", "wt_found_16"] and table.loc["d1", "wt_covered_16"]
    assert not table.loc["d1", "shuffled_found_16"] and table.loc["d2", "shuffled_found_16"]
    assert not table.loc["d2", "wt_found_16"] and table.loc["d1", "wt_max_16"] == 50
    assert not table.loc["d3", "wt_complete_16"] and pd.isna(table.loc["d3", "wt_found_16"])
    assert table.loc["d2", ["provenance", "unit_corrected", "unit_registered", "split"]].tolist() == [
        "design",
        "u2",
        "r2",
        "test",
    ]


def test_domain_table_refuses_what_it_cannot_place():
    seqs, items, strata = small_world()
    with pytest.raises(ValueError, match="no provenance"):
        X.domain_table(seqs, items, strata[strata["domain"] != "d2"])
    with pytest.raises(ValueError, match="not a wild-type or shuffled item"):
        X.domain_table(seqs, items[items["item_id"] != "w1"], strata)


def test_description_counts_by_scope():
    seqs, items, strata = small_world()
    rows = X.description(X.domain_table(seqs, items, strata), lengths=(16,)).set_index(["scope", "kind"])
    assert rows.loc[("all domains", "wt"), ["n", "n_complete", "n_found", "n_covered"]].tolist() == [
        3,
        2,
        1,
        1,
    ]
    assert rows.loc[("test", "shuffled"), ["n", "n_complete", "n_found"]].tolist() == [2, 2, 1]
    assert rows.loc[("test: natural", "wt"), "share_found"] == 1.0
    assert rows.loc[("test: design", "wt"), "share_found"] == 0.0
    assert rows.loc[("test: design_pdb", "wt"), "n"] == 0 and np.isnan(
        rows.loc[("test: design_pdb", "wt"), "share_found"]
    )


# ---------------------------------------------------------------- the gate


def gate_frame(found16, found24, n=108, incomplete16=0, incomplete24=0):
    frame = pd.DataFrame({"domain": [f"d{i}" for i in range(n)]})
    for w, found, incomplete in ((16, found16, incomplete16), (24, found24, incomplete24)):
        frame[f"shuffled_complete_{w}"] = [i >= incomplete for i in range(n)]
        flags = [pd.NA if i < incomplete else i < incomplete + found for i in range(n)]
        frame[f"shuffled_found_{w}"] = pd.array(flags, dtype="boolean")
    return frame


@pytest.mark.parametrize(
    ("found16", "found24", "expected"),
    [(0, 0, 16), (5, 0, 16), (6, 0, 24), (40, 5, 24), (6, 6, None), (108, 108, None)],
)
def test_the_gate_is_decided_by_the_shuffles(found16, found24, expected):
    gate = X.specificity_gate(gate_frame(found16, found24))
    assert gate["primary_w"] == expected
    assert gate["shuffles_found_16"] == found16 and gate["n_shuffles"] == 108


def test_the_gate_is_undecided_while_a_shuffle_is_incomplete():
    gate = X.specificity_gate(gate_frame(0, 0, incomplete16=1))
    assert gate["primary_w"] is None and gate["reason"].startswith("undecided")
    gate = X.specificity_gate(gate_frame(6, 0, incomplete24=2))  # 16 fails, 24 cannot be read yet
    assert gate["primary_w"] is None and "24" in gate["reason"]
    assert X.specificity_gate(gate_frame(2, 0, incomplete24=2))["primary_w"] == 16  # 24 is not needed


# ---------------------------------------------------------------- the statistic


def flat(spec):
    """spec: (unit, domain, found, scores) per domain -> the four per-pair arrays."""
    scores, domain, unit, found = [], [], [], []
    for u, d, f, values in spec:
        for value in values:
            scores.append(value)
            domain.append(d)
            unit.append(u)
            found.append(f)
    return np.array(scores, float), np.array(domain), np.array(unit), np.array(found, bool)


def test_difference_by_hand():
    spec = [
        ("u1", "d1", True, [1, 1]),
        ("u2", "d2", True, [1, 0]),
        ("u3", "d3", False, [0, 0]),
        ("u4", "d4", False, [1, 0.5]),
    ]
    out = X.group_difference(*flat(spec), min_units=1, n_boot=200, n_perm=200)
    assert out["acc_found"] == pytest.approx(0.75) and out["acc_not"] == pytest.approx(0.375)
    assert out["diff"] == pytest.approx(0.375)
    assert (out["n_units_found"], out["n_units_not"], out["n_pairs_found"], out["n_domains_not"]) == (
        2,
        2,
        4,
        2,
    )


def test_a_unit_counts_once_however_many_pairs_it_has():
    spec = [
        ("big", "a", True, [1, 1]),
        ("big", "b", True, [1, 1]),
        ("big", "c", True, [1, 1]),
        ("small", "d", True, [0, 0]),
        ("x", "e", False, [0, 0]),
        ("y", "f", False, [0, 0]),
    ]
    out = X.group_difference(*flat(spec), min_units=1, n_boot=200, n_perm=200)
    assert out["acc_found"] == pytest.approx(0.5)  # two units, not 6 of 8 pairs
    assert out["n_units_found"] == 2 and out["n_domains_found"] == 4


def test_a_unit_with_both_kinds_of_domain_enters_both_groups():
    spec = [
        ("u", "d1", True, [1, 1]),
        ("u", "d2", False, [0, 0]),
        ("v", "d3", True, [0, 0]),
        ("w", "d4", False, [1, 1]),
    ]
    out = X.group_difference(*flat(spec), min_units=1, n_boot=200, n_perm=200)
    assert out["acc_found"] == pytest.approx(0.5) and out["acc_not"] == pytest.approx(0.5)
    assert out["diff"] == pytest.approx(0.0) and out["n_units_found"] == 2 and out["n_units_not"] == 2


def test_the_permutation_p_matches_the_exact_count_on_a_tiny_case():
    spec = [
        ("u1", "d1", True, [1, 1]),
        ("u2", "d2", True, [1, 1]),
        ("u3", "d3", False, [0, 0]),
        ("u4", "d4", False, [0, 0]),
    ]
    out = X.group_difference(*flat(spec), min_units=1, n_boot=500, n_perm=30_000)
    assert out["diff"] == pytest.approx(1.0)
    assert out["p"] == pytest.approx(1 / 3, abs=0.02)  # 2 of the 6 relabellings are as extreme
    assert out["n_perm"] == 30_000


def many_units(n_each, found_score, other_score):
    spec = [(f"f{i}", f"df{i}", True, [found_score(i), found_score(i)]) for i in range(n_each)]
    spec += [(f"n{i}", f"dn{i}", False, [other_score(i), other_score(i)]) for i in range(n_each)]
    return flat(spec)


def test_a_clear_difference_and_no_difference():
    clear = X.group_difference(*many_units(15, lambda i: 1.0, lambda i: 0.0), n_boot=1000, n_perm=5000)
    assert clear["enough"] and clear["p"] == pytest.approx(1 / 5001) and clear["ci_low"] == pytest.approx(1.0)
    none = X.group_difference(*many_units(15, lambda i: i % 2, lambda i: i % 2), n_boot=1000, n_perm=5000)
    assert none["diff"] == pytest.approx(0.0) and none["p"] == pytest.approx(1.0)
    assert none["ci_low"] < 0 < none["ci_high"]


def test_same_seed_same_numbers_and_the_interval_brackets_the_estimate():
    args = many_units(12, lambda i: (i % 4) / 3, lambda i: (i % 3) / 3)
    a = X.group_difference(*args, n_boot=2000, n_perm=4000, seed=3)
    b = X.group_difference(*args, n_boot=2000, n_perm=4000, seed=3)
    assert a == b
    assert a["ci_low"] <= a["diff"] <= a["ci_high"] and 0 < a["p"] <= 1 and a["boot_dropped"] == 0


def test_too_few_units_gives_means_and_nothing_else():
    out = X.group_difference(*many_units(3, lambda i: 1.0, lambda i: 0.0), n_boot=500, n_perm=500)
    assert not out["enough"] and out["diff"] == pytest.approx(1.0)
    assert np.isnan(out["p"]) and np.isnan(out["ci_low"]) and out["n_perm"] == 0


def test_interval_without_a_test():
    out = X.group_difference(
        *many_units(12, lambda i: 1.0, lambda i: i % 2), n_boot=500, n_perm=500, test=False
    )
    assert np.isnan(out["p"]) and np.isfinite(out["ci_low"]) and out["n_perm"] == 0


def test_bad_inputs_are_refused():
    scores, domain, unit, found = flat([("u1", "d1", True, [1, 1]), ("u2", "d2", False, [0, 0])])
    with pytest.raises(ValueError, match="not finite"):
        X.group_difference(np.array([1, np.nan, 0, 0]), domain, unit, found)
    with pytest.raises(ValueError, match="two units"):
        X.group_difference(scores, domain, np.array(["u1", "u9", "u2", "u2"]), found)
    with pytest.raises(ValueError, match="found flag differs"):
        X.group_difference(scores, domain, unit, np.array([True, False, False, False]))


def test_relabelling_keeps_units_together_and_the_number_found():
    # six single-domain units (3 found) and three two-domain units with patterns (1,1), (1,0), (0,0)
    unit_idx = np.array([0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8])
    found = np.array([1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0], float)
    labels = X.permuted_labels(np.random.default_rng(0), found, unit_idx, 4000)
    assert labels.shape == (4000, 12) and set(np.unique(labels)) == {0.0, 1.0}
    assert (labels[:, :6].sum(axis=1) == 3).all()  # singles stay among singles
    pairs = labels[:, 6:].reshape(4000, 3, 2).sum(axis=2)
    assert (np.sort(pairs, axis=1) == np.array([0, 1, 2])).all()  # whole patterns move, none is split
    assert len(np.unique(labels, axis=0)) > 100  # and they do move
    mixed = labels[:, 6:].reshape(4000, 3, 2)
    mixed = mixed[mixed.sum(axis=2) == 1]
    assert 0.4 < mixed[:, 0].mean() < 0.6  # either domain of a mixed unit


# ---------------------------------------------------------------- the table of analyses


def synthetic(n=40, seed=0):
    rng = np.random.default_rng(seed)
    names = [f"d{i:02d}" for i in range(n)]
    domains = pd.DataFrame(
        {
            "domain": names,
            "split": "test",
            "provenance": ["natural" if i < 24 else "design" for i in range(n)],
            "unit_corrected": [f"u{i}" for i in range(n)],
            "unit_registered": [f"u{i}" for i in range(n)],
        }
    )
    for w, flags in ((16, [i % 2 == 0 for i in range(n)]), (24, [i % 4 == 0 for i in range(n)])):
        domains[f"wt_complete_{w}"] = True
        domains[f"wt_found_{w}"] = pd.array(flags, dtype="boolean")
        domains[f"wt_covered_{w}"] = pd.array(
            [f and i % 8 == 0 for i, f in enumerate(flags)], dtype="boolean"
        )
    pairs = pd.DataFrame(
        {"pair_id": [f"{d}#{k}" for d in names for k in (0, 1)], "domain": [d for d in names for _ in (0, 1)]}
    )
    for column in (*X.TESTED, *X.DESCRIBED):
        pairs[column] = rng.choice([0.0, 0.5, 1.0], size=len(pairs))
    return pairs, domains


def test_three_tests_one_holm_family_and_descriptions_without_p():
    pairs, domains = synthetic()
    table = X.accuracy_by_exposure(pairs, domains, 16, n_boot=300, n_perm=600)
    assert len(table) == 3 * 9 * 3  # definitions x score columns x subsets
    tested = table[table["tested"]]
    assert sorted(tested["score"]) == sorted(X.TESTED)
    assert set(tested["subset"]) == {"all"} and set(tested["definition"]) == {"found_16"}
    assert tested["p"].notna().all()
    assert np.allclose(tested["p_holm"], stats.holm(tested["p"].to_numpy()))
    rest = table[~table["tested"]]
    assert rest["p"].isna().all() and rest["p_holm"].isna().all()
    assert set(table["definition"]) == {"found_16", "covered_16", "found_24"}
    natural = table[(table["subset"] == "natural") & (table["definition"] == "found_16")].iloc[0]
    assert natural["n_domains_found"] == 12 and natural["n_domains_not"] == 12 and natural["enough"]
    design = table[(table["subset"] == "design") & (table["definition"] == "found_16")].iloc[0]
    assert not design["enough"] and np.isnan(design["ci_low"])  # 8 units per group: described only


def test_the_other_length_can_be_primary_and_nothing_else_is():
    pairs, domains = synthetic()
    table = X.accuracy_by_exposure(pairs, domains, 24, n_boot=200, n_perm=300)
    assert set(table.loc[table["tested"], "definition"]) == {"found_24"}
    with pytest.raises(ValueError, match="16 or 24"):
        X.accuracy_by_exposure(pairs, domains, 12)


def test_an_unfinished_search_is_not_analysed():
    pairs, domains = synthetic()
    broken = domains.copy()
    broken.loc[3, "wt_complete_16"] = False
    with pytest.raises(ValueError, match="incomplete at 16"):
        X.accuracy_by_exposure(pairs, broken, 16, n_boot=100, n_perm=100)
    with pytest.raises(ValueError, match="were not searched"):
        X.accuracy_by_exposure(pairs, domains.iloc[1:], 16, n_boot=100, n_perm=100)
    dev = domains.copy()
    dev.loc[0, "split"] = "dev"
    with pytest.raises(ValueError, match="not of the test split"):
        X.accuracy_by_exposure(pairs, dev, 16, n_boot=100, n_perm=100)


def reading_rows(
    p_holm=0.01, diff=0.2, natural_low=0.05, natural_enough=True, burial_low=-0.1, burial_enough=True
):
    base = {"definition": "found_16", "enough": True, "ci_low": 0.0, "diff": 0.0, "p_holm": np.nan}
    rows = [
        {**base, "score": "score_fable_L", "subset": "all", "tested": True, "diff": diff, "p_holm": p_holm},
        {
            **base,
            "score": "score_fable_L",
            "subset": "natural",
            "tested": False,
            "ci_low": natural_low,
            "enough": natural_enough,
        },
        {
            **base,
            "score": X.BURIAL,
            "subset": "all",
            "tested": False,
            "ci_low": burial_low,
            "enough": burial_enough,
        },
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, "shown"),
        ({"p_holm": 0.2}, "not shown"),  # (a) the tested difference
        ({"diff": -0.2}, "not shown"),  # (a) and it has to be positive
        ({"natural_low": -0.01}, "not shown"),  # (b) inside the natural domains
        ({"natural_enough": False}, "not shown"),
        ({"natural_enough": np.nan}, "not shown"),
        ({"burial_low": 0.03}, "not shown"),  # (c) the burial rule shows it too
        ({"burial_enough": False}, "not shown"),
    ],
)
def test_the_reading_needs_all_three_conditions(change, expected):
    out = X.reading(reading_rows(**change))
    assert out["reading"].tolist() == [expected]


def test_recognition_table_counts():
    _, domains = synthetic(n=8)
    arm_p = pd.DataFrame(
        {
            "domain": list(domains["domain"]) * 2,
            "model": ["m1"] * 8 + ["m2"] * 8,
            "recognised_corrected": [True, True, False, False] * 2 + [False] * 8,
        }
    )
    out = X.recognition_table(arm_p, domains, 16).set_index("model")
    # found at 16: domains 0, 2, 4, 6;  m1 recognises 0, 1, 4, 5
    assert out.loc[
        "m1", ["found_recognised", "found_not_recognised", "not_found_recognised", "not_found_not_recognised"]
    ].tolist() == [2, 2, 2, 2]
    assert out.loc["m2", "share_recognised_found"] == 0.0 and out.loc["m1", "n_domains"] == 8
