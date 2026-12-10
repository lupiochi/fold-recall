"""Analysis helpers of arm O and arm G (foldrecall.openarm), on small hand-made tables."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from foldrecall import exposure, openarm, retrieval


def write_records(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def record(item_id, score=0.0, model="Qwen/Qwen3-8B", readout="Y", **extra):
    base = {
        "readout": readout,
        "item_id": item_id,
        "model": model,
        "tag": "q8",
        "revision": "a" * 40,
        "length": 40,
        "problems": [],
        "score": score,
        "form": "chat",
        "low_joint_mass": False,
        "joint_mass": 0.9,
    }
    base.update(extra)
    return base


def pairs_frame(n_units=4, pairs_per_unit=2):
    rows = []
    for u in range(n_units):
        for k in range(pairs_per_unit):
            rows.append(
                {
                    "pair_id": f"d{u}#{k}",
                    "domain": f"d{u}",
                    "pair": k,
                    "id_tol": f"t{u}_{k}",
                    "id_brk": f"b{u}_{k}",
                    "unit": f"r{u}",
                    "unit_corrected": f"c{u // 2}",
                    "stratum": "natural" if u % 2 == 0 else "designed",
                    "provenance": "natural" if u % 2 == 0 else "design",
                }
            )
    return pd.DataFrame(rows)


# ---- records -------------------------------------------------------------------------------------------------
def test_load_records_refuses_mixed_files(tmp_path):
    path = tmp_path / "x.jsonl"
    write_records(path, [record("a"), record("b")])
    assert len(openarm.load_records(str(path), "Y")) == 2
    with pytest.raises(openarm.RecordError):
        openarm.load_records(str(path), "S")
    for bad in (
        [record("a"), record("a")],
        [record("a"), record("b", model="other")],
        [record("a"), record("b", form="plain")],
    ):
        write_records(path, bad)
        with pytest.raises(openarm.RecordError):
            openarm.load_records(str(path), "Y")
    write_records(
        path, [record("a", readout="G", condition="none"), record("b", readout="G", condition="wildtype")]
    )
    with pytest.raises(openarm.RecordError):
        openarm.load_records(str(path), "G", "none")


def test_verbal_table_parses_only_complete_answers(tmp_path):
    good = '{"p_fold": 0.8, "ss": "' + "C" * 40 + '", "contacts": []}'
    path = tmp_path / "v.jsonl"
    write_records(
        path,
        [
            {
                "custom_id": "m_q8_r1_a",
                "item_id": "a",
                "readout": "V",
                "model": "m",
                "revision": "r",
                "text": good,
                "result_type": "succeeded",
                "truncated": False,
                "problems": [],
                "usage": {"output_tokens": 30},
            },
            {
                "custom_id": "m_q8_r1_b",
                "item_id": "b",
                "readout": "V",
                "model": "m",
                "revision": "r",
                "text": good,
                "result_type": "succeeded",
                "truncated": True,
                "problems": [],
                "usage": {"output_tokens": 2048},
            },
        ],
    )
    table = openarm.verbal_table(openarm.load_records(str(path), "V"), {"a": 40, "b": 40})
    assert table.loc[0, "p_fold"] == 0.8 and table.loc[0, "ok"]
    assert not table.loc[1, "answered"] and math.isnan(table.loc[1, "p_fold"])


# ---- pair scores and accuracy --------------------------------------------------------------------------------
def test_pair_scores_ties_and_missing():
    pairs = pairs_frame(2, 2)
    scores = pd.Series(
        {
            "t0_0": 2.0,
            "b0_0": 1.0,
            "t0_1": 1.0,
            "b0_1": 1.0,
            "t1_0": 0.0,
            "b1_0": 3.0,
            "t1_1": np.nan,
            "b1_1": 1.0,
        }
    )
    values, missing = openarm.pair_scores_and_missing(pairs, scores)
    assert values.tolist() == [1.0, 0.5, 0.0, 0.5] and missing.tolist() == [False, False, False, True]
    rows = openarm.accuracy_rows(pairs, values, missing, {"model": "m"})
    top = next(r for r in rows if r["units"] == "corrected" and r["subset"] == "all")
    assert top["ties"] == 1 and top["n_missing"] == 1 and top["n_pairs"] == 4


def test_paired_rows_and_holm():
    pairs = pairs_frame(8, 2)
    a = np.ones(len(pairs))
    b = np.zeros(len(pairs))
    rows = openarm.paired_rows(pairs, a, b, {"comparison": "x"}, tested=True)
    rows += openarm.paired_rows(pairs, b, b, {"comparison": "y"}, tested=True)
    rows += openarm.paired_rows(pairs, a, b, {"comparison": "z"}, tested=False)
    table = openarm.add_holm(pd.DataFrame(rows))
    assert table.loc[table["comparison"] == "x", "diff"].eq(1.0).all()
    assert table.loc[table["comparison"] == "z", "p_holm"].isna().all()
    assert (table.loc[table["tested"], "p_holm"] >= table.loc[table["tested"], "p"]).all()


def test_composition_rule_by_hand():
    series = openarm.composition_scores(["AAC", "AC"], [("x", "AC"), ("y", "CC")])
    assert series["x"] == pytest.approx(math.log(3 / 5) + math.log(2 / 5))
    assert series["y"] == pytest.approx(2 * math.log(2 / 5))


def test_sequence_awareness():
    table = pd.DataFrame(
        {
            "domain": ["d0", "d1", "d2", "d3"],
            "id_wt": ["w0", "w1", "w2", "w3"],
            "id_shuf": ["s0", "s1", "s2", "s3"],
            "unit_corrected": ["u0", "u1", "u2", "u3"],
        }
    )
    scores = pd.Series({"w0": 1, "w1": 1, "w2": 1, "w3": 1, "s0": 0, "s1": 0, "s2": 0, "s3": 0}, dtype=float)
    row = openarm.sequence_awareness(table, scores, {"model": "m"})
    assert row["mean"] == 1.0 and row["n_domains"] == 4 and row["median_wt"] == 1.0
    flipped = openarm.sequence_awareness(table, -scores, {"model": "m"})
    assert flipped["mean"] == 0.0 and not flipped["sequence_aware"]


def test_low_mass_row():
    frame = pd.DataFrame(
        {"item_id": ["a", "b", "c"], "low_joint_mass": [True, True, False], "joint_mass": [0.1, 0.2, 0.9]}
    )
    row = openarm.low_mass_row(frame, ["a", "b", "c"], {"model": "m"})
    assert row["n_low_mass"] == 2 and row["flagged"]


# ---- stratified permutation ----------------------------------------------------------------------------------
def test_one_stratum_gives_the_unstratified_relabelling():
    rng_a, rng_b = np.random.default_rng(1), np.random.default_rng(1)
    found = np.array([1, 0, 0, 1, 0, 1, 0], float)
    unit_idx = np.array([0, 1, 1, 2, 3, 4, 4])
    mine = openarm.stratified_labels(rng_a, found, unit_idx, np.array(["s"] * 5, dtype=object), 50)
    theirs = exposure.permuted_labels(rng_b, found, unit_idx, 50)
    assert np.array_equal(mine, theirs)


def test_stratified_labels_keep_the_found_count_of_each_stratum():
    rng = np.random.default_rng(0)
    found = np.array([1, 1, 0, 0, 0, 1, 0, 0], float)
    unit_idx = np.arange(8)
    strata = np.array(["n", "n", "n", "n", "d", "d", "d", "d"], dtype=object)
    labels = openarm.stratified_labels(rng, found, unit_idx, strata, 200)
    assert (labels[:, :4].sum(axis=1) == 2).all() and (labels[:, 4:].sum(axis=1) == 1).all()


def test_found_aligned_with_provenance_cannot_be_significant():
    n = 30
    domain = [f"d{k}" for k in range(n)]
    stratum = {d: ("natural" if k < 15 else "design") for k, d in enumerate(domain)}
    found = np.array([k < 15 for k in range(n)])
    scores = np.where(found, 1.0, 0.0) + np.linspace(0, 0.01, n)
    result = openarm.stratified_difference(scores, domain, domain, found, stratum, n_perm=500, n_boot=200)
    assert result["diff"] > 0.9 and result["p"] == 1.0
    plain = exposure.group_difference(scores, domain, domain, found, n_perm=500, n_boot=200)
    assert plain["p"] < 0.01  # the unstratified test calls the same data a difference


def test_a_planted_effect_inside_strata_is_found():
    rng = np.random.default_rng(4)
    n = 60
    domain = [f"d{k}" for k in range(n)]
    stratum = {d: ("natural" if k % 2 else "design") for k, d in enumerate(domain)}
    found = np.array([k % 4 in (0, 1) for k in range(n)])
    scores = found * 1.0 + rng.normal(0, 0.2, n)
    result = openarm.stratified_difference(scores, domain, domain, found, stratum, n_perm=2000, n_boot=200)
    assert result["diff"] > 0.7 and result["p"] < 0.01 and result["ci_low"] > 0


def test_reading_exposure():
    assert openarm.reading_exposure({"p_holm": 0.01, "diff": 0.2}) == "shown"
    assert openarm.reading_exposure({"p_holm": 0.01, "diff": -0.2}) == "not shown"
    assert openarm.reading_exposure({"p_holm": 0.01, "diff": 0.2}, {"p": 0.01}) == "not shown"
    assert openarm.reading_exposure({"p_holm": 0.2, "diff": 0.2}, {"p": 0.5}) == "not shown"


def test_memory_gaps():
    table = pd.DataFrame(
        {
            "domain": ["d0"],
            "unit": ["r0"],
            "unit_corrected": ["c0"],
            "provenance": ["natural"],
            "id_wt": ["w"],
            "id_shuf": ["s"],
        }
    )
    frame = pd.DataFrame(
        {
            "item_id": ["w", "s"],
            "ll_contiguous": [-50.0, -80.0],
            "ll_spaced": [-60.0, -70.0],
            "identity": [0.5, 0.1],
            "lcp": [7, 0],
        }
    )
    gaps = openarm.memory_gaps(table, frame)
    assert gaps.loc[0, "gap_ll_contiguous"] == 30.0 and gaps.loc[0, "gap_lcp"] == 7


# ---- ladder --------------------------------------------------------------------------------------------------
def test_parent_like_matches_retrieval():
    row = "A" * 19 + "C"
    for identity, text in ((0.96, row), (0.96, "." * 3 + row[3:]), (0.9, row)):
        hit = {"identity": identity, "row": text}
        expected = identity >= retrieval.PARENT_MIN_IDENTITY and retrieval.row_coverage(text) >= 0.9
        assert openarm.parent_like(hit) == expected
    flags = openarm.context_flags(
        [
            {"item_id": "a", "cap": 1.0, "rag": [{"identity": 0.99, "row": row}], "profile_loglik": -3.0},
            {"item_id": "b", "cap": 1.0, "rag": [], "profile_loglik": None},
        ]
    )
    assert flags["parent_like"].tolist() == [True, False] and math.isnan(flags.loc[1, "profile_loglik"])


def test_ladder_reading():
    def row(comparison, diff, p_holm=math.nan, ci_low=-1.0, tested=False, model="q8"):
        return {
            "model": model,
            "units": "corrected",
            "comparison": comparison,
            "tested": tested,
            "diff": diff,
            "p_holm": p_holm,
            "ci_low": ci_low,
        }

    rows = [
        row("rag@0.50 - none", 0.1, 0.01, tested=True),
        row("rag@0.90 - none", 0.1, 0.2, tested=True),
        row("rag@1.00 - none", 0.2, 0.001, tested=True),
        row("wildtype - none", 0.3, 0.001, tested=True),
        row("rag@0.50 - distractor@0.50", 0.1, ci_low=0.02),
        row("rag@0.90 - distractor@0.90", 0.1, ci_low=0.05),
        row("rag@1.00 - rag@0.90 (parent-like rows)", 0.0, ci_low=-0.1),
        row("rag@0.50 - distractor@0.50", 0.1, ci_low=0.02, model="q4"),
    ]
    reading = openarm.ladder_reading(pd.DataFrame(rows), "q8").set_index("statement")
    assert reading.loc["relatives help", "shown"] and reading.loc["relatives help", "caps"] == "0.50"
    assert not reading.loc["finding the parent helps", "shown"]
    assert reading.loc["being told what changed helps", "shown"]
