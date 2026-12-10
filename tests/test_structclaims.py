"""Analysis SC: the pure rules of foldrecall.structclaims on synthetic inputs, and steps/analyze_sc.py end to end on a
tiny synthetic data set (6 domains, fake structures, fake answers). Nothing here reads real data."""

import importlib
import importlib.util
import json
import math
import pathlib
import sys
import types

import numpy as np
import pandas as pd
import pytest
from test_structure import _write_pdb, build_backbone

from foldrecall import analysis
from foldrecall import structclaims as sc

CONTACTS = [(1, 20, 0.5), (3, 30, 0.25), (21, 40, 0.4)]


# ------------------------------------------------------------------------------------------ contact number
def test_contact_number_windows_and_weights_by_hand():
    # position 2: window 0 sees no end; window 1 sees ends 1 and 3; window 2 sees ends 1 and 3 as well
    assert sc.contact_number(CONTACTS, 2, 0) == 0.0
    assert sc.contact_number(CONTACTS, 2, 1) == pytest.approx(0.75)
    assert sc.contact_number(CONTACTS, 2, 2) == pytest.approx(0.75)
    assert sc.contact_number(CONTACTS, 2, 2, weighted=False) == 2.0
    # position 21: window 0 sees (21, 40); window 1 also sees end 20 of (1, 20); (3, 30) never
    assert sc.contact_number(CONTACTS, 21, 0) == pytest.approx(0.4)
    assert sc.contact_number(CONTACTS, 21, 1) == pytest.approx(0.9)
    assert sc.contact_number(CONTACTS, 21, 2, weighted=False) == 2.0


def test_window_at_the_sequence_ends_just_has_fewer_positions():
    assert sc.contact_number(CONTACTS, 1, 2) == pytest.approx(
        0.75
    )  # positions -1 and 0 do not exist, nothing wraps
    assert sc.contact_number(CONTACTS, 40, 2) == pytest.approx(0.4)  # 41 and 42 are past the end
    assert sc.contact_number(CONTACTS, 40, 0) == pytest.approx(0.4)
    assert sc.contact_number(CONTACTS, 38, 2) == pytest.approx(0.4)  # 38 + 2 = 40 is inside the window
    assert sc.contact_number(CONTACTS, 37, 2) == 0.0  # 40 is 3 away


def test_a_contact_counts_once_even_with_both_ends_in_the_window():
    assert sc.contact_number([(1, 2, 0.6)], 2, 2) == pytest.approx(
        0.6
    )  # not possible after the separation filter
    assert sc.contact_number([(1, 2, 0.6)], 2, 2, weighted=False) == 1.0


def test_reference_pairs_count_with_weight_one_and_none_is_zero():
    assert sc.contact_number([(1, 20), (3, 30)], 2, 2) == 2.0  # weighted flag with 2-tuples: weight 1
    assert sc.contact_number(None, 5, 2) == 0.0
    assert sc.contact_number([], 5, 2) == 0.0
    assert sc.reference_contacts({(5, 20), (1, 14)}) == [(1, 14), (5, 20)]


def test_contact_number_rejects_bad_input():
    with pytest.raises(ValueError):
        sc.contact_number(CONTACTS, 0, 2)
    with pytest.raises(ValueError):
        sc.contact_number(CONTACTS, 3, -1)


def test_missing_list_is_reported_not_decided_here():
    assert not sc.has_list(None) and not sc.has_list([]) and sc.has_list(CONTACTS)


# ------------------------------------------------------------------------------------------------ pair scores
def test_pair_score_by_hand_and_ties():
    # broken at 2 (c = 0.75), tolerated at 21 (c = 0.9): the rule calls the tolerated one broken -> 0
    assert sc.contact_pair_score(CONTACTS, 2, 21, 2, True) == 0.0
    # swapped roles: the rule is right -> 1
    assert sc.contact_pair_score(CONTACTS, 21, 2, 2, True) == 1.0
    # unweighted with window 2: 2 against 2 -> tie
    assert sc.contact_pair_score(CONTACTS, 2, 21, 2, False) == 0.5
    # window 0: 0.0 against 0.4
    assert sc.contact_pair_score(CONTACTS, 2, 21, 0, True) == 0.0
    # no contact near either position: both 0 -> tie
    assert sc.contact_pair_score(CONTACTS, 10, 35, 1, True) == 0.5


def test_sums_that_are_equal_up_to_rounding_are_ties():
    a = [(1, 20, 0.1), (2, 30, 0.2)]  # 0.1 + 0.2 = 0.30000000000000004
    b = [(11, 35, 0.3)]
    assert sc.compare_numbers(sc.contact_number(a, 1, 2), sc.contact_number(b, 11, 2)) == 0.5


def test_site_reaction_sign():
    wt = [(1, 20, 0.5), (3, 30, 0.25)]
    fewer = [(1, 20, 0.5)]  # the variant answer states fewer contacts around position 3
    more = wt + [(2, 25, 0.5)]
    assert sc.site_reaction(fewer, wt, 3, 2) == pytest.approx(-0.25)
    assert sc.site_reaction(more, wt, 3, 2) == pytest.approx(0.5)
    assert sc.site_reaction(wt, wt, 3, 2) == 0.0
    # negative statistic = fewer contacts stated around the broken site than around the tolerated one
    assert sc.pair_reaction(-0.25, 0.5) == pytest.approx(-0.75)


# ------------------------------------------------------------------------------------------ secondary structure
def test_ss_rule():
    ss = "HHHHCCCCEEEE"  # 12 letters
    assert sc.ss_pair_score(ss, 2, 6, length=12) == (
        1.0,
        True,
    )  # structured vs coil: structured one is broken
    assert sc.ss_pair_score(ss, 6, 2, length=12) == (0.0, True)
    assert sc.ss_pair_score(ss, 1, 2, length=12) == (0.5, True)  # both structured: tie
    assert sc.ss_pair_score(ss, 5, 7, length=12) == (0.5, True)  # both coil: tie
    assert sc.ss_pair_score(ss, 10, 6, length=12) == (1.0, True)  # E counts as structured


def test_ss_rule_invalid_strings_score_half_and_are_flagged():
    for bad in (None, "", "HHHXCCCCEEEE", "HHHHCCCCEEE", "hhhhccccEEEE", float("nan"), 7):
        assert sc.ss_pair_score(bad, 2, 6, length=12) == (0.5, False), bad
    assert sc.ss_pair_score("HHHHCCCCEEEE", 2, 13, length=12) == (0.5, False)  # position past the string
    assert sc.valid_ss("HEC", 3) and not sc.valid_ss("HEC", 4) and not sc.valid_ss("HE-")


def test_ss_reference_with_offset():
    ss = "HHCC"  # structure starts at wild-type position 3 (offset 2)
    assert sc.is_structured(ss, 3, offset=2) is True
    assert sc.is_structured(ss, 5, offset=2) is False
    assert sc.is_structured(ss, 2, offset=2) is None and sc.is_structured(ss, 7, offset=2) is None


# --------------------------------------------------------------------------------------------- Spearman, reading
def test_spearman_and_permutation():
    x = np.arange(20.0)
    assert sc.spearman(x, x) == pytest.approx(1.0)
    assert sc.spearman(x, -x) == pytest.approx(-1.0)
    assert math.isnan(sc.spearman(x, np.ones(20)))
    assert math.isnan(sc.spearman(x[:2], x[:2]))
    assert sc.spearman_permutation_p(x, x, 2000, 0) < 0.01
    lo, hi, bad = sc.spearman_bootstrap(x, x + np.sin(x), 500, 0)
    assert 0.5 < lo <= hi <= 1.0 and bad == 0


def test_reading_rules():
    assert "suffices" in sc.reading_sc1(0.55, 0.70, 0.12, 0.01) and "not suffice" not in sc.reading_sc1(
        0.55, 0.70, 0.12, 0.01
    )
    assert (
        sc.reading_sc1(0.45, 0.60, 0.02, 0.5) == "the stated structure does not suffice"
    )  # interval includes 0.5
    assert sc.reading_sc1(0.55, 0.70, 0.12, 0.2) == "not decided"  # large gap, Holm p too big
    assert sc.reading_sc1(0.55, 0.70, 0.05, 0.001) == "not decided"  # significant but under +0.10
    assert sc.reading_sc1(0.45, 0.70, 0.15, 0.01).startswith(
        "the stated structure suffices"
    )  # suffices comes first


# -------------------------------------------------------------------------------------- the script, end to end
def _load_script():
    path = pathlib.Path(__file__).resolve().parents[1] / "steps" / "analyze_sc.py"
    spec = importlib.util.spec_from_file_location("analyze_sc_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def llm(monkeypatch):
    """foldrecall.llm imports the anthropic SDK at the top; this machine may not have it and the test does not need it."""
    try:
        import anthropic  # noqa: F401
    except ImportError:
        for name in (
            "anthropic",
            "anthropic.types",
            "anthropic.types.message_create_params",
            "anthropic.types.messages",
            "anthropic.types.messages.batch_create_params",
        ):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        sys.modules["anthropic.types.message_create_params"].MessageCreateParamsNonStreaming = dict
        sys.modules["anthropic.types.messages.batch_create_params"].Request = dict
        sys.modules.pop("foldrecall.llm", None)
    return importlib.import_module("foldrecall.llm")


def _answer(n, rng, contacts_ok=True):
    ss = "".join(rng.choice(list("HEC"), size=n))
    contacts = []
    if contacts_ok:
        for _ in range(8):
            i = int(rng.integers(1, n - 12))
            j = int(rng.integers(i + 12, n + 1))
            contacts.append([i, j, round(float(rng.integers(1, 10)) / 10, 1)])
    return json.dumps({"p_fold": round(float(rng.random()), 2), "ss": ss, "contacts": contacts})


def _record(llm, model, arm_kind, replicate, item_id, text, **extra):
    return {
        "custom_id": llm.make_custom_id(item_id, model, replicate, "main"),
        "item_id": item_id,
        "model": model,
        "replicate": replicate,
        "kind": "main",
        "result_type": "succeeded",
        "stop_reason": "end_turn",
        "refused": False,
        "truncated": False,
        "text": text,
        "usage": {},
        "cost_usd": 0.0,
        "thinking_tokens": 0,
        **extra,
    }


@pytest.fixture
def synthetic(tmp_path, llm):
    rng = np.random.default_rng(3)
    n = 40
    runs, data, results = tmp_path / "runs", tmp_path / "data", tmp_path / "runs" / "results"
    for d in (
        runs / "items_v3",
        runs / "api" / "armM_r1",
        runs / "api" / "armL_r1",
        runs / "api" / "armR_r2",
        runs / "open_v1",
        data / "AlphaFold_model_PDBs",
        results,
    ):
        d.mkdir(parents=True)
    letters = list("ACDEFGHIKLMNPQRSTVWY")
    domains = [f"{k}AAA.pdb" for k in range(1, 7)]
    priv, pub, clusters = [], [], []
    for k, dom in enumerate(domains):
        seq = "".join(rng.choice(letters, size=n))
        clusters.append({"name": dom, "WT_cluster": str(100 + k)})
        phi = np.where(rng.random(n) < 0.5, -57.0, -120.0)
        psi = np.where(phi == -57.0, -47.0, 130.0)
        _write_pdb(data / "AlphaFold_model_PDBs" / dom, build_backbone(phi, psi, seq=seq))
        base = {
            "domain": dom,
            "unit": f"c{100 + k}",
            "stratum": "natural",
            "split": "test",
            "dg_wt": 1.0,
            "length": n,
        }

        def add(kind, seq_, pair=np.nan, mutation=np.nan, base=base, dom=dom):
            item_id = f"a{len(priv):05d}f"
            priv.append(
                {
                    **base,
                    "kind": kind,
                    "pair": pair,
                    "seq": seq_,
                    "mutation": mutation,
                    "dg": 0.0,
                    "item_id": item_id,
                }
            )
            pub.append({"item_id": item_id, "length": n, "seq": seq_})

        add("wt", seq)
        add("shuffled", "".join(rng.permutation(list(seq))))
        for pair in (1, 2):
            for kind in ("broken", "tolerated"):
                pos = int(rng.integers(3, n - 2))
                new = "A" if seq[pos - 1] != "A" else "G"
                add(kind, seq[: pos - 1] + new + seq[pos:], pair, f"{seq[pos - 1]}{pos}{new}")
    pd.DataFrame(priv).to_csv(runs / "items_v3" / "items_private.csv", index=False)
    pd.DataFrame(pub).to_csv(runs / "items_v3" / "items_public.csv", index=False)
    pd.DataFrame(clusters).to_csv(data / "Single_DMS_list.csv", index=False)
    models = sorted(llm.MODEL_TAGS)
    wt_ids = [r["item_id"] for r in priv if r["kind"] == "wt"]
    for arm, rep, subset in (("armM_r1", 1, None), ("armL_r1", 1, None), ("armR_r2", 2, set(wt_ids[:3]))):
        with open(runs / "api" / arm / "responses.jsonl", "w") as handle:
            for m_i, m in enumerate(models):
                for r in priv:
                    dom_wt = next(
                        x["item_id"] for x in priv if x["domain"] == r["domain"] and x["kind"] == "wt"
                    )
                    if subset is not None and dom_wt not in subset:
                        continue
                    # the third model leaves every list empty (no valid contact list) on the wild types of the first domain
                    bad = m_i == 2 and r["domain"] == domains[0]
                    handle.write(
                        json.dumps(
                            _record(llm, m, arm, rep, r["item_id"], _answer(n, rng, contacts_ok=not bad))
                        )
                        + "\n"
                    )
    with open(runs / "open_v1" / "q8_V.jsonl", "w") as handle:
        for r in priv:
            handle.write(
                json.dumps(
                    {
                        "item_id": r["item_id"],
                        "tag": "q8",
                        "readout": "V",
                        "result_type": "succeeded",
                        "truncated": False,
                        "text": _answer(n, rng),
                        "custom_id": f"m_q8_r1_{r['item_id']}",
                    }
                )
                + "\n"
            )
    return {"runs": runs, "data": data, "results": results, "models": models, "domains": domains}


def _write_reference_tables(mod, syn, perturb=False):
    runs, data, results = syn["runs"], syn["data"], syn["results"]
    items = pd.read_csv(runs / "items_v3" / "items_private.csv")
    public = pd.read_csv(runs / "items_v3" / "items_public.csv")
    lengths = dict(zip(public["item_id"], public["length"], strict=True))
    clusters = pd.read_csv(data / "Single_DMS_list.csv", dtype=str).set_index("name")["WT_cluster"]
    pairs, wt_item, wt_seq = mod.build_pairs(items, clusters)
    arm_m = mod.load_api_arm(runs / "api" / "armM_r1" / "responses.jsonl", lengths, 1)
    ref = mod.load_reference(sorted(wt_item), wt_seq, data / "AlphaFold_model_PDBs")
    b2 = pd.DataFrame({"pair_id": pairs["pair_id"]})
    rows = []
    for m, ans in arm_m.items():
        scores = analysis.score_pairs(pairs, pd.Series({i: a["p_fold"] for i, a in ans.items()}))
        b2[f"score_{mod.tag(m)}_M"] = scores
        for dom, item in wt_item.items():
            rows.append(
                {
                    "model": m,
                    "domain": dom,
                    "q3": mod.q3_value(ans.get(item), ref[dom]),
                    "p_l5": mod.p_l5(ans.get(item), ref[dom]),
                }
            )
    if perturb:
        b2.loc[0, "score_fable_M"] = 1.0 - b2.loc[0, "score_fable_M"]
    b2["score_burial_rule"] = np.where(np.arange(len(b2)) % 3 == 0, 1.0, 0.5)
    b2["score_esm2_pll"] = np.where(np.arange(len(b2)) % 2 == 0, 1.0, 0.0)
    b2.to_csv(results / "b2_pairs.csv", index=False)
    pairs[["domain"]].drop_duplicates().assign(
        unit_corrected=lambda x: x["domain"].map(
            pairs.drop_duplicates("domain").set_index("domain")["unit_corrected"]
        )
    ).to_csv(results / "strata_provenance.csv", index=False)
    pd.DataFrame(rows).to_csv(results / "armM_high_structure_wt_rows_corrected.csv", index=False)
    return pairs, wt_item


def test_script_runs_end_to_end_on_synthetic_data(synthetic, tmp_path, capsys):
    mod = _load_script()
    pairs, wt_item = _write_reference_tables(mod, synthetic)
    assert len(pairs) == 12 and pairs["unit_corrected"].nunique() == 6
    out = tmp_path / "out"
    code = mod.main(["--out", str(out), "--runs", str(synthetic["runs"]), "--data", str(synthetic["data"])])
    assert code == 0
    for name in (
        "sc_gate.csv",
        "sc_1_contact_rule.csv",
        "sc_1_pair_scores.csv",
        "sc_2_ss_rule.csv",
        "sc_3_link.csv",
        "sc_4_site_reaction.csv",
        "sc_4_variant_structure.csv",
        "sc_5_descriptive.csv",
        "sc_index_check.csv",
    ):
        assert (out / name).exists(), name
    sc1 = pd.read_csv(out / "sc_1_contact_rule.csv")
    prim = sc1[sc1["variant"] == "primary_w2_weighted"].set_index("model")
    assert set(prim.index) == set(synthetic["models"])
    assert prim["n_pairs"].eq(12).all() and prim["accuracy"].between(0, 1).all()
    # the third model has no valid list for the first domain: its 2 pairs are missing and scored 0.5
    assert prim.loc[synthetic["models"][2], "n_domains_no_valid_list"] == 1
    assert prim.loc[synthetic["models"][2], "n_missing_pairs"] == 2
    assert prim.loc[synthetic["models"][0], "n_missing_pairs"] == 0
    assert prim["reading"].str.len().gt(0).all() and prim["diff_p_holm"].notna().all()
    refs = sc1[sc1["model"] == "reference"]
    assert {"alphafold_contact_map", "burial_rule", "esm2_pll"} <= set(refs["rule"])
    sc5 = pd.read_csv(out / "sc_5_descriptive.csv")
    assert set(sc5["source"]) == {"armL_effort_low_r1", "armR_r2", "open_v1"}
    assert sc5[sc5["source"] == "armR_r2"]["n_pairs"].eq(6).all()  # 3 domains x 2 pairs
    assert sc5[sc5["source"] == "open_v1"]["valid_list_rate"].iloc[0] == 1.0
    sc4 = pd.read_csv(out / "sc_4_site_reaction.csv")
    assert sc4["n_pairs_dropped"].tolist()[2] == 2 and sc4["p_holm"].notna().all()
    captured = capsys.readouterr().out
    sys.__stdout__.write(captured)  # visible with pytest -s
    assert "gate passed" in captured
    # the output folder is new: a second run into it is refused
    with pytest.raises(FileExistsError):
        mod.main(["--out", str(out), "--runs", str(synthetic["runs"]), "--data", str(synthetic["data"])])


def test_script_stops_when_the_gate_fails(synthetic, tmp_path):
    mod = _load_script()
    _write_reference_tables(mod, synthetic, perturb=True)
    with pytest.raises(SystemExit, match="SANITY GATE FAILED"):
        mod.main(
            [
                "--out",
                str(tmp_path / "out2"),
                "--runs",
                str(synthetic["runs"]),
                "--data",
                str(synthetic["data"]),
            ]
        )
    assert not (tmp_path / "out2" / "sc_1_contact_rule.csv").exists()
