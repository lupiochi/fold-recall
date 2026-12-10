"""Part 3, D_agent: precomputed tool adapters, the LLM agent graph and the evaluation script, with no GPU and no model.

The data folder is the synthetic one of tests/test_fold3_score.py, with unique random sequences on the validation and test
chains (the tool looks chains up by sequence, and the synthetic folder reuses three sequences).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import threading
from pathlib import Path

import numpy as np
import pytest

from foldrecall import foldagent as fa
from foldrecall import foldtool as ftool
from foldrecall.foldcached import PrecomputedEngine, PrecomputedTemplates, read_chains
from foldrecall.tools import ToolError

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FIXTURE = _load("tfs_fixture", Path(__file__).parent / "test_fold3_score.py")
SCORE = _load("p3_score_for_agent", ROOT / "steps" / "p3_score.py")
EVAL = _load("p3_agent_eval", ROOT / "steps" / "p3_agent_eval.py")


def make_folder(tmp: Path) -> tuple[Path, Path]:
    """Synthetic data folder with unique sequences for val and test chains, and the p3_score tables of it."""
    data, tables = tmp / "p3", tmp / "tables"
    data.mkdir()
    FIXTURE.build_folder(data)
    rng = random.Random(7)
    for split in ("val", "test"):
        rows = read_chains(data / f"chains_{split}.csv")
        for row in rows:
            row["seq"] = "".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(int(row["length"])))
        with open(data / f"chains_{split}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    assert SCORE.main(["--data", str(data), "--out", str(tables)]) == 0
    return data, tables


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return make_folder(tmp_path_factory.mktemp("foldagent"))


def make_tool(data: Path, tables: Path, split: str = "test") -> ftool.FoldTool:
    val_ids = [r["chain_id"] for r in read_chains(data / "chains_val.csv")]
    router, _ = ftool.load_router(tables / "router.json", val_ids)
    calibrator = ftool.load_calibrator(tables / "calibration.json")
    engine = PrecomputedEngine(data / f"chains_{split}.csv", data / f"esmfold_{split}.npz")
    templates = PrecomputedTemplates(
        data / f"chains_{split}.csv", data / f"hits_{split}.csv", data / "coords_train.npz"
    )
    return ftool.FoldTool(engine, templates, router, calibrator, pool_hash="test")


def hit_chains(data: Path, split: str = "test") -> list[dict]:
    hits = {r["chain_id"]: r for r in read_chains(data / f"hits_{split}.csv") if r["target"]}
    return [r for r in read_chains(data / f"chains_{split}.csv") if r["chain_id"] in hits]


def no_hit_chain(data: Path, split: str = "test") -> dict:
    hits = {r["chain_id"] for r in read_chains(data / f"hits_{split}.csv") if r["target"]}
    return next(r for r in read_chains(data / f"chains_{split}.csv") if r["chain_id"] not in hits)


class Scripted(fa.TextModel):
    """Replies by a rule and counts the calls, so a test can see exactly which prompts reached the model."""

    name = "scripted"

    def __init__(self, decide, explain):
        self.decide, self.explain = decide, explain
        self.prompts: list[str] = []

    def generate(self, prompts, max_new_tokens, stop_at_newline):
        out = []
        for p in prompts:
            self.prompts.append(p)
            text = self.decide(p, max_new_tokens) if "ENGINE: the structure" in p else self.explain(p)
            out.append(fa.Reply(text, 5))
        return out


GOOD_PROSE = "The chosen structure is confident and the template covers the chain."


# ----------------------------------------------------------------------------------------------- adapters
def test_precomputed_engine_and_templates_serve_the_table_values(folder):
    data, _ = folder
    chain = hit_chains(data)[0]
    engine = PrecomputedEngine(data / "chains_test.csv", data / "esmfold_test.npz")
    out = engine.predict(chain["seq"])
    npz = np.load(data / "esmfold_test.npz")
    assert np.array_equal(out.ca, npz[f"ca_{chain['chain_id']}"].astype(float))
    assert np.array_equal(out.plddt, npz[f"plddt_{chain['chain_id']}"].astype(float))
    with pytest.raises(ToolError) as refused:
        engine.predict("A" * 30)
    assert refused.value.code == "engine_unavailable"

    templates = PrecomputedTemplates(
        data / "chains_test.csv", data / "hits_test.csv", data / "coords_train.npz"
    )
    cand = templates.lookup(chain["seq"])
    hit = next(r for r in read_chains(data / "hits_test.csv") if r["chain_id"] == chain["chain_id"])
    assert (
        cand.target_id == hit["target"] and cand.evalue == float(hit["evalue"]) and cand.qaln == hit["qaln"]
    )
    assert np.array_equal(cand.coords, np.load(data / "coords_train.npz")[hit["target"]].astype(float))
    assert templates.lookup(no_hit_chain(data)["seq"]) is None
    assert templates.lookup("A" * 30) is None


def test_tool_routing_agrees_with_the_p3_score_table(folder):
    data, tables = folder
    tool = make_tool(data, tables)
    per = {r["chain_id"]: r for r in read_chains(tables / "per_chain_test.csv")}
    for row in read_chains(data / "chains_test.csv"):
        result = tool.fold_sequence(row["seq"])
        table = per[row["chain_id"]]
        assert (result.source == "template_completed") == (table["routed"] == "1")
        assert result.template is None or result.template.target_id == next(
            r["target"] for r in read_chains(data / "hits_test.csv") if r["chain_id"] == row["chain_id"]
        )
        assert result.mean_plddt == pytest.approx(float(table["mean_plddt"]), abs=0.01)


# ----------------------------------------------------------------------------------------------- prompts and parsing
def test_parse_decision_direct_and_reason():
    assert fa.parse_decision("ENGINE", "DIRECT") == fa.ENGINE
    assert (
        fa.parse_decision("  **TEMPLATE_COMPLETED**\nbecause", "DIRECT") == fa.TEMPLATE
    )  # emphasis marks are ignored
    assert (
        fa.parse_decision("Because of the template.\nTEMPLATE_COMPLETED", "DIRECT") is None
    )  # only the first line counts
    assert fa.parse_decision("TEMPLATE_COMPLETED.\n", "DIRECT") == fa.TEMPLATE
    assert fa.parse_decision("", "DIRECT") is None
    assert fa.parse_decision("Reasoning here.\nTEMPLATE_COMPLETED", "REASON") == fa.TEMPLATE
    assert fa.parse_decision("TEMPLATE_COMPLETED\nReasoning after.", "REASON") is None
    assert fa.parse_decision("<think>x</think>\nENGINE", "DIRECT") == fa.ENGINE
    assert fa.parse_decision("engine", "DIRECT") is None  # case is part of the format


def test_prompts_hold_only_the_tool_numbers_and_no_forbidden_quantity(folder):
    chain = hit_chains(folder[0])[0]
    shown = {
        "length": 76,
        "mean_plddt": 81.2,
        "identity": 0.6135,
        "query_coverage": 0.95,
        "evalue": "3.20e-20",
        "evalue_value": 3.2e-20,
        "share": 0.9231,
    }
    decide = fa.decide_prompt("REASON", shown)
    for needle in (
        "mean pLDDT of the ESMFold model (0 to 100): 81.20",
        "chain length (residues): 76",
        "identity of the best template (a fraction): 0.614",
        "E-value of the template hit: 3.20e-20",
        "share of the chain aligned to the template (a fraction): 0.923",
    ):
        assert needle in decide
    for banned in ("TM", "tm_", "d_hat", "d-hat", "predicted_tm", "router", "label", "oracle"):
        assert banned not in decide, banned
    explain = fa.explain_prompt(fa.ENGINE, shown, ["exact_pool_match"])
    assert "d_hat" not in explain and "predicted_tm" not in explain and "router" not in explain
    assert len(fa.PROMPTS_SHA256) == 64 and fa.PROMPTS_SHA256_16 == fa.PROMPTS_SHA256[:16]
    assert len(chain["seq"]) >= ftool.CALIBRATED_MIN


def test_number_check_accepts_the_tool_numbers_and_rejects_others():
    shown = {
        "length": 76,
        "mean_plddt": 81.2,
        "identity": 0.6135,
        "query_coverage": 0.95,
        "evalue": "3.20e-20",
        "evalue_value": 3.2e-20,
        "share": 0.9231,
    }
    allowed = fa.allowed_numbers(shown)
    assert fa.bad_numbers(
        "Mean pLDDT 81.2 over 76 residues, identity 0.614, E-value 3.2e-20, 92% no", allowed
    ) == ["92"]
    assert fa.bad_numbers("Identity 0.614, coverage 0.95, share 0.923, pLDDT 81", allowed) == []
    assert fa.bad_numbers("Identity 0.61 and coverage 0.9", allowed) == [
        "0.61",
        "0.9",
    ]  # display precision, not coarser
    assert fa.bad_numbers("The TM-score is 0.9", allowed) == ["0.9"]
    assert fa.bad_numbers("Two templates were used", allowed) == []


# ----------------------------------------------------------------------------------------------- the graph
def test_agent_on_a_hit_chain_and_on_a_chain_without_one(folder):
    data, tables = folder
    tool = make_tool(data, tables)
    llm = Scripted(lambda p, n: fa.TEMPLATE, lambda p: GOOD_PROSE)
    agent = fa.FoldAgent(tool, llm, "DIRECT")
    res = agent.run(hit_chains(data)[0]["seq"])
    assert res["decision"] == fa.TEMPLATE and res["parse_ok"] and res["decide_called"]
    assert (
        res["explain_status"] == "ok" and res["explain_failures"] == 0 and res["explain_text"] == GOOD_PROSE
    )
    assert len(llm.prompts) == 2  # one decision, one explanation
    assert res["shown"]["length"] == len(hit_chains(data)[0]["seq"])
    assert "evalue_value" not in res["shown"]

    llm2 = Scripted(lambda p, n: fa.TEMPLATE, lambda p: GOOD_PROSE)
    res2 = fa.FoldAgent(tool, llm2, "DIRECT").run(no_hit_chain(data)["seq"])
    assert res2["has_template"] is False and res2["decision"] == fa.ENGINE and res2["decide_called"] is False
    assert all(
        "ENGINE: the structure" not in p for p in llm2.prompts
    )  # no decision prompt without a template


def test_unparsed_decision_is_engine_and_counted(folder):
    data, tables = folder
    res = fa.FoldAgent(
        make_tool(data, tables), Scripted(lambda p, n: "I think maybe", lambda p: GOOD_PROSE), "DIRECT"
    ).run(hit_chains(data)[0]["seq"])
    assert res["parse_ok"] is False and res["decision"] == fa.ENGINE and res["decide_called"]


def test_refused_sequence_never_reaches_a_model(folder):
    data, tables = folder
    llm = Scripted(lambda p, n: fa.TEMPLATE, lambda p: GOOD_PROSE)
    res = fa.FoldAgent(make_tool(data, tables), llm, "REASON").run("ACDEFGHIKLMNPQRSTVWXYZ" * 2)
    assert res["refused"] == "invalid_sequence" and res["decision"] is None and llm.prompts == []


def test_explain_retries_once_then_uses_the_fixed_sentence(folder):
    data, tables = folder
    tool = make_tool(data, tables)
    seq = hit_chains(data)[0]["seq"]
    bad = Scripted(lambda p, n: fa.TEMPLATE, lambda p: "It scores 0.97 out of one.")
    res = fa.FoldAgent(tool, bad, "DIRECT").run(seq)
    assert res["explain_status"] == "fallback" and res["explain_failures"] == 2
    assert len([p for p in bad.prompts if "Explain" in p]) == 2
    assert "Your previous answer was not accepted" in [p for p in bad.prompts if "Explain" in p][1]
    assert res["explain_text"].startswith("The template-completed structure has mean pLDDT")
    assert fa.bad_numbers(res["explain_text"], res["allowed_numbers"]) == []


def test_explain_retry_can_recover(folder):
    data, tables = folder
    seq = hit_chains(data)[0]["seq"]
    answers = iter(["It scores 0.97 out of one.", GOOD_PROSE])
    res = fa.FoldAgent(
        make_tool(data, tables), Scripted(lambda p, n: fa.ENGINE, lambda p: next(answers)), "DIRECT"
    ).run(seq)
    assert (
        res["explain_status"] == "retried_ok"
        and res["explain_failures"] == 1
        and res["explain_text"] == GOOD_PROSE
    )


def test_batcher_sends_concurrent_calls_as_batches():
    seen: list[int] = []

    class Counting(fa.TextModel):
        name = "counting"

        def generate(self, prompts, max_new_tokens, stop_at_newline):
            seen.append(len(prompts))
            return [fa.Reply(f"echo {p}", 1) for p in prompts]

    batcher = fa.Batcher(Counting(), batch_size=4, wait_s=0.5)
    out: dict[int, str] = {}
    threads = [
        threading.Thread(target=lambda i=i: out.__setitem__(i, batcher.generate_one(str(i), 8, True).text))
        for i in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    batcher.close()
    assert sorted(out) == list(range(8)) and sum(seen) == 8 and max(seen) >= 2 and max(seen) <= 4


# ----------------------------------------------------------------------------------------------- the evaluation script
def test_eval_end_to_end_with_the_rule_backend(folder, tmp_path):
    data, tables = folder
    out = tmp_path / "agent"
    base = ["--data", str(data), "--tables", str(tables), "--split", "test", "--out", str(out)]
    assert (
        EVAL.main(
            ["run", *base, "--backend", "fake", "--variant", "DIRECT", "--threads", "8", "--batch", "8"]
        )
        == 0
    )
    with open(out / "decisions.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(hit_chains(data)) == 45
    assert all(r["parse_ok"] == "1" and r["explain_status"] in ("ok", "retried_ok") for r in rows)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["n_decided_by_llm"] == 45 and manifest["prompts_sha256"] == fa.PROMPTS_SHA256
    assert EVAL.main(["score", *base]) == 0
    summary = json.loads((out / "agent_summary_test.json").read_text())
    assert summary["n_hit_chains"] == 45 and summary["router_tool_table_mismatches"] == 0
    assert summary["parse_failure_rate"] == 0.0 and summary["explain_faithful_rate"] == 1.0
    names = {t["test"] for t in summary["tests"]}
    assert names == {"agent - router", "agent - engine"}
    assert all(0.0 <= t["p_holm"] <= 1.0 for t in summary["tests"])
    assert (out / "agent_by_stratum_test.csv").exists() and (out / "agent_chains_test.csv").exists()
    with open(tables / "per_chain_test.csv", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 60
    # a chain with no hit has the agent equal to the engine by construction
    with open(out / "agent_chains_test.csv", newline="") as handle:
        chains = list(csv.DictReader(handle))
    for row in chains:
        if row["has_hit"] == "0":
            assert float(row["tm_agent"]) == float(row["tm_engine"]) and row["agent_tpl"] == "0"


def test_eval_refuses_an_incomplete_run(folder, tmp_path):
    data, tables = folder
    out = tmp_path / "partial"
    base = ["--data", str(data), "--tables", str(tables), "--split", "test", "--out", str(out)]
    assert EVAL.main(["run", *base, "--backend", "fake", "--variant", "REASON", "--limit", "5"]) == 0
    with pytest.raises(SystemExit):
        EVAL.score(
            argparse.Namespace(data=str(data), tables=str(tables), split="test", out=str(out), decisions="")
        )


def test_fit_validation_matches_p3_score_router(folder, tmp_path):
    data, tables = folder
    smoke = tmp_path / "smoke"
    EVAL.fit_validation(data, smoke)
    ours = json.loads((smoke / "router.json").read_text())
    theirs = json.loads((tables / "router.json").read_text())
    assert ours["coef"] == pytest.approx(theirs["coef"]) and ours["intercept"] == pytest.approx(
        theirs["intercept"]
    )
    assert ours["validation_list_sha256_16"] == theirs["validation_list_sha256_16"]
