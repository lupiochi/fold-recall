"""Part 3: the fold_sequence tool with a fake engine, a table of templates and artefacts (no GPU, no mmseqs)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from foldrecall import fold3_templates as ft
from foldrecall import foldtool as T
from foldrecall.tools import ToolError

SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def router(intercept: float = 0.0, identity: float = 0.0) -> ft.Router:
    coef = np.zeros(len(ft.FEATURES))
    coef[ft.FEATURES.index("identity")] = identity
    return ft.Router(coef=coef, intercept=intercept, kept=(1,), dropped=())


CAL = (np.array([0.0, 100.0]), np.array([0.2, 0.9]), "cal0")


def candidate(seq: str, identity: float = 0.6) -> T.TemplateCandidate:
    rng = np.random.default_rng(1)
    coords = np.cumsum(rng.normal(0, 2.0, (len(seq), 3)), axis=0)
    return T.TemplateCandidate("train00007", identity, 0.95, 1e-20, 1, 1, seq, seq, coords)


def tool(templates=None, **kw) -> T.FoldTool:
    return T.FoldTool(T.FakeEngine(), templates, kw.get("router", router()), CAL, pool_hash="pool0")


def test_result_schema_and_determinism():
    a, b = tool().fold_sequence(SEQ), tool().fold_sequence(SEQ)
    assert a == b and a.cache_key == b.cache_key
    assert a.length == len(SEQ) == len(a.ca) == len(a.plddt)
    assert a.source == "engine" and a.template is None and a.router.template_used is False
    assert a.predicted_tm is not None and 0.2 <= a.predicted_tm <= 0.9
    assert a.format == T.TOOL_FORMAT


def test_cache_hit_and_key_depends_on_everything_that_matters():
    t = tool()
    first = t.fold_sequence(SEQ)
    assert t.fold_sequence(SEQ) is first and t.cache_hits == 1
    assert t.key(SEQ, True) != t.key(SEQ, False)
    assert t.key(SEQ, True) != t.key(SEQ[:-1] + "A", True)
    other = T.FoldTool(T.FakeEngine(), None, router(), CAL, pool_hash="pool1")
    assert other.key(SEQ, True) != t.key(SEQ, True)


def test_validation_errors():
    t = tool()
    for bad in ("", "ACD", "A" * 500, SEQ[:-1] + "B", SEQ[:-1] + "1"):
        with pytest.raises(ToolError) as info:
            t.fold_sequence(bad)
        assert info.value.code == "invalid_sequence"
    assert t.fold_sequence(SEQ.lower()).length == len(SEQ)  # case and spaces are normalised
    assert t.fold_sequence(f" {SEQ} \n").length == len(SEQ)


def test_router_never_returns_template_model_without_a_template():
    for intercept in (-5.0, 0.0, 5.0):
        res = tool(None, router=router(intercept=intercept)).fold_sequence(SEQ)
        assert res.source == "engine" and res.template is None
        res = tool(T.TableTemplates({}), router=router(intercept=intercept)).fold_sequence(SEQ)
        assert res.source == "engine" and "no relative" in " ".join(res.warnings)


def test_router_decision_follows_the_sign_and_ties_go_to_the_engine():
    table = T.TableTemplates({SEQ: candidate(SEQ)})
    up = tool(table, router=router(intercept=0.2)).fold_sequence(SEQ)
    down = tool(table, router=router(intercept=-0.2)).fold_sequence(SEQ)
    tie = tool(table, router=router(intercept=0.0)).fold_sequence(SEQ)
    assert (
        up.source == "template_completed"
        and up.router.template_used
        and up.router.d_hat == pytest.approx(0.2)
    )
    assert down.source == "engine" and tie.source == "engine"  # d_hat = 0 is a tie: the engine
    assert up.template.target_id == "train00007" and up.template.identity == 0.6
    assert up.ca != down.ca  # the completed model differs from the engine's


def test_templates_switched_off_gives_the_engine_whatever_the_router_says():
    table = T.TableTemplates({SEQ: candidate(SEQ)})
    res = tool(table, router=router(intercept=9.0)).fold_sequence(SEQ, templates=False)
    assert res.source == "engine" and res.template is None and res.router.reason == "templates switched off"


def test_exact_pool_match_is_flagged_as_recall():
    table = T.TableTemplates({SEQ: candidate(SEQ, identity=1.0)})
    res = tool(table).fold_sequence(SEQ)
    assert res.template.exact_pool_match and any("exact_pool_match" in w for w in res.warnings)


def test_length_outside_calibration_reports_no_predicted_tm():
    long_seq = (SEQ * 4)[:300]
    res = tool().fold_sequence(long_seq)
    assert res.predicted_tm is None and any("calibrated range" in w for w in res.warnings)


def test_result_is_frozen_and_forbids_extra_fields():
    res = tool().fold_sequence(SEQ)
    with pytest.raises(ValidationError):
        res.length = 3
    with pytest.raises(ValidationError):
        T.EngineInfo(id="x", version="1", extra="no")
    assert json.dumps(tool().as_json(res))  # plain JSON, no numpy types


def test_bad_engine_output_is_refused():
    class Broken:
        id, version = "broken", "0"

        def predict(self, sequence):
            return T.EngineOutput(ca=np.full((len(sequence), 3), np.nan), plddt=np.full(len(sequence), 50.0))

    with pytest.raises(ToolError) as info:
        T.FoldTool(Broken(), None, router(), CAL).fold_sequence(SEQ)
    assert info.value.code == "engine_unavailable"


def test_artefacts_load_and_refuse_a_different_validation_list(tmp_path):
    ids = [f"val{i:05d}" for i in range(5)]
    spec = {
        "features": list(ft.FEATURES),
        "coef": [0, 0.5, 0, 0, 0, 0],
        "intercept": -0.1,
        "dropped": ["plddt"],
        "validation_list_sha256_16": T.list_hash(ids),
    }
    (tmp_path / "router.json").write_text(json.dumps(spec))
    (tmp_path / "calibration.json").write_text(json.dumps({"knots": [0, 100], "values": [0.3, 0.8]}))
    r, _ = T.load_router(tmp_path / "router.json", ids)
    assert r.intercept == -0.1 and r.coef[1] == 0.5 and r.dropped == ("plddt",)
    with pytest.raises(ToolError) as info:
        T.load_router(tmp_path / "router.json", ids[:-1])
    assert info.value.code == "artefact_mismatch"
    knots, values, ver = T.load_calibrator(tmp_path / "calibration.json")
    assert list(knots) == [0, 100] and len(ver) == 12


def test_mmseqs_command_is_the_registered_one(tmp_path):
    np.savez(tmp_path / "pool.npz", a=np.zeros((3, 3)))
    m = T.MmseqsTemplates("mmseqs", tmp_path / "pool.fasta", tmp_path / "pool.npz")
    cmd = m.command(tmp_path / "q.fasta", tmp_path / "o.tsv", tmp_path / "t")
    for flag, value in (("-s", "7.5"), ("-e", "10"), ("-c", "0.5"), ("--cov-mode", "2")):
        assert cmd[cmd.index(flag) + 1] == value
    with pytest.raises(ToolError) as info:
        T.MmseqsTemplates("/nonexistent/mmseqs", tmp_path / "pool.fasta", tmp_path / "pool.npz").lookup(SEQ)
    assert info.value.code == "template_search_unavailable"
