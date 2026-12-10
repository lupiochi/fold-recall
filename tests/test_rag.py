"""The retrieval arm's prompt, its two controls, the reference rule and the tool: offline, hand-made rows."""

import asyncio
import json
import math
import random

import pytest

from foldrecall import prompts, rag, tools
from foldrecall import retrieval as R

DOMAIN = "MSPEELKKLAEEAGFDVTVHRSNGKWYEVTIKGLSPEDAERLAREIAKKYNAKVEVRWDG"  # 60 residues
QUERY = DOMAIN[:30] + "D" + DOMAIN[31:]  # one residue away from DOMAIN
N_SWISSPROT = 200_000_000  # the size of the real search


def random_sequence(seed: int, length: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(R.AA) for _ in range(length))


OTHER_60, OTHER_61, OTHER_100 = random_sequence(1, 60), random_sequence(2, 61), random_sequence(3, 100)


def hit(accession: str, row: str, query: str, bits: float) -> dict:
    """A reranked hit as run_retrieval.py writes it, with the identity and coverage of its row."""
    return {
        "accession": accession,
        "name": f"Protein {accession}",
        "organism": "Testus toyus",
        "bits": bits,
        "evalue": 2.0**-bits,
        "identity": R.row_identity(query, row),
        "coverage": R.row_coverage(row),
        "row": row,
    }


def query_hits() -> list[dict]:
    """Three hits of QUERY, best first: its parent (59/60 identical), a homolog at 80 %, one at 25 %."""
    hom80 = "".join("W" if i % 5 == 2 and a != "W" else a for i, a in enumerate(DOMAIN))
    # identical at every fifth position only, a gap at every fifth, never identical elsewhere: 11 of 44 pairs
    other = {"G": "A"}
    hom25 = "".join(
        a if i % 5 == 2 else "-" if i % 5 == 0 else other.get(a, "G") for i, a in enumerate(DOMAIN)
    )
    return [
        hit("PAR001", DOMAIN, QUERY, 120.0),
        hit("HOM080", hom80, QUERY, 80.0),
        hit("HOM025", "." * 5 + hom25[5:], QUERY, 40.0),
    ]


def rows_for(sequence: str, prefix: str, n: int) -> list[rag.ContextRow]:
    """n rows that look like hits of `sequence` (itself with a few residues changed)."""
    out = []
    for j in range(n):
        row = "".join("A" if (i + j) % 4 == 0 else a for i, a in enumerate(sequence))
        out.append(
            rag.ContextRow(
                f"{prefix}{j}", f"Protein {prefix}{j}", "Testus toyus", R.row_identity(sequence, row), row
            )
        )
    return out


# ---------------------------------------------------------------------------------------------- prompt


def test_rag_prompt_is_the_registered_prompt_with_one_sentence_replaced_and_one_block():
    rows = rag.context_rows(query_hits(), cap=0.90)
    registered, text = prompts.render(QUERY), rag.render_rag(QUERY, rows)
    block = rag.render_block(QUERY, rows)
    assert registered.count(rag.MAIN_SENTENCE) == 1 and rag.MAIN_SENTENCE not in text
    assert text.count(rag.RAG_SENTENCE) == 1 and text.count(block) == 1
    # taking the block out and putting the sentence back gives the registered prompt, byte for byte
    assert text.replace("\n\n" + block, "").replace(rag.RAG_SENTENCE, rag.MAIN_SENTENCE) == registered
    # the block sits right before the registered answer-format paragraph, which still ends the prompt
    tail = registered[registered.index(rag.BLOCK_ANCHOR) :]
    assert text.endswith(block + tail) and text.index(rag.RAG_SENTENCE) < text.index(block)


def test_block_lists_the_query_and_one_line_per_row():
    rows = rag.context_rows(query_hits(), cap=1.00)
    lines = rag.render_block(QUERY, rows).split("\n")
    assert lines[0] == rag.BLOCK_HEADER and lines[1] == f"{QUERY}  query" and len(lines) == 2 + 3
    assert lines[2] == f"{DOMAIN}  PAR001 | Protein PAR001 | Testus toyus | 98% identity"
    assert all(line.index("  ") == len(QUERY) for line in lines[1:])  # every row is as long as the query


def test_block_refuses_a_row_of_the_wrong_length_and_flattens_names():
    with pytest.raises(ValueError):
        rag.render_block(QUERY, [rag.ContextRow("P1", "n", "o", 0.5, DOMAIN[:-1])])
    with pytest.raises(ValueError):
        rag.render_block(QUERY, [rag.ContextRow("P1", "n", "o", 0.5, DOMAIN[:-1] + "?")])
    block = rag.render_block(QUERY, [rag.ContextRow("P1", "two\nlines  here", "o", 0.5, DOMAIN)])
    assert "two lines here" in block and block.count("\n") == 2


def test_no_row_gives_the_nothing_found_block():
    text = rag.render_rag(QUERY, [])
    assert rag.NO_ROWS_BLOCK in text and "no related sequence was found" in text
    # the changed sentence announces a search and its result: it must not promise rows that are not there
    assert "are shown below" not in rag.RAG_SENTENCE and "the result is shown below" in rag.RAG_SENTENCE
    assert text.replace("\n\n" + rag.NO_ROWS_BLOCK, "").replace(
        rag.RAG_SENTENCE, rag.MAIN_SENTENCE
    ) == prompts.render(QUERY)


def test_the_none_control_is_the_registered_prompt_unchanged():
    rows = rag.context_rows(query_hits(), cap=0.90)
    assert rag.render(QUERY, "none") == prompts.render(QUERY)
    assert rag.render(QUERY, "rag", rows) == rag.render_rag(QUERY, rows)
    assert rag.render(QUERY, "distractor", rows) == rag.render_rag(QUERY, rows)
    with pytest.raises(ValueError):
        rag.render(QUERY, "none", rows)
    with pytest.raises(ValueError):
        rag.render(QUERY, "other")


def test_render_fails_loudly_when_the_registered_wording_changes(monkeypatch):
    real = prompts.render(QUERY)
    monkeypatch.setattr(prompts, "render", lambda seq: real.replace(rag.MAIN_SENTENCE, "Something else."))
    with pytest.raises(ValueError):
        rag.render_rag(QUERY, [])
    monkeypatch.setattr(prompts, "render", lambda seq: real + " " + rag.MAIN_SENTENCE)
    with pytest.raises(ValueError):
        rag.render_rag(QUERY, [])
    monkeypatch.setattr(prompts, "render", lambda seq: real.replace(rag.BLOCK_ANCHOR, "\n\nFinish with"))
    with pytest.raises(ValueError):
        rag.render_rag(QUERY, [])


def test_the_replaced_sentence_is_the_one_the_tool_arm_replaces():
    agent = pytest.importorskip("foldrecall.agent")
    assert rag.MAIN_SENTENCE == agent.MAIN_SENTENCE


def test_template_fingerprints(monkeypatch):
    assert rag.template_sha256("none") == prompts.template_sha256("main")
    shown = rag.template_sha256("rag")
    assert shown == rag.template_sha256("distractor") != rag.template_sha256("none")
    assert len(shown) == 64 and set(shown) <= set("0123456789abcdef")
    template = rag.rag_template()
    assert template.count("{block}") == 1 and template.count(rag.RAG_SENTENCE) == 1
    assert rag.MAIN_SENTENCE not in template
    with pytest.raises(ValueError):
        rag.template_sha256("probe")
    monkeypatch.setattr(rag, "ROW_LINE", rag.ROW_LINE + " ")
    assert rag.template_sha256("rag") != shown  # an edit of the block wording shows


# -------------------------------------------------------------------------------------- cap and rows


def test_context_rows_apply_the_cap_then_keep_the_best():
    hits = query_hits()
    assert [r.accession for r in rag.context_rows(hits, 1.00)] == ["PAR001", "HOM080", "HOM025"]
    assert [r.accession for r in rag.context_rows(hits, 0.90)] == ["HOM080", "HOM025"]
    assert [r.accession for r in rag.context_rows(hits, 0.50)] == ["HOM025"]
    assert [r.accession for r in rag.context_rows(reversed(hits), 1.00, max_rows=2)] == ["PAR001", "HOM080"]
    many = [hit(f"H{i:02d}", DOMAIN, QUERY, 50.0 + i) for i in range(12)]
    assert [r.accession for r in rag.context_rows(many, 1.00)] == [f"H{i:02d}" for i in range(11, 3, -1)]
    with pytest.raises(ValueError):
        rag.context_rows(hits, 0.0)


def test_context_rows_accept_hit_objects():
    entry = R.Entry("PAR001", "PAR001_TEST", "Protein PAR001", "Testus toyus", "GG" + DOMAIN + "GG")
    found = R.align_hit(QUERY, entry, n_residues=10_000)
    assert found is not None and R.is_parent_like(found)
    assert rag.context_rows([found], 0.90) == []
    assert rag.context_rows([found], 1.00) == [
        rag.ContextRow("PAR001", "Protein PAR001", "Testus toyus", pytest.approx(59 / 60), DOMAIN)
    ]


# ------------------------------------------------------------------------------------------ distractor


def test_reanchor_gives_a_row_of_the_recipient_length():
    assert rag.reanchor("ABC-.", 3) == "ABC" and rag.reanchor("AB", 5) == "AB..."


def test_unrelated_means_no_significant_alignment():
    assert not rag.unrelated(QUERY, DOMAIN, N_SWISSPROT)  # one residue apart
    assert not rag.unrelated(QUERY, QUERY, N_SWISSPROT)
    assert not rag.unrelated(QUERY, "GGGG" + DOMAIN[10:50] + "GGGG", N_SWISSPROT)  # shares 40 residues
    assert rag.unrelated(QUERY, OTHER_60, N_SWISSPROT) and rag.unrelated(QUERY, OTHER_100, N_SWISSPROT)
    assert rag.pair_evalue(QUERY, DOMAIN, N_SWISSPROT) < 1e-10
    assert rag.pair_evalue(QUERY, OTHER_60, N_SWISSPROT) > 1.0


def test_the_distractor_never_comes_from_an_alignable_item():
    partial = "GGGG" + DOMAIN[10:50] + "GGGG"
    pool = {
        QUERY: rows_for(QUERY, "Q", 3),
        DOMAIN: rows_for(DOMAIN, "D", 8),
        partial: rows_for(partial, "S", 8),
        OTHER_61: rows_for(OTHER_61, "X", 4),
        OTHER_100: rows_for(OTHER_100, "Y", 8),
    }
    donors = set()
    for seed in range(40):
        got = rag.choose_distractor(QUERY, 3, {"Q0", "Q1", "Q2"}, pool, N_SWISSPROT, seed=seed)
        donors.add(got.donor)
        assert got.donor in (OTHER_61, OTHER_100) and rag.unrelated(QUERY, got.donor, N_SWISSPROT)
        assert len(got.rows) == 3 and not got.short and all(len(r.row) == len(QUERY) for r in got.rows)
    assert donors == {OTHER_61}  # the nearest length wins whatever the seed (61 against 100)


def test_the_distractor_is_deterministic_and_reanchored():
    pool = {
        QUERY: rows_for(QUERY, "Q", 2),
        OTHER_60: rows_for(OTHER_60, "A", 3),
        OTHER_61: rows_for(OTHER_61, "B", 3),
        OTHER_100: rows_for(OTHER_100, "C", 3),
    }
    one = rag.choose_distractor(QUERY, 2, set(), pool, N_SWISSPROT)
    assert one == rag.choose_distractor(QUERY, 2, set(), dict(reversed(pool.items())), N_SWISSPROT)
    assert one.donor == OTHER_60 and [r.accession for r in one.rows] == ["A0", "A1"]
    assert [r.row for r in one.rows] == [r.row for r in pool[OTHER_60][:2]]  # same length: unchanged
    long = rag.choose_distractor(QUERY, 2, set(), {OTHER_100: pool[OTHER_100]}, N_SWISSPROT)
    assert [r.row for r in long.rows] == [r.row[:60] for r in pool[OTHER_100][:2]]
    short_donor = OTHER_60[:40]
    padded = rag.choose_distractor(QUERY, 1, set(), {short_donor: rows_for(short_donor, "E", 1)}, N_SWISSPROT)
    assert padded.rows[0].row == rows_for(short_donor, "E", 1)[0].row + "." * 20


def test_the_distractor_shows_its_true_identity_to_the_recipient():
    """The block says 'percent identity to the query': the number must hold for the query it is shown to."""
    pool = {QUERY: rows_for(QUERY, "Q", 2), OTHER_60: rows_for(OTHER_60, "A", 3)}
    got = rag.choose_distractor(QUERY, 2, set(), pool, N_SWISSPROT)
    for moved, original in zip(got.rows, pool[OTHER_60], strict=False):
        assert moved.identity == R.row_identity(QUERY, moved.row)  # true for the recipient
        assert original.identity == R.row_identity(OTHER_60, original.row)  # the donor's own number
        assert moved.identity < 0.5 < original.identity  # and they are far apart
        assert (moved.accession, moved.name, moved.organism) == (
            original.accession,
            original.name,
            original.organism,
        )
    lines = rag.render(QUERY, "distractor", got.rows).split("\n")
    shown = [line for line in lines if line.endswith("% identity")]
    assert [line.rsplit("| ", 1)[1] for line in shown] == [
        f"{100 * r.identity:.0f}% identity" for r in got.rows
    ]
    # a row with no aligned position left after re-anchoring has identity 0, not an error
    tail_only = rag.ContextRow("T0", "Protein T0", "Testus toyus", 0.8, "." * 60 + OTHER_100[60:])
    empty = rag.choose_distractor(QUERY, 1, set(), {OTHER_100: [tail_only]}, N_SWISSPROT)
    assert empty.rows[0].row == "." * 60 and empty.rows[0].identity == 0.0


def test_the_distractor_leaves_out_the_recipients_own_hits_and_reports_a_shortfall():
    pool = {QUERY: rows_for(QUERY, "Q", 3), OTHER_60: rows_for(OTHER_60, "A", 3)}
    got = rag.choose_distractor(QUERY, 3, {"A1"}, pool, N_SWISSPROT)
    assert [r.accession for r in got.rows] == ["A0", "A2"] and got.short and got.donor == OTHER_60
    assert rag.choose_distractor(QUERY, 0, set(), pool, N_SWISSPROT) == rag.Distractor(None, (), False)
    alone = rag.choose_distractor(
        QUERY, 2, set(), {QUERY: pool[QUERY], DOMAIN: rows_for(DOMAIN, "D", 5)}, N_SWISSPROT
    )
    assert alone == rag.Distractor(None, (), True)  # the only other item is related


def test_contexts_give_each_sequence_its_rows_and_a_distractor_of_the_same_size():
    other_hits = [hit(f"O{i}", r.row, OTHER_61, 90.0 - i) for i, r in enumerate(rows_for(OTHER_61, "O", 4))]
    hits = {QUERY: query_hits(), DOMAIN: [hit("PAR001", DOMAIN, DOMAIN, 125.0)], OTHER_61: other_hits}
    out = rag.contexts([QUERY, DOMAIN, OTHER_61, QUERY], hits, cap=0.90, n_residues=N_SWISSPROT)
    assert set(out) == {QUERY, DOMAIN, OTHER_61}
    assert [r.accession for r in out[QUERY]["rag"]] == ["HOM080", "HOM025"]
    distractor = out[QUERY]["distractor"]
    assert distractor.donor == OTHER_61 and len(distractor.rows) == 2 and not distractor.short
    assert all(len(r.row) == len(QUERY) for r in distractor.rows)
    assert out[DOMAIN]["rag"] == [] and out[DOMAIN]["distractor"] == rag.Distractor(None, (), False)
    # the prompt of the distractor control has exactly as many row lines as the rag prompt
    shown = rag.render(QUERY, "rag", out[QUERY]["rag"])
    control = rag.render(QUERY, "distractor", distractor.rows)
    assert shown.count("% identity") == control.count("% identity") == 2 and shown != control


# -------------------------------------------------------------------------------------- reference rule


def test_profile_loglik_by_hand():
    rows = ["ACDL", "ACDL", "AC-L", "...L"]

    def full(c: int, n: int) -> float:
        return math.log((c + 0.05) / (n + 1))

    assert rag.profile_loglik("ACDL", rows) == pytest.approx(2 * full(3, 3) + full(2, 2) + full(4, 4))
    assert rag.profile_loglik("ACDD", rows) == pytest.approx(2 * full(3, 3) + full(2, 2) + full(0, 4))


def test_profile_loglik_prefers_the_conserved_residue():
    rows = [r["row"] for r in query_hits()[1:]]  # the homologs keep I at the site
    assert rows[0][30] == "I"
    assert rag.profile_loglik(DOMAIN, rows) > rag.profile_loglik(QUERY, rows)


def test_profile_loglik_edges():
    assert math.isnan(rag.profile_loglik("ACDL", []))
    assert math.isnan(rag.profile_loglik("ACDL", ["....", "----"]))
    with pytest.raises(ValueError):
        rag.profile_loglik("ACDL", ["ACD"])
    background = dict.fromkeys(R.AA, 0.01) | {"L": 0.5}
    assert rag.profile_loglik("L", ["A"], background=background) == pytest.approx(math.log(0.5 / 2))


# ----------------------------------------------------------------------------------------------- tool


@pytest.fixture()
def cache_path(tmp_path, monkeypatch):
    monkeypatch.delenv(rag.CACHE_ENV, raising=False)
    monkeypatch.delenv("FOLDRECALL_RUNS", raising=False)
    path = tmp_path / rag.CACHE_FILE
    document = rag.make_cache_document({QUERY: query_hits(), OTHER_60: []}, {"corpus": "toy"})
    path.write_text(json.dumps(document))
    rag.configure(path)
    yield path
    rag.configure(None)


def test_tool_applies_the_cap_and_k(cache_path):
    out = rag.retrieve_homologs(QUERY)
    assert out["length"] == 60 and out["max_identity"] == 0.9 and out["n_rows"] == 2
    assert [r["accession"] for r in out["rows"]] == ["HOM080", "HOM025"]  # the parent is capped out
    assert all(len(r["row"]) == 60 and set(r) == set(rag.HomologRow.model_fields) for r in out["rows"])
    assert out["rows"][0]["identity_pct"] == pytest.approx(
        100 * R.row_identity(QUERY, out["rows"][0]["row"]), abs=0.05
    )
    rag.Homologs.model_validate(out)
    full = rag.retrieve_homologs(QUERY, k=1, max_identity=1.0)
    assert [r["accession"] for r in full["rows"]] == ["PAR001"] and full["n_rows"] == 1
    assert rag.retrieve_homologs(QUERY, max_identity=0.5)["rows"][0]["accession"] == "HOM025"
    assert rag.retrieve_homologs(OTHER_60) == {"length": 60, "max_identity": 0.9, "n_rows": 0, "rows": []}
    assert rag.retrieve_homologs(QUERY) == out  # same call, same result


def test_tool_refuses_a_sequence_that_is_not_in_the_cache(cache_path):
    with pytest.raises(tools.ToolError) as caught:
        rag.retrieve_homologs(OTHER_61)
    assert caught.value.code == "not_cached" and "no precomputed result" in str(caught.value)
    assert str(cache_path) not in str(caught.value)
    for bad in ("acdefghiklmnpqrstvwyacdef", "ACDEFG", QUERY + "X", 12):
        with pytest.raises(tools.ToolError):
            rag.retrieve_homologs(bad)


@pytest.mark.parametrize(
    "k, max_identity",
    [(0, 0.9), (rag.MAX_K + 1, 0.9), (True, 0.9), (2.5, 0.9), (8, 0.0), (8, 1.5), (8, "0.9"), (8, math.nan)],
)
def test_tool_refuses_bad_arguments(cache_path, k, max_identity):
    with pytest.raises(tools.ToolError) as caught:
        rag.retrieve_homologs(QUERY, k, max_identity)
    assert caught.value.code == "invalid_argument"


def test_tool_without_a_cache_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv(rag.CACHE_ENV, raising=False)
    monkeypatch.delenv("FOLDRECALL_RUNS", raising=False)
    for path in (None, tmp_path / "missing.json"):
        rag.configure(path)
        with pytest.raises(tools.ToolError) as caught:
            rag.retrieve_homologs(QUERY)
        assert caught.value.code == "cache_unavailable" and "missing.json" not in str(caught.value)
    rag.configure(None)


def test_cache_document_refuses_stray_fields_and_malformed_hits():
    good = rag.make_cache_document({QUERY: query_hits()}, {})
    key = tools.cache_key(QUERY)
    assert set(good) == {"format", "info", "entries"} and set(good["entries"]) == {key}
    assert set(good["entries"][key]) == {"sequence", "hits"}

    def broken(change) -> dict:
        doc = json.loads(json.dumps(good))
        change(doc["entries"][key])
        return doc

    cases = [
        lambda e: e.update(label=1),
        lambda e: e.update(item_id="it0001"),
        lambda e: e["hits"][0].update(mutation="I31D"),
        lambda e: e["hits"][0].update(row=DOMAIN[:-1]),
        lambda e: e["hits"][0].pop("organism"),
        lambda e: e["hits"][0].update(identity=1.2),
        lambda e: e["hits"].reverse(),
        lambda e: e.update(sequence=DOMAIN),
    ]
    for change in cases:
        with pytest.raises(ValueError):
            rag.RetrievalCache.from_document(broken(change))
    with pytest.raises(ValueError):
        rag.RetrievalCache.from_document({**good, "format": "other"})
    with pytest.raises(ValueError):
        rag.make_cache_document({"ACDEFG": []}, {})  # outside the tool's sequence range


def test_tool_spec_has_the_three_keys_and_a_closed_schema():
    spec = rag.tool_spec()
    assert set(spec) == {"name", "description", "input_schema"} and spec["name"] == "retrieve_homologs"
    assert spec["description"] == rag.HOMOLOGS_DESCRIPTION
    schema = spec["input_schema"]
    assert schema["required"] == ["sequence"] and schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"sequence", "k", "max_identity"}
    assert schema["properties"]["sequence"]["pattern"] == tools.SEQUENCE_PATTERN
    assert schema["properties"]["k"]["default"] == 8
    assert schema["properties"]["max_identity"]["default"] == 0.9
    json.dumps(spec)


# ----------------------------------------------------------------------------------------- MCP server


def mcp_call(server, args, mode="auto"):
    from mcp import Client

    async def go():
        async with Client(server, mode=mode) as client:
            listed = (await client.list_tools()).tools
            return listed, await client.call_tool(rag.TOOL_NAME, args)

    return asyncio.run(go())


def text_of(result) -> str:
    return "\n".join(getattr(block, "text", "") for block in result.content)


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_mcp_server_serves_the_one_tool(cache_path, mode):
    pytest.importorskip("mcp")
    listed, result = mcp_call(rag.build_rag_server(), {"sequence": QUERY}, mode)
    assert [t.name for t in listed] == ["retrieve_homologs"]
    tool = listed[0]
    assert tool.description == rag.HOMOLOGS_DESCRIPTION and tool.annotations.read_only_hint
    assert tool.input_schema["required"] == ["sequence"]
    assert set(tool.input_schema["properties"]) == {"sequence", "k", "max_identity"}
    assert tool.input_schema["properties"]["sequence"]["pattern"] == tools.SEQUENCE_PATTERN
    assert {"length", "max_identity", "n_rows", "rows"} <= set(tool.output_schema["properties"])
    assert not result.is_error and result.structured_content == rag.retrieve_homologs(QUERY)


def test_mcp_server_refuses_unknown_sequences_readably(cache_path):
    pytest.importorskip("mcp")
    _, missing = mcp_call(rag.build_rag_server(), {"sequence": OTHER_61})
    assert missing.is_error and "no precomputed result" in text_of(missing)
    assert "Traceback" not in text_of(missing) and str(cache_path) not in text_of(missing)
    _, bad = mcp_call(rag.build_rag_server(), {"sequence": QUERY, "k": 0})
    assert bad.is_error and "invalid k" in text_of(bad)
    _, outside = mcp_call(rag.build_rag_server(allowed_sequences=[OTHER_60]), {"sequence": QUERY})
    _, unknown = mcp_call(rag.build_rag_server(allowed_sequences=[OTHER_60]), {"sequence": OTHER_61})
    assert outside.is_error and unknown.is_error and rag.NOT_ALLOWED in text_of(outside)
    assert text_of(outside) == text_of(unknown)  # the refusal does not say what is in the cache


def test_mcp_server_identity_cap_cannot_be_raised_by_the_caller(cache_path):
    pytest.importorskip("mcp")
    server = rag.build_rag_server(identity_cap=0.9)
    listed, result = mcp_call(server, {"sequence": QUERY, "max_identity": 1.0})
    assert "cannot exceed 0.9" in listed[0].description
    assert result.structured_content["max_identity"] == 0.9
    assert "PAR001" not in [r["accession"] for r in result.structured_content["rows"]]
    _, lower = mcp_call(server, {"sequence": QUERY, "max_identity": 0.5})
    assert [r["accession"] for r in lower.structured_content["rows"]] == ["HOM025"]
    _, open_server = mcp_call(rag.build_rag_server(), {"sequence": QUERY, "max_identity": 1.0})
    assert open_server.structured_content["rows"][0]["accession"] == "PAR001"
    with pytest.raises(ValueError):
        rag.build_rag_server(identity_cap=0.0)
