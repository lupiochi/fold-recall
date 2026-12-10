"""Arm G, the retrieval ladder: wording, inputs and the resumable scoring loop.

ladder.py carries copies of fixed texts and helpers of rag.py and wildtype.py (the open-model environment
cannot import those two). The first tests check every copy against its original and are skipped where the
originals cannot be imported; the scoring tests use the tiny CPU models of test_openmodels.py.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random

import pytest

from foldrecall import ladder, prompts
from foldrecall import openmodels as om

AA = "ACDEFGHIKLMNPQRSTVWY"
SEQ = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQ"


def originals():
    rag = pytest.importorskip("foldrecall.rag")
    wildtype = pytest.importorskip("foldrecall.wildtype")
    retrieval = pytest.importorskip("foldrecall.retrieval")
    return rag, wildtype, retrieval


def variant(seq: str, pos: int, aa: str) -> str:
    return seq[:pos] + aa + seq[pos + 1 :]


def rows(seq: str, n: int, seed: int = 0) -> list[ladder.Row]:
    rng = random.Random(seed)
    out = []
    for k in range(n):
        row = "".join(rng.choice(AA + "-.") for _ in seq)
        out.append(ladder.Row(f"P{k:05d}", f"Protein {k}", "Homo sapiens", rng.random(), row))
    return out


# ---- copies --------------------------------------------------------------------------------------------------
def test_fixed_texts_equal_their_originals():
    rag, wildtype, retrieval = originals()
    assert ladder.NO_TOOLS == rag.MAIN_SENTENCE == wildtype.MAIN_SENTENCE == om._NO_TOOLS
    for name in ("RAG_SENTENCE", "BLOCK_HEADER", "QUERY_LINE", "ROW_LINE", "NO_ROWS_BLOCK", "ROW_ALPHABET"):
        assert getattr(ladder, name) == getattr(rag, name), name
    assert wildtype._BLOCK.count(ladder.ARM_W_LAST_SENTENCE) == 1
    assert ladder.W_BLOCK == wildtype._BLOCK.replace(ladder.ARM_W_LAST_SENTENCE, ladder.W_LAST_SENTENCE)
    assert ladder.WILD_COLUMNS == wildtype.ARM_COLUMNS
    assert ladder.MAX_ROWS == retrieval.MAX_ROWS
    assert sorted(ladder.CAPS) == sorted(retrieval.IDENTITY_CAPS)


def test_render_block_equals_rag():
    rag, _, _ = originals()
    for n in (0, 1, 8):
        mine = rows(SEQ, n, seed=n)
        theirs = [rag.ContextRow(*r) for r in mine]
        assert ladder.render_block(SEQ, mine) == rag.render_block(SEQ, theirs)
    odd = [ladder.Row("Q1", "  a\nname \t with  breaks ", "Mus\nmusculus", 0.456, "A" * len(SEQ))]
    assert ladder.render_block(SEQ, odd) == rag.render_block(SEQ, [rag.ContextRow(*odd[0])])
    with pytest.raises(ValueError):
        ladder.render_block(SEQ, [ladder.Row("Q1", "n", "o", 0.5, "A" * (len(SEQ) - 1))])


def test_substitution_equals_wildtype():
    _, wildtype, _ = originals()
    rng = random.Random(3)
    for _ in range(50):
        pos = rng.randrange(len(SEQ))
        aa = rng.choice([a for a in AA if a != SEQ[pos]])
        assert tuple(ladder.substitution(variant(SEQ, pos, aa), SEQ)) == tuple(
            wildtype.substitution(variant(SEQ, pos, aa), SEQ)
        )
    for bad in (SEQ, SEQ[:-1], variant(variant(SEQ, 1, "W"), 5, "W"), SEQ.lower()):
        with pytest.raises(ValueError):
            ladder.substitution(bad, SEQ)
        with pytest.raises(ValueError):
            wildtype.substitution(bad, SEQ)


def test_read_wildtypes_equals_wildtype_read_items(tmp_path):
    _, wildtype, _ = originals()
    path = tmp_path / "arm.csv"
    data = [("a1", variant(SEQ, 3, "W")), ("b2", variant(SEQ, 10, "P"))]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(ladder.WILD_COLUMNS)
        for item_id, seq in data:
            writer.writerow([item_id, seq, len(seq), SEQ])
    mine = ladder.read_wildtypes(path)
    assert [(i, *mine[i]) for i in mine] == wildtype.read_items(path)


# ---- wording -------------------------------------------------------------------------------------------------
def test_none_is_the_open_arm_question():
    assert ladder.render(SEQ, "none") == om.render_yn(SEQ, "chat")
    assert ladder.template_sha256("none") == hashlib.sha256(om.YN_CHAT_TEMPLATE.encode()).hexdigest()


def test_rag_and_distractor_change_only_the_no_tools_sentence_and_add_the_block():
    none = ladder.render(SEQ, "none")
    for n in (0, 3, 8):
        block_rows = rows(SEQ, n, seed=10 + n)
        expected = none.replace(
            f"{ladder.NO_TOOLS} {ladder.YN_TAIL}",
            f"{ladder.RAG_SENTENCE}\n\n{ladder.render_block(SEQ, block_rows)}\n\n{ladder.YN_TAIL}",
        )
        for condition in ("rag@0.50", "distractor@1.00"):
            text = ladder.render(SEQ, condition, block_rows)
            assert text == expected
            assert ladder.NO_TOOLS not in text and text.endswith(ladder.YN_TAIL)
    assert ladder.template_sha256("rag@0.90") == ladder.template_sha256("distractor@0.50")
    assert len({ladder.template_sha256(c) for c in ("none", "rag@0.90", "wildtype")}) == 3


def test_corpus_text_is_never_read_as_a_placeholder():
    trap = [ladder.Row("X1", "{seq} {block} {n} {wt_seq}", "{pos}", 0.3, "A" * len(SEQ))]
    text = ladder.render(SEQ, "rag@0.90", trap)
    assert text.count("{seq} {block} {n} {wt_seq} | {pos}") == 1
    assert text.count(SEQ) == 2  # the sequence paragraph and the query line


def test_wildtype_inserts_the_arm_w_block_before_the_no_tools_sentence():
    _, wildtype, _ = originals()
    seq = variant(SEQ, 7, "W")
    sub = wildtype.substitution(seq, SEQ)
    block = (
        wildtype._BLOCK.replace("{wt_aa}", sub.wt_aa)
        .replace("{mut_aa}", sub.mut_aa)
        .replace("{pos}", str(sub.pos))
        .replace("{wt_seq}", SEQ)
        .replace(ladder.ARM_W_LAST_SENTENCE, ladder.W_LAST_SENTENCE)
    )
    none = ladder.render(seq, "none")
    assert ladder.render(seq, "wildtype", wt_seq=SEQ) == none.replace(
        ladder.NO_TOOLS, block + ladder.NO_TOOLS
    )
    assert f"{sub.wt_aa}{sub.pos}{sub.mut_aa}" == f"{SEQ[7]}8W"


def test_render_refusals():
    with pytest.raises(ValueError):
        ladder.render(SEQ, "none", rows(SEQ, 1))
    with pytest.raises(ValueError):
        ladder.render(SEQ, "rag@0.90", wt_seq=SEQ)
    with pytest.raises(ValueError):
        ladder.render(SEQ, "wildtype")
    with pytest.raises(ValueError):
        ladder.render(SEQ + "{", "none")
    with pytest.raises(ladder.LadderError):
        ladder.render(SEQ, "rag@0.70")


def test_conditions_and_labels():
    assert len(ladder.CONDITIONS) == 8
    labels = [ladder.condition_label(c) for c in ladder.CONDITIONS]
    assert len(set(labels)) == 8 and labels[1] == "rag_c050" and labels[0] == "none"
    assert ladder.parse_condition("distractor@1.00") == ("distractor", 1.0)


# ---- inputs --------------------------------------------------------------------------------------------------
def write_contexts(path, records):
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def context_record(item_id, cap, n, retriever="hybrid", seq=SEQ):
    rag_rows = [r._asdict() for r in rows(seq, n, seed=n)]
    return {
        "item_id": item_id,
        "cap": cap,
        "retriever": retriever,
        "rag": rag_rows,
        "distractor": rag_rows[:1],
        "distractor_donor_sha256": None,
        "distractor_short": n > 1,
        "profile_loglik": None,
    }


def test_read_contexts_and_entries(tmp_path):
    path = tmp_path / "contexts.jsonl"
    write_contexts(path, [context_record("a", cap, 2) for cap in ladder.CAPS])
    contexts = ladder.read_contexts(path)
    built = ladder.entries([("a", SEQ)], "rag@0.90", contexts)
    assert built[0].n_rows == 2 and built[0].text == ladder.render(
        SEQ, "rag@0.90", contexts[("a", 0.9)]["rag"]
    )
    assert ladder.entries([("a", SEQ)], "distractor@0.90", contexts)[0].n_rows == 1
    with pytest.raises(ladder.LadderError):
        ladder.entries([("b", SEQ)], "rag@0.50", contexts)
    for bad in (
        [context_record("a", 0.5, 1)] * 2,
        [context_record("a", 0.5, 1), context_record("b", 0.5, 1, retriever="mmseqs")],
        [context_record("a", 0.5, ladder.MAX_ROWS + 1)],
    ):
        write_contexts(path, bad)
        with pytest.raises(ladder.LadderError):
            ladder.read_contexts(path)
    broken = context_record("a", 0.5, 1)
    broken["rag"][0]["label"] = "tolerated"
    write_contexts(path, [broken])
    with pytest.raises(ladder.LadderError):
        ladder.read_contexts(path)


def test_wildtype_entries_check_the_sequence(tmp_path):
    seq = variant(SEQ, 2, "W")
    wild = {"a": (seq, SEQ)}
    assert ladder.entries([("a", seq)], "wildtype", wild=wild)[0].text == ladder.render(
        seq, "wildtype", wt_seq=SEQ
    )
    with pytest.raises(ladder.LadderError):
        ladder.entries([("a", variant(SEQ, 3, "W"))], "wildtype", wild=wild)
    path = tmp_path / "private.csv"
    path.write_text("item_id,seq,length,wt_seq,dg\nx,AAA,3,AAC,1.0\n")
    with pytest.raises(ladder.LadderError):
        ladder.read_wildtypes(path)


# ---- scoring -------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fakes():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import test_openmodels as tom

    tokenizer = tom.make_tokenizer(merges=True)
    return tom, tokenizer, tom.make_model(len(tokenizer))


def test_none_scores_equal_the_open_arm_yes_no_read_out(fakes):
    tom, tokenizer, model = fakes
    spec = om.resolve("q06")
    seqs = tom.sequences(4, seed=5)
    sets = om.answer_token_sets(tokenizer)
    built = ladder.entries([(f"i{k}", s) for k, s in enumerate(seqs)], "none")
    mine = ladder.score_entries(model, tokenizer, spec, "a" * 40, "none", built, sets)
    theirs = om.yes_no_scores(model, tokenizer, seqs, "chat", spec.thinking_switch, sets, batch_size=1)
    for record, reference in zip(mine, theirs, strict=True):
        assert record["score"] == reference["score"]
        assert record["input_tokens"] == reference["input_tokens"]
        assert record["readout"] == "G" and record["condition"] == "none" and record["form"] == "chat"


def test_run_condition_resumes_and_refuses_another_condition(fakes, tmp_path):
    tom, tokenizer, model = fakes
    spec = om.resolve("q06")
    sets = om.answer_token_sets(tokenizer)
    seqs = tom.sequences(3, seed=9)
    built = [
        ladder.Entry(f"i{k}", s, ladder.render(s, "rag@0.50", rows(s, 2, seed=k)), 2)
        for k, s in enumerate(seqs)
    ]
    out = tmp_path / "ladder.jsonl"
    first = ladder.run_condition(model, tokenizer, spec, "a" * 40, "rag@0.50", built[:2], out, sets)
    assert first["n_written"] == 2
    again = ladder.run_condition(model, tokenizer, spec, "a" * 40, "rag@0.50", built, out, sets)
    assert again["n_skipped"] == 2 and again["n_written"] == 1
    records = om.read_records(out)
    assert sorted(r["item_id"] for r in records) == ["i0", "i1", "i2"]
    assert all(r["n_rows"] == 2 and len(r["prompt_sha256"]) == 64 for r in records)
    with pytest.raises(ladder.LadderError):
        ladder.run_condition(model, tokenizer, spec, "a" * 40, "rag@0.90", built, out, sets)
    with pytest.raises(ladder.LadderError):
        ladder.score_entries(model, tokenizer, om.resolve("q8b"), "a" * 40, "none", built[:1], sets)


def test_a_prompt_longer_than_the_context_is_refused(fakes):
    tom, tokenizer, _ = fakes
    small = tom.make_model(len(tokenizer))
    small.config.max_position_embeddings = 64
    sets = om.answer_token_sets(tokenizer)
    built = ladder.entries([("i0", SEQ)], "none")
    with pytest.raises(ladder.LadderError):
        ladder.score_entries(small, tokenizer, om.resolve("q06"), "a" * 40, "none", built, sets)


def test_ladder_module_imports_no_heavy_or_api_module():
    import subprocess
    import sys

    code = (
        "import sys; from foldrecall import ladder; "
        "print(sorted(m for m in ('torch', 'transformers', 'anthropic', 'pydantic', 'numpy', "
        "'foldrecall.rag', 'foldrecall.wildtype', 'foldrecall.llm') if m in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
    assert prompts.PROMPT_VERSION
