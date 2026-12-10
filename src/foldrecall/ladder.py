"""Arm G: the retrieval ladder on open-weight chat models, read out as log p(Yes) - log p(No).

One yes/no question (openmodels.YN_CHAT_TEMPLATE) per test variant under eight conditions that differ only in
the outside information given: none; rag@c (Swiss-Prot relatives, identity capped at c); distractor@c;
wildtype. Prompts use the public item file and retrieval contexts only; nothing here reads a label. The module
runs where the Anthropic SDK and pydantic are absent, so texts taken from wildtype.py and rag.py are copies:
tests/test_ladder.py checks each equals its original."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from foldrecall import openmodels as om
from foldrecall import prompts

LADDER_PROMPT_VERSION = "v1"
READOUT = "G"
FORM = "chat"
CAPS = (0.50, 0.90, 1.00)
MAX_ROWS = 8  # retrieval.MAX_ROWS
KINDS = ("none", "rag", "distractor", "wildtype")
CONDITIONS = (
    "none",
    "rag@0.50",
    "rag@0.90",
    "rag@1.00",
    "distractor@0.50",
    "distractor@0.90",
    "distractor@1.00",
    "wildtype",
)
AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")

NO_TOOLS = "Answer from your own knowledge and reasoning; no tools or databases are available."
RAG_SENTENCE = (
    "Swiss-Prot was searched for sequences related to this one by sequence similarity, and the "
    "result is shown below (related sequences are aligned to the query residue by residue; '-' "
    "is a gap, '.' is not aligned); you may use it together with your own knowledge and "
    "reasoning."
)
BLOCK_HEADER = (
    "Related sequences from Swiss-Prot. Each line starts with the related sequence written on "
    "the query's positions (one character per query residue), then its accession, protein name, "
    "organism and percent identity to the query. The first line is the query itself."
)
QUERY_LINE = "{seq}  query"
ROW_LINE = "{row}  {accession} | {name} | {organism} | {identity}% identity"
NO_ROWS_BLOCK = "Related sequences from Swiss-Prot: no related sequence was found."
ROW_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ.-")
ARM_W_LAST_SENTENCE = (
    "Your three answers are about the variant, the first sequence, and not about the wild type."
)
W_LAST_SENTENCE = "The question below is about the variant, the first sequence, and not about the wild type."
W_BLOCK = (
    "This sequence is a variant. It is the wild-type sequence below with one amino-acid substitution, "
    "{wt_aa}{pos}{mut_aa}: residue {pos} is {wt_aa} in the wild type and {mut_aa} in the sequence above "
    "(residue numbers start at 1).\n\n"
    "Wild-type sequence:\n{wt_seq}\n\n"
    f"{W_LAST_SENTENCE}\n\n"
)
WILD_COLUMNS = ("item_id", "seq", "length", "wt_seq")

YN_TAIL = f"{om.YN_QUESTION} Answer with exactly one word: Yes or No."
_HEAD, _LAST = om.YN_CHAT_TEMPLATE.rsplit("\n\n", 1)
if _LAST != f"{NO_TOOLS} {YN_TAIL}" or om._NO_TOOLS != NO_TOOLS or not _HEAD.endswith("Sequence:\n{seq}"):
    raise RuntimeError("the yes/no question no longer ends with the no-tools sentence and the question")
BLOCK_SLOT = "{block}"
TEMPLATES = {
    "none": om.YN_CHAT_TEMPLATE,
    "rag": f"{_HEAD}\n\n{RAG_SENTENCE}\n\n{BLOCK_SLOT}\n\n{YN_TAIL}",
    "wildtype": f"{_HEAD}\n\n{W_BLOCK}{NO_TOOLS} {YN_TAIL}",
}


class LadderError(om.OpenArmError):
    """A refusal of this arm: bad input, a file of another set-up, a prompt longer than the model reads."""


class Row(NamedTuple):
    """One line of the Swiss-Prot block. `identity` is a fraction; `row` has one character per residue."""

    accession: str
    name: str
    organism: str
    identity: float
    row: str


class Substitution(NamedTuple):
    wt_aa: str
    pos: int
    mut_aa: str


def parse_condition(condition: str) -> tuple[str, float | None]:
    """'rag@0.90' -> ('rag', 0.9); 'none' -> ('none', None). Only the eight registered conditions exist."""
    if condition not in CONDITIONS:
        raise LadderError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")
    kind, _, cap = condition.partition("@")
    return kind, (float(cap) if cap else None)


def condition_label(condition: str) -> str:
    """A file-name form: 'rag@0.90' -> 'rag_c090', 'none' -> 'none'."""
    kind, cap = parse_condition(condition)
    return kind if cap is None else f"{kind}_c{round(cap * 100):03d}"


def template_kind(condition: str) -> str:
    """'rag' and 'distractor' share one wording by design: only the rows differ."""
    kind, _ = parse_condition(condition)
    return "rag" if kind == "distractor" else kind


def template_sha256(condition: str) -> str:
    """Fingerprint of the unfilled wording of a condition, with the fixed text of the block where there is
    one. 'none' is the fingerprint of the open-weight arm's yes/no question itself."""
    kind = template_kind(condition)
    parts = [TEMPLATES[kind]]
    if kind == "rag":
        parts += [BLOCK_HEADER, QUERY_LINE, ROW_LINE, NO_ROWS_BLOCK]
    return hashlib.sha256("\x1e".join(parts).encode("utf-8")).hexdigest()


def fingerprints() -> dict[str, str]:
    return {
        "ladder_prompt_version": LADDER_PROMPT_VERSION,
        **{f"template_{kind}_sha256": template_sha256(kind) for kind in ("none", "rag@0.50", "wildtype")},
    }


def substitution(seq: str, wt_seq: str) -> Substitution:
    """The one substitution that turns wt_seq into seq (copy of wildtype.substitution)."""
    for name, value in (("variant", seq), ("wild type", wt_seq)):
        if not isinstance(value, str) or not value or set(value) - AA20:
            raise ValueError(f"the {name} must be a non-empty string of the 20 amino-acid letters")
    if len(seq) != len(wt_seq):
        raise ValueError("the variant and the wild type differ in length, so this is not a substitution")
    changed = [i for i, (a, b) in enumerate(zip(wt_seq, seq, strict=True)) if a != b]
    if len(changed) != 1:
        raise ValueError(f"the variant differs from the wild type at {len(changed)} positions, not at one")
    i = changed[0]
    return Substitution(wt_seq[i], i + 1, seq[i])


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def render_block(seq: str, rows: Sequence[Row]) -> str:
    """The Swiss-Prot block (copy of rag.render_block): the query, then one line per row; or the statement
    that nothing was found."""
    if not rows:
        return NO_ROWS_BLOCK
    lines = [BLOCK_HEADER, QUERY_LINE.format(seq=seq)]
    for r in rows:
        if len(r.row) != len(seq) or not set(r.row) <= ROW_ALPHABET:
            raise ValueError(f"row of {r.accession} is not {len(seq)} characters of residues, '-' and '.'")
        lines.append(
            ROW_LINE.format(
                row=r.row,
                accession=_one_line(r.accession),
                name=_one_line(r.name),
                organism=_one_line(r.organism),
                identity=f"{100.0 * r.identity:.0f}",
            )
        )
    return "\n".join(lines)


def render(seq: str, condition: str, rows: Sequence[Row] = (), wt_seq: str | None = None) -> str:
    """The user message of one condition for one sequence."""
    kind, _ = parse_condition(condition)
    if kind in ("none", "wildtype") and rows:
        raise ValueError(f"the {kind!r} condition shows no Swiss-Prot rows")
    if (kind == "wildtype") != (wt_seq is not None):
        raise ValueError("a wild type is given with the 'wildtype' condition and only with it")
    if kind == "none":
        return prompts._fill(TEMPLATES["none"], seq)
    if kind == "wildtype":
        sub = substitution(seq, wt_seq)
        text = (
            TEMPLATES["wildtype"]
            .replace("{wt_aa}", sub.wt_aa)
            .replace("{mut_aa}", sub.mut_aa)
            .replace("{pos}", str(sub.pos))
            .replace("{wt_seq}", wt_seq)
        )
        return prompts._fill(text, seq)
    text = prompts._fill(TEMPLATES["rag"], seq)
    if text.count(BLOCK_SLOT) != 1:
        raise ValueError("the filled template must hold the block slot exactly once")
    head, tail = text.split(BLOCK_SLOT)
    return head + render_block(seq, rows) + tail


def _row(entry: Mapping[str, Any]) -> Row:
    if set(entry) != set(Row._fields):
        raise LadderError(f"a context row has fields {sorted(entry)}, expected {sorted(Row._fields)}")
    return Row(
        str(entry["accession"]),
        str(entry["name"]),
        str(entry["organism"]),
        float(entry["identity"]),
        str(entry["row"]),
    )


def read_contexts(path: str | os.PathLike[str]) -> dict[tuple[str, float], dict[str, Any]]:
    """contexts.jsonl of steps/run_retrieval.py: one line per (item_id, cap) -> its rag and distractor rows.

    Every line must name the same retriever, each (item_id, cap) must appear once, and no condition may
    hold more than MAX_ROWS rows."""
    out: dict[tuple[str, float], dict[str, Any]] = {}
    retrievers: set[str] = set()
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            record = json.loads(line)
            key = (str(record["item_id"]), float(record["cap"]))
            if key in out:
                raise LadderError(f"{path} line {number}: {key} appears twice")
            rag_rows = [_row(entry) for entry in record["rag"]]
            distractor_rows = [_row(entry) for entry in record["distractor"]]
            if len(rag_rows) > MAX_ROWS or len(distractor_rows) > MAX_ROWS:
                raise LadderError(f"{path} line {number}: more than {MAX_ROWS} rows")
            retrievers.add(str(record["retriever"]))
            out[key] = {
                "rag": rag_rows,
                "distractor": distractor_rows,
                "retriever": record["retriever"],
                "profile_loglik": record.get("profile_loglik"),
                "distractor_short": bool(record.get("distractor_short")),
            }
    if len(retrievers) != 1:
        raise LadderError(f"{path} names {len(retrievers)} retrievers ({sorted(retrievers)}); expected one")
    return out


def read_wildtypes(path: str | os.PathLike[str]) -> dict[str, tuple[str, str]]:
    """item_id -> (seq, wt_seq) from the arm-W item file. Any other column is refused (copy of the checks of
    wildtype.read_items): a file with more columns may be the private one."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        if sorted(columns) != sorted(WILD_COLUMNS):
            raise LadderError(
                f"{path} has columns {list(columns)}; expected exactly {list(WILD_COLUMNS)} "
                "(is this the private item file?)"
            )
        rows = list(reader)
    out: dict[str, tuple[str, str]] = {}
    for number, row in enumerate(rows, start=2):
        item_id, seq, wt_seq = row["item_id"], row["seq"], row["wt_seq"]
        if not item_id or item_id in out:
            raise LadderError(f"{path} line {number}: item_id {item_id!r} is empty or repeated")
        if row["length"] != str(len(seq)):
            raise LadderError(f"{path} line {number}: length {row['length']!r} does not match the sequence")
        try:
            substitution(seq, wt_seq)
        except ValueError as error:
            raise LadderError(f"{path} line {number}: {error}") from None
        out[item_id] = (seq, wt_seq)
    if not out:
        raise LadderError(f"{path} has no items")
    return out


class Entry(NamedTuple):
    item_id: str
    seq: str
    text: str
    n_rows: int


def entries(
    items: Iterable[tuple[str, str]],
    condition: str,
    contexts: Mapping[tuple[str, float], Mapping[str, Any]] | None = None,
    wild: Mapping[str, tuple[str, str]] | None = None,
) -> list[Entry]:
    """The prompt of every item under one condition. An item without its context line, or without its wild
    type, is an error: a condition runs on all the items or on none."""
    kind, cap = parse_condition(condition)
    out = []
    for item_id, seq in items:
        rows: Sequence[Row] = ()
        wt_seq = None
        if kind in ("rag", "distractor"):
            if contexts is None or (item_id, cap) not in contexts:
                raise LadderError(f"no retrieval context for item {item_id} at cap {cap}")
            rows = contexts[(item_id, cap)][kind]
        elif kind == "wildtype":
            if wild is None or item_id not in wild:
                raise LadderError(f"no wild type for item {item_id}")
            shown, wt_seq = wild[item_id]
            if shown != seq:
                raise LadderError(
                    f"item {item_id}: the arm-W file and the public item file disagree on its sequence"
                )
        out.append(Entry(item_id, seq, render(seq, condition, rows, wt_seq), len(rows)))
    return out


def context_limit(model: Any) -> int | None:
    value = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    return int(value) if isinstance(value, int) and value > 0 else None


def score_entries(
    model: Any,
    tokenizer: Any,
    spec: om.OpenModel,
    revision: str,
    condition: str,
    batch: Sequence[Entry],
    sets: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """The yes/no read-out of each entry, one prompt per forward pass (batch 1: no padding, so a score does
    not depend on the other items). A prompt longer than the model's context is refused, never cut."""
    if spec.kind != "chat":
        raise LadderError(f"{spec.repo} is a base model; the ladder asks chat models only")
    limit = context_limit(model)
    pad_id = om._pad_id(tokenizer)
    records = []
    for entry in batch:
        ids = om._encode(tokenizer, om.chat_text(tokenizer, entry.text, spec.thinking_switch))
        if limit is not None and len(ids) >= limit:
            raise LadderError(
                f"item {entry.item_id}, {condition}: {len(ids)} prompt tokens, the model reads {limit}"
            )
        logp = om.next_token_logprobs(model, [ids], pad_id)
        result = om.yes_no_from_logprobs(logp[0], sets["yes"], sets["no"])
        result["top_token"] = om._decode(tokenizer, [result.pop("top_id")])
        record = om._base(spec, revision, READOUT, entry.item_id, entry.seq)
        record.update(
            result,
            form=FORM,
            condition=condition,
            n_rows=entry.n_rows,
            input_tokens=len(ids),
            prompt_sha256=hashlib.sha256(entry.text.encode("utf-8")).hexdigest(),
        )
        if result["low_joint_mass"]:
            record["problems"].append(
                f"Yes and No together hold only {result['joint_mass']:.3f} of the "
                f"next-token probability (top token {result['top_token']!r})"
            )
        records.append(record)
    return records


def run_condition(
    model: Any,
    tokenizer: Any,
    spec: om.OpenModel,
    revision: str,
    condition: str,
    items: Sequence[Entry],
    out: str | os.PathLike[str],
    sets: Mapping[str, Any],
    *,
    log: Callable[[str], None] | None = None,
    log_every: int = 50,
) -> dict[str, Any]:
    """Score every entry under one condition into `out`, one JSON line per item, resumably: items already in
    `out` are skipped, and a file that holds another model, revision, read-out or condition is refused."""
    existing = om.read_records(out)
    wanted = (spec.repo, revision, READOUT, condition)
    for record in existing:
        found = (record.get("model"), record.get("revision"), record.get("readout"), record.get("condition"))
        if found != wanted:
            raise LadderError(f"{out} already holds records of {found}, not of {wanted}")
    done = {record["item_id"] for record in existing}
    if len(done) != len(existing):
        raise LadderError(f"{out} holds an item twice")
    todo = [entry for entry in sorted(items, key=lambda e: e.item_id) if entry.item_id not in done]
    n_problems = 0
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as handle:
        for number, entry in enumerate(todo, start=1):
            (record,) = score_entries(model, tokenizer, spec, revision, condition, [entry], sets)
            n_problems += bool(record["problems"])
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            if log is not None and (number % log_every == 0 or number == len(todo)):
                log(f"G {spec.tag} {condition}: {number}/{len(todo)} items")
    return {
        "condition": condition,
        "n_items": len(items),
        "n_skipped": len(items) - len(todo),
        "n_written": len(todo),
        "n_with_problems": n_problems,
    }
