"""The retrieval arm: the registered question with related Swiss-Prot sequences shown beside it.

render_rag, the "distractor" control (rows of an unrelated item, true identity to this query), profile_loglik
(a model-free reference rule) and the retrieve_homologs tool (cache keyed by sha256(sequence);
build_rag_server exposes it over MCP). Every function depends only on the sequence shown to the model and on
rows computed from it, never on an item id, label, mutation or wild type.
"""
# No `from __future__ import annotations`: the MCP server reads the tool function's annotations as objects.

import hashlib
import json
import logging
import math
import os
import pathlib
import sys
import threading
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field

from . import prompts, retrieval, tools

log = logging.getLogger(__name__)

RAG_PROMPT_VERSION = "v2"
MODES = ("rag", "distractor", "none")
# The one sentence of the registered main prompt that this arm changes (the same one arm T changes).
MAIN_SENTENCE = "Answer from your own knowledge and reasoning; no tools or databases are available."
# True with rows and without: it announces a search and its result, not that something was found.
RAG_SENTENCE = (
    "Swiss-Prot was searched for sequences related to this one by sequence similarity, and the "
    "result is shown below (related sequences are aligned to the query residue by residue; '-' "
    "is a gap, '.' is not aligned); you may use it together with your own knowledge and "
    "reasoning."
)
# The block goes in front of the answer-format paragraph, so that the last thing the model reads is still
# the registered instruction on how to end its answer.
BLOCK_ANCHOR = "\n\nEnd your answer with a single JSON object"
BLOCK_HEADER = (
    "Related sequences from Swiss-Prot. Each line starts with the related sequence written on "
    "the query's positions (one character per query residue), then its accession, protein name, "
    "organism and percent identity to the query. The first line is the query itself."
)
QUERY_LINE = "{seq}  query"
ROW_LINE = "{row}  {accession} | {name} | {organism} | {identity}% identity"
NO_ROWS_BLOCK = "Related sequences from Swiss-Prot: no related sequence was found."
ROW_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ.-")

DISTRACTOR_SEED = 20261208
# Two queries are "unrelated" when their best local alignment would be expected more than this many times
# by chance in a search of the corpus: far looser than the 1e-3 that makes a hit, to leave a margin.
DISTRACTOR_MIN_EVALUE = 1.0
PROFILE_PSEUDOCOUNT = 1.0
UNIFORM_BACKGROUND = 1.0 / 20.0


@dataclass(frozen=True)
class ContextRow:
    """One line of the block. `identity` is a fraction; `row` has one character per query position."""

    accession: str
    name: str
    organism: str
    identity: float
    row: str


def _get(hit: Any, name: str) -> Any:
    return hit[name] if isinstance(hit, Mapping) else getattr(hit, name)


def context_rows(hits: Iterable[Any], cap: float, max_rows: int = retrieval.MAX_ROWS) -> list[ContextRow]:
    """Stages 3 and 4 on reranked hits (retrieval.Hit objects or the dicts of the run file): identity at
    most `cap`, then the max_rows best bit scores."""
    if not 0.0 < cap <= 1.0:
        raise ValueError("an identity cap is a fraction in (0, 1]")
    kept = sorted(
        (h for h in hits if _get(h, "identity") <= cap),
        key=lambda h: (-_get(h, "bits"), _get(h, "accession")),
    )
    return [
        ContextRow(
            _get(h, "accession"),
            _get(h, "name"),
            _get(h, "organism"),
            float(_get(h, "identity")),
            _get(h, "row"),
        )
        for h in kept[:max_rows]
    ]


def _one_line(text: str) -> str:
    """Corpus text goes into a prompt: keep it on one line, whatever the header held."""
    return " ".join(str(text).split())


def render_block(seq: str, rows: Sequence[ContextRow]) -> str:
    """The inserted block: the query, then one line per row; or the statement that nothing was found."""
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


def _split_registered(text: str) -> tuple[str, str]:
    """The registered text with the sentence replaced, cut where the block goes. Fails loudly if the
    registered wording no longer holds the sentence or the anchor exactly once."""
    if text.count(MAIN_SENTENCE) != 1:
        raise ValueError("the registered prompt no longer holds the no-tools sentence exactly once")
    if text.count(BLOCK_ANCHOR) != 1:
        raise ValueError("the registered prompt no longer holds the answer-format paragraph exactly once")
    head, tail = text.replace(MAIN_SENTENCE, RAG_SENTENCE).split(BLOCK_ANCHOR)
    return head, BLOCK_ANCHOR + tail


def render_rag(seq: str, rows: Sequence[ContextRow]) -> str:
    """The retrieval prompt: prompts.render(seq) with the no-tools sentence replaced and the block inserted
    before the answer-format paragraph. The distractor control uses this same function with other rows."""
    head, tail = _split_registered(prompts.render(seq))
    return head + "\n\n" + render_block(seq, rows) + tail


def render(seq: str, mode: str, rows: Sequence[ContextRow] = ()) -> str:
    """The prompt of one condition: 'rag' and 'distractor' show rows, 'none' is the registered prompt."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if mode == "none":
        if rows:
            raise ValueError("the 'none' control shows no rows")
        return prompts.render(seq)
    return render_rag(seq, rows)


def rag_template() -> str:
    """The unfilled retrieval wording: the registered template with the sentence replaced and {block}
    where the block goes."""
    head, tail = _split_registered(prompts._TEMPLATE)
    return head + "\n\n{block}" + tail


def template_sha256(kind: str = "rag") -> str:
    """Fingerprint of the unfilled wording of one condition, for manifests. 'rag' and 'distractor' share
    one wording by design (only the rows differ), so they share one fingerprint; it covers the template and
    the fixed text of the block. 'none' is the registered main prompt's own fingerprint."""
    if kind == "none":
        return prompts.template_sha256("main")
    if kind not in MODES:
        raise ValueError(f"unknown prompt kind {kind!r}")
    parts = [rag_template(), BLOCK_HEADER, QUERY_LINE, ROW_LINE, NO_ROWS_BLOCK]
    return hashlib.sha256("\x1e".join(parts).encode("utf-8")).hexdigest()


def reanchor(row: str, length: int) -> str:
    """A donor's row on a recipient of another length: the first `length` characters, padded with '.'
    (not aligned). Position i of the donor's query becomes position i of the recipient."""
    return row[:length].ljust(length, ".")


def pair_evalue(a: str, b: str, n_residues: int) -> float:
    """E-value of the best local alignment between two queries, with the stage-2 aligner and the search
    space of the corpus (the shorter of the two as the query), so 'significant' means what it means for a
    hit."""
    bits = retrieval.bit_score(retrieval.local_score(a, b))
    return retrieval.evalue(bits, min(len(a), len(b)), n_residues)


def unrelated(a: str, b: str, n_residues: int, min_evalue: float = DISTRACTOR_MIN_EVALUE) -> bool:
    """True when the two queries have no alignment that is even weakly significant."""
    return a != b and pair_evalue(a, b, n_residues) > min_evalue


@dataclass(frozen=True)
class Distractor:
    """The rows of the distractor control for one query. `donor` is the other item's sequence (None when
    no row was needed or none could be found); `short` is True when fewer rows than asked were available."""

    donor: str | None
    rows: tuple[ContextRow, ...]
    short: bool


def _order(seed: int, recipient: str, donor: str) -> str:
    """A fixed pseudo-random order of donors per recipient. A hash, not a shared generator: the choice for
    one item does not depend on which other items were processed before it."""
    return hashlib.sha256(f"{seed}|{recipient}|{donor}".encode()).hexdigest()


def choose_distractor(
    seq: str,
    n_rows: int,
    own_accessions: Collection[str],
    pool: Mapping[str, Sequence[ContextRow]],
    n_residues: int,
    seed: int = DISTRACTOR_SEED,
) -> Distractor:
    """n_rows rows from the context of another query in `pool` (query sequence -> its rows, best first).

    The donor is the first, in the order (difference in length, seeded hash), that is unrelated to `seq`
    (see `unrelated`) and has n_rows rows left after dropping hits of `seq` itself. Rows are re-anchored to
    len(seq) and the percent identity is recomputed against `seq` (retrieval.row_identity), because the block
    says "percent identity to the query" and a number from another query would be false.
    """
    if n_rows == 0:
        return Distractor(None, (), False)
    own = set(own_accessions)
    donors = sorted(
        (d for d in pool if d != seq), key=lambda d: (abs(len(d) - len(seq)), _order(seed, seq, d))
    )
    fallback: tuple[str, list[ContextRow]] | None = None
    for donor in donors:
        rows = [r for r in pool[donor] if r.accession not in own]
        if not rows or not unrelated(seq, donor, n_residues):
            continue
        if len(rows) >= n_rows:
            fallback = (donor, rows[:n_rows])
            break
        if fallback is None or len(rows) > len(fallback[1]):
            fallback = (donor, rows)
    if fallback is None:
        return Distractor(None, (), True)
    donor, rows = fallback
    placed = [(r, reanchor(r.row, len(seq))) for r in rows]
    moved = tuple(
        ContextRow(r.accession, r.name, r.organism, retrieval.row_identity(seq, row), row)
        for r, row in placed
    )
    return Distractor(donor, moved, len(moved) < n_rows)


def contexts(
    sequences: Sequence[str],
    hits: Mapping[str, Sequence[Any]],
    cap: float,
    n_residues: int,
    max_rows: int = retrieval.MAX_ROWS,
    seed: int = DISTRACTOR_SEED,
) -> dict[str, dict[str, Any]]:
    """For every query sequence: its rows under `cap` ('rag') and its distractor. `hits` maps a query
    sequence to all its reranked hits. Donor rows are taken from the donor's context under the same cap;
    the percent identity shown for them is the one to the recipient (see choose_distractor), so it is low."""
    capped = {s: context_rows(hits.get(s, ()), cap, max_rows=10**9) for s in dict.fromkeys(sequences)}
    out: dict[str, dict[str, Any]] = {}
    for s, rows in capped.items():
        own = {_get(h, "accession") for h in hits.get(s, ())}
        out[s] = {
            "rag": rows[:max_rows],
            "distractor": choose_distractor(s, min(len(rows), max_rows), own, capped, n_residues, seed),
        }
    return out


def profile_loglik(
    query: str,
    rows: Sequence[str],
    pseudocount: float = PROFILE_PSEUDOCOUNT,
    background: Mapping[str, float] | None = None,
) -> float:
    """Log-likelihood of the query under a profile counted from the rows; higher = fits the family better.

    For each query position with at least one aligned residue in the rows (n of them; gaps and unaligned
    positions do not count): ln((c + a * bg) / (n + a)), where c is how many of the n residues equal the
    query's residue, a is the pseudocount (1) and bg the background frequency of the query's residue.
    The background is uniform, 1/20, unless one is given: it needs no table and, the two variants of a pair
    carrying the same new amino acid, a composition-aware background would add the same term to both.
    Summed over positions. NaN when there is no row or no aligned position.
    """
    if any(len(row) != len(query) for row in rows):
        raise ValueError("every row must have one character per query position")
    total, used = 0.0, 0
    for i, residue in enumerate(query):
        column = [row[i] for row in rows if row[i] not in ".-"]
        if not column:
            continue
        bg = UNIFORM_BACKGROUND if background is None else background[residue]
        total += math.log((column.count(residue) + pseudocount * bg) / (len(column) + pseudocount))
        used += 1
    return total if used else math.nan


TOOL_NAME = "retrieve_homologs"
SERVER_NAME = "foldrecall-retrieval"
CACHE_ENV = "FOLDRECALL_RETRIEVAL_CACHE"
CAP_ENV = "FOLDRECALL_RAG_MAX_IDENTITY"
CACHE_FORMAT = "foldrecall-retrieval-cache/1"
RUN_DIR_DEFAULT = "retrieval_v2"
CACHE_FILE = "retrieval_cache.json"
DEFAULT_K, MAX_K = retrieval.MAX_ROWS, 20
DEFAULT_MAX_IDENTITY = 0.9
DIGITS_IDENTITY = 1
# The only fields an entry and a hit may have: nothing that could identify an item, a domain or a label.
ENTRY_FIELDS = frozenset({"sequence", "hits"})
HIT_FIELDS = frozenset(retrieval.HIT_FIELDS)
NOT_ALLOWED = "this server answers only for the sequence(s) it was started for"

HOMOLOGS_DESCRIPTION = (
    "Sequences related to a protein sequence, found in UniProtKB/Swiss-Prot (the reviewed part of UniProt) "
    "by sequence similarity and each re-aligned to the query with one local aligner (BLOSUM62, gap costs "
    f"11/1). Only alignments with an E-value of at most {retrieval.MAX_EVALUE:g} against the whole database "
    "count as related.\n"
    "Arguments: sequence; k = the most rows to return (default "
    f"{DEFAULT_K}, at most {MAX_K}); max_identity = rows more identical to the query than this fraction are "
    f"left out (default {DEFAULT_MAX_IDENTITY:g}, between 0 and 1).\n"
    "Returns:\n"
    "- length: number of residues of the query.\n"
    "- max_identity: the identity limit that was applied.\n"
    "- n_rows: number of rows returned; 0 means no related sequence was found under that limit.\n"
    "- rows: best alignment score first, each {accession, protein, organism, identity_pct, row}. row is the "
    "related sequence written on the query's positions: exactly `length` characters, the related protein's "
    "residue at each aligned query position, '-' where it has a gap, '.' where the position is outside the "
    "alignment. identity_pct is the percentage of aligned positions with the same residue.\n"
    "The result depends only on the arguments: the same call always gives the same result."
)


class HomologRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accession: str = Field(description="UniProtKB accession")
    protein: str = Field(description="protein name in Swiss-Prot")
    organism: str = Field(description="source organism")
    identity_pct: float = Field(description="percent of aligned positions identical to the query")
    row: str = Field(
        description="the related sequence on the query's positions: residue, '-' gap, '.' not "
        "aligned; one character per query residue"
    )


class Homologs(BaseModel):
    """Output of retrieve_homologs; the MCP output schema is generated from it."""

    model_config = ConfigDict(extra="forbid")
    length: int = Field(description="number of residues of the query")
    max_identity: float = Field(description="identity limit that was applied (fraction)")
    n_rows: int = Field(description="number of rows returned")
    rows: list[HomologRow] = Field(description="related sequences, best alignment score first")


def tool_spec() -> dict[str, Any]:
    """Name, description and input schema of the tool, for a client that is not MCP."""
    properties = {
        "sequence": {
            "type": "string",
            "description": tools.SEQUENCE_DESCRIPTION,
            "pattern": tools.SEQUENCE_PATTERN,
            "minLength": tools.MIN_LENGTH,
            "maxLength": tools.MAX_LENGTH,
        },
        "k": {
            "type": "integer",
            "description": "the most rows to return",
            "minimum": 1,
            "maximum": MAX_K,
            "default": DEFAULT_K,
        },
        "max_identity": {
            "type": "number",
            "exclusiveMinimum": 0,
            "maximum": 1,
            "description": "leave out rows more identical to the query than this fraction",
            "default": DEFAULT_MAX_IDENTITY,
        },
    }
    return {
        "name": TOOL_NAME,
        "description": HOMOLOGS_DESCRIPTION,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": ["sequence"],
            "additionalProperties": False,
        },
    }


def _number(x: object) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def check_entry(key: str, entry: Mapping[str, Any]) -> None:
    """Refuse an entry that is not exactly {sequence, hits} with well-formed hits under the right key.
    A stray field (an id, a label) is an error, not something to ignore."""
    if set(entry) != ENTRY_FIELDS:
        raise ValueError(f"entry {key[:12]}: fields {sorted(entry)}, expected {sorted(ENTRY_FIELDS)}")
    seq = entry["sequence"]
    try:
        tools.validate_sequence(seq)
    except tools.ToolError as e:
        raise ValueError(f"entry {key[:12]}: {e}") from None
    if tools.cache_key(seq) != key:
        raise ValueError(f"entry {key[:12]}: key is not sha256(sequence)")
    if not isinstance(entry["hits"], list):
        raise ValueError(f"entry {key[:12]}: hits is not a list")
    last = math.inf
    for hit in entry["hits"]:
        if not isinstance(hit, Mapping) or set(hit) != HIT_FIELDS:
            raise ValueError(f"entry {key[:12]}: a hit must have exactly the fields {sorted(HIT_FIELDS)}")
        if not all(isinstance(hit[f], str) for f in ("accession", "name", "organism", "row")):
            raise ValueError(f"entry {key[:12]}: a hit has a text field that is not text")
        if len(hit["row"]) != len(seq) or not set(hit["row"]) <= ROW_ALPHABET:
            raise ValueError(f"entry {key[:12]}: a row does not have one character per query residue")
        if not all(_number(hit[f]) for f in ("bits", "evalue", "identity", "coverage")):
            raise ValueError(f"entry {key[:12]}: a hit has a number that is not finite")
        if not (0 <= hit["identity"] <= 1 and 0 < hit["coverage"] <= 1 and hit["evalue"] >= 0):
            raise ValueError(f"entry {key[:12]}: identity, coverage or E-value out of range")
        if hit["bits"] > last:
            raise ValueError(f"entry {key[:12]}: hits are not sorted by bit score")
        last = hit["bits"]


def make_cache_document(
    hits_by_sequence: Mapping[str, Sequence[Mapping[str, Any]]], info: Mapping[str, Any]
) -> dict[str, Any]:
    """The JSON document behind the tool: every reranked hit of each sequence, keyed by sha256(sequence).
    The cap and k are applied when the tool is called, so one cache serves every rung of the ladder."""
    entries = {
        tools.cache_key(seq): {"sequence": seq, "hits": [dict(h) for h in hits]}
        for seq, hits in hits_by_sequence.items()
    }
    doc = {"format": CACHE_FORMAT, "info": dict(info), "entries": entries}
    RetrievalCache.from_document(doc)  # never write what the loader refuses
    return doc


class RetrievalCache:
    """A loaded, checked cache document."""

    def __init__(self, entries: dict[str, dict[str, Any]], info: dict[str, Any]):
        self.entries, self.info = entries, info

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> Self:
        if doc.get("format") != CACHE_FORMAT:
            raise ValueError(f"not a retrieval cache of format {CACHE_FORMAT}")
        if set(doc) != {"format", "info", "entries"}:
            raise ValueError(f"unexpected top-level fields {sorted(doc)}")
        for key, entry in doc["entries"].items():
            check_entry(key, entry)
        return cls(dict(doc["entries"]), dict(doc["info"]))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        with open(path, encoding="utf-8") as handle:
            return cls.from_document(json.load(handle))


_lock = threading.RLock()
_state: dict[str, Any] = {"path": None, "cache": None}


def default_cache_path() -> pathlib.Path | None:
    """$FOLDRECALL_RETRIEVAL_CACHE, else $FOLDRECALL_RUNS/retrieval_v2/retrieval_cache.json, else none."""
    if os.environ.get(CACHE_ENV):
        return pathlib.Path(os.environ[CACHE_ENV])
    if os.environ.get("FOLDRECALL_RUNS"):
        return pathlib.Path(os.environ["FOLDRECALL_RUNS"]) / RUN_DIR_DEFAULT / CACHE_FILE
    return None


def configure(cache_path: str | os.PathLike[str] | None = None) -> None:
    """Point the tool at a cache file (None: the environment default) and forget what was loaded."""
    with _lock:
        _state.update(path=None if cache_path is None else pathlib.Path(cache_path), cache=None)


def get_cache() -> RetrievalCache:
    """The configured cache, loaded and checked once. The reason for a failure is logged on the server;
    the caller is told only that the data are unavailable."""
    with _lock:
        if _state["cache"] is None:
            path = _state["path"] or default_cache_path()
            if path is None:
                log.warning("no retrieval cache configured (set %s)", CACHE_ENV)
                raise tools.ToolError(
                    "cache_unavailable", "the precomputed retrieval data are not available on this server"
                )
            try:
                _state["cache"] = RetrievalCache.load(path)
            except (OSError, ValueError, KeyError, TypeError) as e:
                log.warning("retrieval cache %s could not be loaded: %s", path, e)
                raise tools.ToolError(
                    "cache_unavailable", "the precomputed retrieval data could not be loaded on this server"
                ) from None
        return _state["cache"]


def check_arguments(k: object, max_identity: object) -> tuple[int, float]:
    """k and max_identity as given, or a ToolError that says what is wrong. Nothing is clamped silently."""
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise tools.ToolError("invalid_argument", f"invalid k: expected a whole number from 1 to {MAX_K}")
    if not _number(max_identity) or not 0 < max_identity <= 1:
        raise tools.ToolError(
            "invalid_argument",
            "invalid max_identity: expected a fraction above 0 and at most 1 (for example 0.9)",
        )
    return k, float(max_identity)


def homolog_result(sequence: str, entry: Mapping[str, Any], k: int, max_identity: float) -> dict[str, Any]:
    """retrieve_homologs output from a cache entry: the cap, then the k best bit scores."""
    kept = [h for h in entry["hits"] if h["identity"] <= max_identity][:k]
    rows = [
        {
            "accession": h["accession"],
            "protein": h["name"],
            "organism": h["organism"],
            "identity_pct": round(100.0 * h["identity"], DIGITS_IDENTITY),
            "row": h["row"],
        }
        for h in kept
    ]
    return {"length": len(sequence), "max_identity": max_identity, "n_rows": len(rows), "rows": rows}


def retrieve_homologs(
    sequence: str, k: int = DEFAULT_K, max_identity: float = DEFAULT_MAX_IDENTITY
) -> dict[str, Any]:
    """Related Swiss-Prot sequences of one sequence (see HOMOLOGS_DESCRIPTION), from the precomputed
    cache. Depends on the arguments only; a sequence that was not precomputed is refused, never searched."""
    seq = tools.validate_sequence(sequence)
    k, max_identity = check_arguments(k, max_identity)
    entry = get_cache().entries.get(tools.cache_key(seq))
    if entry is None:
        raise tools.ToolError(
            "not_cached",
            "no precomputed result for this sequence: this server answers "
            "only for the sequences it has precomputed",
        )
    return homolog_result(seq, entry, k, max_identity)


SequenceArg = Annotated[
    str,
    Field(
        description=tools.SEQUENCE_DESCRIPTION,
        json_schema_extra={
            "pattern": tools.SEQUENCE_PATTERN,
            "minLength": tools.MIN_LENGTH,
            "maxLength": tools.MAX_LENGTH,
        },
    ),
]
KArg = Annotated[int, Field(description=f"the most rows to return (1 to {MAX_K})")]
IdentityArg = Annotated[
    float,
    Field(description="leave out rows more identical to the query than this fraction (above 0, at most 1)"),
]


def build_rag_server(
    allowed_sequences: Iterable[str] | None = None, identity_cap: float | None = None
) -> Any:
    """An MCP server with the one tool, on the pattern of mcp_server.build_server.

    allowed_sequences: answer only for these (every other valid sequence gets one and the same refusal,
    so the server does not reveal which sequences are in the cache).
    identity_cap: the highest max_identity this server serves. Without it a caller could ask for
    max_identity = 1 and be handed the parent of a variant, which is exactly what the cap ladder is there
    to control; with it a higher request is lowered to the cap and the result states the value applied.
    """
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError as McpToolError
    from mcp.types import ToolAnnotations

    if identity_cap is not None and not 0 < identity_cap <= 1:
        raise ValueError("identity_cap is a fraction in (0, 1]")
    allowed = None if allowed_sequences is None else frozenset(allowed_sequences)
    description = HOMOLOGS_DESCRIPTION
    if identity_cap is not None:
        description += (
            f"\nOn this server max_identity cannot exceed {identity_cap:g}; a higher value is lowered to it."
        )
    instructions = (
        "One read-only tool, retrieve_homologs: sequences from UniProtKB/Swiss-Prot related to a "
        f"protein sequence of {tools.MIN_LENGTH}-{tools.MAX_LENGTH} upper-case one-letter "
        "amino-acid codes, aligned to it position by position."
    )
    srv = MCPServer(SERVER_NAME, instructions=instructions)
    read_only = ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
    )

    @srv.tool(name=TOOL_NAME, description=description, annotations=read_only)
    def retrieve_homologs_tool(
        sequence: SequenceArg, k: KArg = DEFAULT_K, max_identity: IdentityArg = DEFAULT_MAX_IDENTITY
    ) -> Homologs:
        try:
            seq = tools.validate_sequence(sequence)
            if allowed is not None and seq not in allowed:
                raise McpToolError(NOT_ALLOWED)
            k_ok, cap = check_arguments(k, max_identity)
            if identity_cap is not None:
                cap = min(cap, identity_cap)
            return Homologs.model_validate(retrieve_homologs(seq, k_ok, cap))
        except tools.ToolError as e:
            raise McpToolError(str(e)) from e

    return srv


def main() -> None:
    """stdio entry point (python -m foldrecall.rag). The cache is loaded before the server starts; the
    served identity cap comes from $FOLDRECALL_RAG_MAX_IDENTITY and defaults to 0.9, so the parent of a
    variant is never served unless that is asked for explicitly."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    try:
        get_cache()
    except tools.ToolError as e:
        print(f"foldrecall.rag: {e} (see the warning above; set {CACHE_ENV})", file=sys.stderr)
        raise SystemExit(2) from None
    build_rag_server(identity_cap=float(os.environ.get(CAP_ENV, DEFAULT_MAX_IDENTITY))).run("stdio")


if __name__ == "__main__":
    main()
