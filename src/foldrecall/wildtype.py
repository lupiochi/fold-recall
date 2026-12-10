"""Arm W: the registered question with the wild-type sequence and the substitution handed over.

Provides render, arm_items / write_items / read_items, build_request, submit (Message Batches), collect and
load_responses. The added block is computed from the two sequences only: no stability, class, domain name or pairing.
Ids start with "w": the frozen id tables of llm.py are extended in memory only inside `_kind_known`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from foldrecall import llm, prompts

WILDTYPE_PROMPT_VERSION = "v1"
KIND = "wildtype"
TAG = "w"  # custom_id prefix of this arm
EFFORT = "low"  # the arm is read against arm L, so it is sent at arm L's effort
ARM_COLUMNS = ("item_id", "seq", "length", "wt_seq")
VARIANT_KINDS = ("broken", "tolerated")
AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
# The registered sentence the block is placed before.
MAIN_SENTENCE = "Answer from your own knowledge and reasoning; no tools or databases are available."

# Filled by str.replace, like the registered template. Every value that goes in is made of letters or digits.
_BLOCK = (
    "This sequence is a variant. It is the wild-type sequence below with one amino-acid substitution, "
    "{wt_aa}{pos}{mut_aa}: residue {pos} is {wt_aa} in the wild type and {mut_aa} in the sequence above "
    "(residue numbers start at 1).\n\n"
    "Wild-type sequence:\n{wt_seq}\n\n"
    "Your three answers are about the variant, the first sequence, and not about the wild type.\n\n"
)


class Substitution(NamedTuple):
    """One amino-acid substitution, numbered from 1 in the sequence that is shown."""

    wt_aa: str
    pos: int
    mut_aa: str

    @property
    def label(self) -> str:
        return f"{self.wt_aa}{self.pos}{self.mut_aa}"


def substitution(seq: str, wt_seq: str) -> Substitution:
    """The one substitution that turns wt_seq into seq. Anything else is an error, never a best guess."""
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


def _insert(text: str, block: str) -> str:
    """`text` with `block` placed before the no-tools sentence. Fails if the registered text has moved."""
    if text.count(MAIN_SENTENCE) != 1:
        raise ValueError("the registered prompt no longer holds the no-tools sentence exactly once")
    head, tail = text.split(MAIN_SENTENCE)
    if not head.endswith("\n\n"):
        raise ValueError("the registered prompt no longer has a paragraph break before the no-tools sentence")
    return head + block + MAIN_SENTENCE + tail


def render(seq: str, wt_seq: str) -> str:
    """The arm-W prompt for one variant: prompts.render(seq) with the wild-type block added.

    Derived from the registered text at call time, so the two prompts cannot drift apart.
    """
    sub = substitution(seq, wt_seq)
    block = (
        _BLOCK.replace("{wt_aa}", sub.wt_aa)
        .replace("{mut_aa}", sub.mut_aa)
        .replace("{pos}", str(sub.pos))
        .replace("{wt_seq}", wt_seq)
    )
    return _insert(prompts.render(seq), block)


def template_sha256() -> str:
    """Fingerprint of the unfilled arm-W wording, stored in every manifest so a silent edit is detectable."""
    return hashlib.sha256(_insert(prompts._TEMPLATE, _BLOCK).encode("utf-8")).hexdigest()


def make_custom_id(item_id: str, model: str, replicate: int) -> str:
    """'w_<modeltag>_r<replicate>_<itemid>': the main-arm id with the kind letter swapped, so every check of
    llm.make_custom_id applies."""
    return TAG + llm.make_custom_id(item_id, model, replicate, "main")[1:]


def parse_custom_id(custom_id: str) -> llm.RequestKey:
    """Invert make_custom_id; the kind of the returned key is 'wildtype'."""
    if not isinstance(custom_id, str) or not custom_id.startswith(TAG + "_"):
        raise ValueError(f"not an arm-W custom_id: {custom_id!r}")
    key = llm.parse_custom_id(llm.KIND_TAGS["main"] + custom_id[len(TAG) :])
    return key._replace(kind=KIND)


_known_depth = 0


@contextmanager
def _kind_known() -> Iterator[None]:
    """Inside this block the frozen id functions read a 'w' id; outside, their tables are as registered."""
    global _known_depth
    if _known_depth == 0:
        if KIND in llm.KIND_TAGS or TAG in llm._TAG_KINDS:
            raise RuntimeError(f"the kind {KIND!r} or the letter {TAG!r} is already in use in foldrecall.llm")
        llm.KIND_TAGS[KIND] = TAG
        llm._TAG_KINDS[TAG] = KIND
    _known_depth += 1
    try:
        yield
    finally:
        _known_depth -= 1
        if _known_depth == 0:
            llm.KIND_TAGS.pop(KIND, None)
            llm._TAG_KINDS.pop(TAG, None)


def arm_items(private_rows: Iterable[Mapping[str, str]], split: str = "test") -> list[dict[str, Any]]:
    """The arm file from the rows of the private item table: one row per variant of `split`.

    Only item_id, seq, length and wt_seq leave this function. The private `mutation` column is used once, as
    a check: the substitution computed from the two sequences must be the one the table states.
    """
    rows = [row for row in private_rows if row["split"] == split]
    wild: dict[str, str] = {}
    for row in rows:
        if row["kind"] == "wt":
            if row["domain"] in wild:
                raise ValueError("a domain has two wild-type rows")
            wild[row["domain"]] = row["seq"]
    out: list[dict[str, Any]] = []
    for row in rows:
        if row["kind"] not in VARIANT_KINDS:
            continue
        if row["domain"] not in wild:
            raise ValueError("a variant has no wild-type row in the same split")
        wt_seq = wild[row["domain"]]
        found = substitution(row["seq"], wt_seq).label
        if found != row["mutation"]:
            raise ValueError(
                f"item {row['item_id']}: the sequences differ by {found}, the table says otherwise"
            )
        out.append(
            {"item_id": row["item_id"], "seq": row["seq"], "length": len(row["seq"]), "wt_seq": wt_seq}
        )
    if not out:
        raise ValueError(f"no variant rows in split {split!r}")
    if len({row["item_id"] for row in out}) != len(out):
        raise ValueError("an item id is repeated")
    return sorted(out, key=lambda row: row["item_id"])


def write_items(rows: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ARM_COLUMNS)
        writer.writeheader()
        writer.writerows({name: row[name] for name in ARM_COLUMNS} for row in rows)


def read_items(path: str | Path) -> list[tuple[str, str, str]]:
    """(item_id, seq, wt_seq) from the arm file. Any other column is refused: it may be the private file."""
    with Path(path).expanduser().open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        if sorted(columns) != sorted(ARM_COLUMNS):
            raise ValueError(
                f"{path} has columns {list(columns)}; expected exactly {list(ARM_COLUMNS)} "
                "(is this the private item file?)"
            )
        rows = list(reader)
    items: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for number, row in enumerate(rows, start=2):
        item_id, seq, wt_seq = row["item_id"], row["seq"], row["wt_seq"]
        if not item_id or item_id in seen:
            raise ValueError(f"{path} line {number}: item_id {item_id!r} is empty or repeated")
        if row["length"] != str(len(seq)):
            raise ValueError(f"{path} line {number}: length {row['length']!r} does not match the sequence")
        try:
            substitution(seq, wt_seq)
        except ValueError as exc:
            raise ValueError(f"{path} line {number}: {exc}") from None
        seen.add(item_id)
        items.append((item_id, seq, wt_seq))
    if not items:
        raise ValueError(f"{path} has no items")
    return items


def build_request(
    item_id: str,
    seq: str,
    wt_seq: str,
    model: str,
    replicate: int,
    max_tokens: int,
    effort: str = EFFORT,
) -> Request:
    """One batch entry: one variant with its wild type, one model, one replicate."""
    custom_id = make_custom_id(item_id, model, replicate)
    params = MessageCreateParamsNonStreaming(
        **llm._message_params(model, render(seq, wt_seq), max_tokens, effort)
    )
    return Request(custom_id=custom_id, params=params)


def submit(
    client: Any,
    requests: Sequence[Request],
    name: str,
    run_dir: str | Path,
    cap_usd: float,
    est_tokens_in: float,
    est_tokens_out: float,
) -> dict[str, Any]:
    """Send the requests, one batch per model, and return the manifest written to run_dir/name.

    Same manifest fields as llm.submit, so llm.status and llm.collect read it. Checks come before the API; no
    force or resume. A batch is never sent twice by a retry (max_retries=0: the SDK sends no idempotency key).
    """
    if not isinstance(name, str) or not llm._NAME.fullmatch(name):
        raise llm.HarnessError(f"run name {name!r} must use only letters, digits, '.', '_' and '-'")
    if (
        isinstance(cap_usd, bool)
        or not isinstance(cap_usd, (int, float))
        or not math.isfinite(cap_usd)
        or cap_usd <= 0
    ):
        raise llm.HarnessError(f"cap_usd must be a positive number, got {cap_usd!r}")
    with _kind_known():
        keys = llm._check_requests(requests)
    if any(key.kind != KIND for key in keys):
        raise llm.HarnessError("every request of this arm must carry an arm-W custom_id")
    models = [key.model for key in keys]
    estimate = llm.estimate_cost(models, est_tokens_in, est_tokens_out)
    if estimate > cap_usd:
        raise llm.CapExceeded(
            f"estimated cost ${estimate:.2f} for {len(requests)} requests is above the cap ${cap_usd:.2f}; "
            "nothing was sent"
        )
    worst = sum(
        (
            est_tokens_in * llm.PRICES[r["params"]["model"]]["input"]
            + r["params"]["max_tokens"] * llm.PRICES[r["params"]["model"]]["output"]
        )
        / 1e6
        * llm.BATCH_DISCOUNT
        for r in requests
    )
    plan = llm._plan(requests, llm.MAX_BATCH_REQUESTS, llm.SAFE_BATCH_BYTES)
    out_dir = Path(run_dir).expanduser() / name
    manifest_path = out_dir / "manifest.json"
    requests_path = out_dir / "requests.jsonl"
    if manifest_path.exists():
        raise llm.ManifestExists(
            f"{manifest_path} already exists, so this run was already submitted (or a submit failed part-way: "
            "read its state). Nothing was sent."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    tmp = requests_path.with_name(requests_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for index, (_, chunk) in enumerate(plan):
            for request in chunk:
                line = json.dumps({"batch_index": index, **request}, sort_keys=True) + "\n"
                digest.update(line.encode("utf-8"))
                handle.write(line)
    tmp.replace(requests_path)
    manifest: dict[str, Any] = {
        "name": name,
        "state": "submitting",
        "created_at": llm._now(),
        "api": "message_batches",
        "sdk_version": getattr(anthropic, "__version__", None),
        "kinds": [KIND],
        "prompt_version": {KIND: WILDTYPE_PROMPT_VERSION},
        "prompt_sha256": {KIND: template_sha256()},
        "derived_from": {
            "kind": "main",
            "prompt_version": prompts.PROMPT_VERSION,
            "prompt_sha256": prompts.template_sha256("main"),
        },
        "effort": llm._efforts(requests),
        "n_requests": len(requests),
        "models": dict(Counter(models)),
        "replicates": sorted({key.replicate for key in keys}),
        "n_items": len({key.item_id for key in keys}),
        "max_tokens": sorted({r["params"]["max_tokens"] for r in requests}),
        "cap_usd": cap_usd,
        "estimate": {
            "formula": "sum over requests of (in*price_in + out*price_out) / 1e6 * 0.5",
            "est_tokens_in": est_tokens_in,
            "est_tokens_out": est_tokens_out,
            "cost_usd": estimate,
            "cost_usd_by_model": {
                model: llm.estimate_cost([model] * count, est_tokens_in, est_tokens_out)
                for model, count in Counter(models).items()
            },
            "worst_case_usd_if_every_answer_hits_max_tokens": worst,
        },
        "prices_usd_per_mtok": {model: llm.PRICES[model] for model in dict.fromkeys(models)},
        "batch_discount": llm.BATCH_DISCOUNT,
        "requests_file": requests_path.name,
        "requests_sha256": digest.hexdigest(),
        "superseded": [],
        "batches": [
            {
                "index": index,
                "model": model,
                "n_requests": len(chunk),
                "custom_ids_sha256": llm._ids_sha256(r["custom_id"] for r in chunk),
                "batch_id": None,
            }
            for index, (model, chunk) in enumerate(plan)
        ],
        "error": None,
    }
    llm._write_json(manifest_path, manifest)

    sender = client.with_options(max_retries=0)
    for entry, (_, chunk) in zip(manifest["batches"], plan, strict=True):
        failure = None
        try:
            batch = sender.messages.batches.create(requests=chunk)
        except Exception as exc:
            failure = llm._safe(exc, client)
        if failure is not None:
            manifest["state"] = "failed"
            manifest["error"] = {
                "batch_index": entry["index"],
                "at": llm._now(),
                "message": failure,
                "note": "If this was a timeout or connection error the batch may still exist on the server: "
                "check the console before sending these requests again, or it may be paid for twice.",
            }
            llm._write_json(manifest_path, manifest)
            done = sum(1 for b in manifest["batches"] if b["batch_id"])
            raise llm.HarnessError(
                f"batch {entry['index'] + 1} of {len(plan)} failed ({failure}); {done} batch(es) were created "
                f"and are recorded in {manifest_path}"
            )
        entry["batch_id"] = llm._field(batch, "id")
        entry["created_at"] = llm._iso(llm._field(batch, "created_at"))
        entry["expires_at"] = llm._iso(llm._field(batch, "expires_at"))
        entry["processing_status"] = llm._field(batch, "processing_status")
        llm._write_json(manifest_path, manifest)
    manifest["state"] = "submitted"
    manifest["submitted_at"] = llm._now()
    llm._write_json(manifest_path, manifest)
    return manifest


def collect(client: Any, manifest: Mapping[str, Any] | str | Path, out_path: str | Path) -> dict[str, Any]:
    """llm.collect for a manifest of this arm: the records carry item_id, model, replicate and the kind."""
    info = llm.load_manifest(manifest)
    if info.get("kinds") != [KIND]:
        raise llm.HarnessError("this manifest was not written by the arm-W submit")
    with _kind_known():
        return llm.collect(client, info, out_path)


def load_responses(jsonl_path: str | Path, lengths: Mapping[str, int]):
    """analysis.load_responses for a file collected by this arm; the returned table says kind 'wildtype'.

    The frozen loader reads main-arm ids only, so each record is handed to it under the main-arm id in a
    temporary copy; the file is not changed. A file of another arm, or one with a repeated (item, model,
    replicate), is refused."""
    import tempfile

    from foldrecall import analysis

    seen: set[tuple[str, str, int]] = set()
    with tempfile.TemporaryDirectory() as tmp:
        as_main = Path(tmp) / "as_main.jsonl"
        with open(jsonl_path, encoding="utf-8") as source, as_main.open("w", encoding="utf-8") as copy:
            for line in source:
                if not line.strip():
                    continue
                record = json.loads(line)
                key = parse_custom_id(record["custom_id"])
                if key[:3] in seen:
                    raise ValueError(f"{record['custom_id']!r} appears twice in {jsonl_path}")
                seen.add(key[:3])
                record["custom_id"] = llm.make_custom_id(key.item_id, key.model, key.replicate, "main")
                copy.write(json.dumps(record) + "\n")
        frame = analysis.load_responses(str(as_main), dict(lengths))
    frame["kind"] = KIND
    return frame
