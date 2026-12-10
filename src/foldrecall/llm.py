"""Talk to the models through the Message Batches API: price, build, submit, poll, collect.

Why this is its own module: every dollar and every request leaves from here, so the rules live in one place.

  * nothing is sent unless the estimated cost fits under an explicit cap;
  * what was sent is written down before it is sent (manifest.json and requests.jsonl), so a crash can never
    leave a paid batch that nobody can find;
  * a prompt is never resubmitted by accident (the manifest blocks it);
  * every result line is kept exactly as the API classified it. Refusals, truncations and errors are counted,
    never dropped, because which answers are missing is itself a result;
  * the API key never reaches a log, an exception message or a file.

Request shape, checked against the installed SDK (anthropic 2.17.0): the three models think by default, so
no `thinking` block and no sampling parameters are sent; depth is set by output_config.effort. No system
prompt, no tools, no fallback model, so each answer comes from the named model and from the prompt alone.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from foldrecall import prompts

# Standard prices in USD per million tokens (platform pricing page, read 2026-12-08). Thinking tokens are
# billed as output tokens and are already inside usage.output_tokens.
PRICES: dict[str, dict[str, float]] = {
    "claude-fable-5-2": {"input": 8.0, "output": 40.0},
    "claude-opus-5-5": {"input": 4.0, "output": 20.0},
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0},
}
# Cache multipliers on the input price. The harness never asks for caching, so these only matter if the
# API reports cache tokens anyway; they are priced rather than ignored so a cost can never be understated.
CACHE_WRITE_5M = 1.25
CACHE_WRITE_1H = 2.0
CACHE_READ: dict[str, float] = {"claude-fable-5-2": 0.025, "claude-opus-5-5": 0.05, "claude-sonnet-5-5": 0.05}
BATCH_DISCOUNT = 0.5

EFFORT = "high"                      # the registered default (PROTOCOL.md section 3, arm M)
EFFORTS = ("low", "medium", "high", "xhigh", "max")   # arm L uses "low"
API_BASE_URL = "https://api.anthropic.com"
MODEL_TAGS: dict[str, str] = {"claude-fable-5-2": "f52", "claude-opus-5-5": "o55", "claude-sonnet-5-5": "s55"}
KIND_TAGS: dict[str, str] = {"main": "m", "probe": "p"}
_TAG_MODELS = {tag: model for model, tag in MODEL_TAGS.items()}
_TAG_KINDS = {tag: kind for kind, tag in KIND_TAGS.items()}

# API limits for one batch (batch-processing guide): 100,000 requests or 256 MB, whichever comes first.
# The byte limit is used with a margin because the size is measured here, not by the server.
MAX_BATCH_REQUESTS = 100_000
MAX_BATCH_BYTES = 256 * 1024 * 1024
SAFE_BATCH_BYTES = int(MAX_BATCH_BYTES * 0.9)

_CUSTOM_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")        # the API rule for custom_id
_ITEM_ID = re.compile(r"[a-zA-Z0-9_-]+")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")       # run names become directory names
_REPLICATE = re.compile(r"r(0|[1-9][0-9]*)")
RESULT_TYPES = ("succeeded", "errored", "canceled", "expired")
TRUNCATED_STOPS = ("max_tokens", "model_context_window_exceeded")


class HarnessError(RuntimeError):
    """Any refusal by the harness itself. The message is always safe to print: it never holds the key."""


class CapExceeded(HarnessError):
    """The estimated cost is above the cap, so nothing was sent."""


class ManifestExists(HarnessError):
    """This run name was already submitted; sending it again would pay twice."""


class RequestKey(NamedTuple):
    """What a custom_id stands for. It carries no ground truth: the item id is an opaque hash."""

    item_id: str
    model: str
    replicate: int
    kind: str


# --------------------------------------------------------------------------------------------- cost


def _field(obj: Any, name: str) -> Any:
    """Read a field from an SDK object or a plain dict (results are built without validation)."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _tokens(usage: Any, name: str, required: bool = False) -> int:
    """A token count as a non-negative integer; a missing optional count is zero."""
    value = _field(usage, name)
    if value is None and not required:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"usage.{name} is {value!r}, not a non-negative integer")
    return value


def _price(model: str) -> dict[str, float]:
    """An unknown model has no price; guessing one would make the cap meaningless."""
    if model not in PRICES:
        raise KeyError(f"no price registered for model {model!r}; known models: {sorted(PRICES)}")
    return PRICES[model]


def cost(model: str, usage: Any, batch: bool = True) -> float:
    """Dollars for one response, from the usage block the API returned (SDK `Usage` or a dict).

    input_tokens excludes cached tokens, so the cache counts are added on top. Cache writes with no
    5-minute/1-hour breakdown are priced as 5-minute writes.
    """
    price = _price(model)
    n_in = _tokens(usage, "input_tokens", required=True)
    n_out = _tokens(usage, "output_tokens", required=True)
    n_read = _tokens(usage, "cache_read_input_tokens")
    n_write = _tokens(usage, "cache_creation_input_tokens")
    breakdown = _field(usage, "cache_creation")
    if breakdown is not None:
        n_1h = _tokens(breakdown, "ephemeral_1h_input_tokens")
        n_5m = max(_tokens(breakdown, "ephemeral_5m_input_tokens"), n_write - n_1h)
    else:
        n_1h, n_5m = 0, n_write
    dollars = (
        n_in * price["input"]
        + n_out * price["output"]
        + n_5m * price["input"] * CACHE_WRITE_5M
        + n_1h * price["input"] * CACHE_WRITE_1H
        + n_read * price["input"] * CACHE_READ[model]
    ) / 1e6
    return dollars * (BATCH_DISCOUNT if batch else 1.0)


def estimate_cost(models: Iterable[str], est_tokens_in: float, est_tokens_out: float) -> float:
    """Batch cost if every request used the estimated tokens: n * (in*price_in + out*price_out) * 0.5."""
    for label, value in (("est_tokens_in", est_tokens_in), ("est_tokens_out", est_tokens_out)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be a positive number, got {value!r}")
    total = 0.0
    for model in models:
        price = _price(model)
        total += (est_tokens_in * price["input"] + est_tokens_out * price["output"]) / 1e6 * BATCH_DISCOUNT
    return total


# ----------------------------------------------------------------------------------------- requests


def make_custom_id(item_id: str, model: str, replicate: int, kind: str = "main") -> str:
    """A reversible id within the API rule ^[a-zA-Z0-9_-]{1,64}$. Too long is an error, never a truncation."""
    if model not in MODEL_TAGS:
        raise KeyError(f"no tag registered for model {model!r}; known models: {sorted(MODEL_TAGS)}")
    if kind not in KIND_TAGS:
        raise ValueError(f"kind must be one of {sorted(KIND_TAGS)}, got {kind!r}")
    if isinstance(replicate, bool) or not isinstance(replicate, int) or replicate < 0:
        raise ValueError(f"replicate must be a non-negative integer, got {replicate!r}")
    if not isinstance(item_id, str) or not _ITEM_ID.fullmatch(item_id):
        raise ValueError(f"item id {item_id!r} must use only letters, digits, hyphens and underscores")
    custom_id = f"{KIND_TAGS[kind]}_{MODEL_TAGS[model]}_r{replicate}_{item_id}"
    if not _CUSTOM_ID.fullmatch(custom_id):
        raise ValueError(f"custom_id {custom_id!r} is longer than the 64 characters the API allows")
    return custom_id


def parse_custom_id(custom_id: str) -> RequestKey:
    """Invert make_custom_id. The item id comes last because it is the only part that may hold '_'."""
    parts = custom_id.split("_", 3) if isinstance(custom_id, str) else []
    if len(parts) != 4 or parts[0] not in _TAG_KINDS or parts[1] not in _TAG_MODELS:
        raise ValueError(f"not a custom_id made by this harness: {custom_id!r}")
    replicate = _REPLICATE.fullmatch(parts[2])
    if replicate is None or not _ITEM_ID.fullmatch(parts[3]):
        raise ValueError(f"not a custom_id made by this harness: {custom_id!r}")
    return RequestKey(parts[3], _TAG_MODELS[parts[1]], int(replicate.group(1)), _TAG_KINDS[parts[0]])


def _message_params(model: str, prompt: str, max_tokens: int, effort: str = EFFORT) -> dict[str, Any]:
    """The one request shape used everywhere, so the batch and the live call cannot drift apart."""
    _price(model)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"max_tokens must be a positive integer, got {max_tokens!r}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}, got {effort!r}")
    return {
        "model": model,
        "max_tokens": max_tokens,
        "output_config": {"effort": effort},
        "messages": [{"role": "user", "content": prompt}],
    }


def build_request(
    item_id: str, seq: str, model: str, replicate: int, max_tokens: int, kind: str = "main",
    effort: str = EFFORT,
) -> Request:
    """One batch entry: one sequence, one model, one replicate."""
    custom_id = make_custom_id(item_id, model, replicate, kind)
    prompt = prompts.render(seq) if kind == "main" else prompts.render_probe(seq)
    params = MessageCreateParamsNonStreaming(**_message_params(model, prompt, max_tokens, effort))
    return Request(custom_id=custom_id, params=params)


# ------------------------------------------------------------------------------------------- submit


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso(value: Any) -> str | None:
    """Timestamps arrive as datetime from the SDK and as text from an unvalidated result."""
    if value is None:
        return None
    return value.isoformat() if isinstance(value, datetime) else str(value)


def _safe(exc: BaseException, client: Any) -> str:
    """An error description with the key cut out, in case some layer below ever echoes it.

    Callers raise HarnessError after the except block has ended, not inside it, so the new error carries
    no chained SDK exception (those hold the request, and the request holds the authorization header).
    """
    text = f"{type(exc).__name__}: {exc}"
    key = getattr(client, "api_key", None)
    if isinstance(key, str) and key:
        text = text.replace(key, "[redacted]")
    return text


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write through a temporary file so a crash never leaves a half-written manifest."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _ids_sha256(custom_ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(custom_ids).encode("utf-8")).hexdigest()


def _plan(
    requests: Sequence[Request], max_requests: int, max_bytes: int
) -> list[tuple[str, list[Request]]]:
    """Split into batches of one model each, inside the request-count and byte limits.

    One model per batch keeps the manifest readable (a batch id means one model). Sizes are measured with
    the default json.dumps separators, which is never smaller than the compact body the SDK sends.
    """
    if max_requests < 1 or max_bytes < 1:
        raise ValueError("max_requests and max_bytes must be positive")
    by_model: dict[str, list[Request]] = {}
    for request in requests:
        by_model.setdefault(request["params"]["model"], []).append(request)
    plan: list[tuple[str, list[Request]]] = []
    for model, group in by_model.items():
        chunk: list[Request] = []
        size = 0
        for request in group:
            n_bytes = len(json.dumps(request).encode("utf-8")) + 2
            if n_bytes > max_bytes:
                raise HarnessError(f"request {request['custom_id']} alone is larger than the batch byte limit")
            if chunk and (len(chunk) >= max_requests or size + n_bytes > max_bytes):
                plan.append((model, chunk))
                chunk, size = [], 0
            chunk.append(request)
            size += n_bytes
        plan.append((model, chunk))
    return plan


def _efforts(requests: Sequence[Request]) -> str | list[str]:
    """The effort setting of a batch: one string when uniform (the usual case), else the sorted list."""
    found = sorted({r["params"]["output_config"]["effort"] for r in requests})
    return found[0] if len(found) == 1 else found


def _check_requests(requests: Sequence[Request]) -> list[RequestKey]:
    """Every request must be one this harness built: known model, valid unique id, id matching the model."""
    if not requests:
        raise HarnessError("no requests to submit")
    keys: list[RequestKey] = []
    seen: set[str] = set()
    for request in requests:
        custom_id = request["custom_id"]
        key = parse_custom_id(custom_id)
        if not _CUSTOM_ID.fullmatch(custom_id):
            raise HarnessError(f"custom_id {custom_id!r} breaks the API rule ^[a-zA-Z0-9_-]{{1,64}}$")
        if custom_id in seen:
            raise HarnessError(f"custom_id {custom_id!r} appears twice; each must be unique in a batch")
        seen.add(custom_id)
        if request["params"]["model"] != key.model:
            raise HarnessError(f"custom_id {custom_id!r} does not match its model {request['params']['model']!r}")
        keys.append(key)
    return keys


def submit(
    client: Any,
    requests: Sequence[Request],
    name: str,
    run_dir: str | Path,
    cap_usd: float,
    est_tokens_in: float,
    est_tokens_out: float,
    *,
    force: bool = False,
    resume: bool = False,
    max_requests: int = MAX_BATCH_REQUESTS,
    max_bytes: int = SAFE_BATCH_BYTES,
) -> dict[str, Any]:
    """Send the requests as one or more batches and return the manifest written to run_dir/name.

    Order of checks: the requests, the cost cap, the existing manifest; only then the API. The manifest and
    the exact requests are on disk before the first call. force=True resubmits everything (the old manifest
    moves to a superseded_N folder, its batches still exist and were paid for). resume=True sends only the
    planned batches that have no batch id yet, after a failed submit of the same requests.
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise HarnessError(f"run name {name!r} must use only letters, digits, '.', '_' and '-'")
    if isinstance(cap_usd, bool) or not isinstance(cap_usd, (int, float)) or not math.isfinite(cap_usd) or cap_usd <= 0:
        raise HarnessError(f"cap_usd must be a positive number, got {cap_usd!r}")
    if force and resume:
        raise HarnessError("force and resume cannot be combined")
    keys = _check_requests(requests)
    models = [key.model for key in keys]
    estimate = estimate_cost(models, est_tokens_in, est_tokens_out)
    if estimate > cap_usd:
        raise CapExceeded(
            f"estimated cost ${estimate:.2f} for {len(requests)} requests is above the cap ${cap_usd:.2f}; "
            "nothing was sent"
        )
    worst = sum(
        (est_tokens_in * _price(r["params"]["model"])["input"]
         + r["params"]["max_tokens"] * _price(r["params"]["model"])["output"]) / 1e6 * BATCH_DISCOUNT
        for r in requests
    )
    plan = _plan(requests, max_requests, max_bytes)
    planned = [
        {"index": index, "model": model, "n_requests": len(chunk),
         "custom_ids_sha256": _ids_sha256(r["custom_id"] for r in chunk), "batch_id": None}
        for index, (model, chunk) in enumerate(plan)
    ]

    out_dir = Path(run_dir).expanduser() / name
    manifest_path = out_dir / "manifest.json"
    requests_path = out_dir / "requests.jsonl"
    kinds = sorted({key.kind for key in keys})
    if resume:
        if not manifest_path.exists():
            raise HarnessError(f"nothing to resume: {manifest_path} does not exist")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        old = [(b["model"], b["n_requests"], b["custom_ids_sha256"]) for b in manifest["batches"]]
        if old != [(b["model"], b["n_requests"], b["custom_ids_sha256"]) for b in planned]:
            raise HarnessError("cannot resume: the requests differ from the ones in the manifest")
        if all(b["batch_id"] for b in manifest["batches"]):
            raise ManifestExists(f"nothing to resume: every batch in {manifest_path} already has an id")
    else:
        if manifest_path.exists():
            if not force:
                raise ManifestExists(
                    f"{manifest_path} already exists, so this run was already submitted (or a submit failed "
                    "part-way: read its state). Nothing was sent."
                )
            n = 1
            while (out_dir / f"superseded_{n}").exists():
                n += 1
            old_dir = out_dir / f"superseded_{n}"
            old_dir.mkdir()
            os.replace(manifest_path, old_dir / "manifest.json")
            if requests_path.exists():
                os.replace(requests_path, old_dir / "requests.jsonl")
        out_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        tmp = requests_path.with_name(requests_path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            for index, (_, chunk) in enumerate(plan):
                for request in chunk:
                    line = json.dumps({"batch_index": index, **request}, sort_keys=True) + "\n"
                    digest.update(line.encode("utf-8"))
                    handle.write(line)
        os.replace(tmp, requests_path)
        manifest = {
            "name": name,
            "state": "submitting",
            "created_at": _now(),
            "api": "message_batches",
            "sdk_version": getattr(anthropic, "__version__", None),
            "kinds": kinds,
            "prompt_version": {
                kind: (prompts.PROMPT_VERSION if kind == "main" else prompts.PROBE_VERSION) for kind in kinds
            },
            "prompt_sha256": {kind: prompts.template_sha256(kind) for kind in kinds},
            "effort": _efforts(requests),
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
                    model: estimate_cost([model] * count, est_tokens_in, est_tokens_out)
                    for model, count in Counter(models).items()
                },
                "worst_case_usd_if_every_answer_hits_max_tokens": worst,
            },
            "prices_usd_per_mtok": {model: PRICES[model] for model in dict.fromkeys(models)},
            "batch_discount": BATCH_DISCOUNT,
            "requests_file": requests_path.name,
            "requests_sha256": digest.hexdigest(),
            "superseded": sorted(p.name for p in out_dir.glob("superseded_*")),
            "batches": planned,
            "error": None,
        }
    manifest["state"] = "submitting"
    manifest["error"] = None
    _write_json(manifest_path, manifest)

    # No automatic retry on create: the SDK sends no idempotency key here, so a retry after a lost reply
    # could create (and bill) the same batch twice.
    sender = client.with_options(max_retries=0)
    for entry, (_, chunk) in zip(manifest["batches"], plan, strict=True):
        if entry["batch_id"]:
            continue
        failure = None
        try:
            batch = sender.messages.batches.create(requests=chunk)
        except Exception as exc:
            failure = _safe(exc, client)
        if failure is not None:
            manifest["state"] = "failed"
            manifest["error"] = {
                "batch_index": entry["index"],
                "at": _now(),
                "message": failure,
                "note": "If this was a timeout or connection error the batch may still exist on the server: "
                        "check the console before using resume, or it may be paid for twice.",
            }
            _write_json(manifest_path, manifest)
            done = sum(1 for b in manifest["batches"] if b["batch_id"])
            raise HarnessError(
                f"batch {entry['index'] + 1} of {len(plan)} failed ({failure}); {done} batch(es) were created "
                f"and are recorded in {manifest_path}"
            )
        entry["batch_id"] = _field(batch, "id")
        entry["created_at"] = _iso(_field(batch, "created_at"))
        entry["expires_at"] = _iso(_field(batch, "expires_at"))
        entry["processing_status"] = _field(batch, "processing_status")
        _write_json(manifest_path, manifest)
    manifest["state"] = "submitted"
    manifest["submitted_at"] = _now()
    _write_json(manifest_path, manifest)
    return manifest


# ------------------------------------------------------------------------------------ status, collect


def load_manifest(manifest: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Accept the manifest itself, its path, or the run folder that holds it."""
    if isinstance(manifest, Mapping):
        return dict(manifest)
    path = Path(manifest).expanduser()
    if path.is_dir():
        path = path / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def status(client: Any, manifest: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Ask the API where each batch stands. One call per batch; this function does not wait or poll."""
    info = load_manifest(manifest)
    rows: list[dict[str, Any]] = []
    totals: Counter[str] = Counter()
    for entry in info["batches"]:
        row: dict[str, Any] = {
            "index": entry["index"], "model": entry["model"], "n_requests": entry["n_requests"],
            "batch_id": entry["batch_id"],
        }
        if not entry["batch_id"]:
            row["processing_status"] = "not_submitted"
            rows.append(row)
            continue
        failure = None
        try:
            batch = client.messages.batches.retrieve(entry["batch_id"])
        except Exception as exc:
            failure = _safe(exc, client)
        if failure is not None:
            raise HarnessError(f"could not retrieve batch {entry['batch_id']}: {failure}")
        counts = _field(batch, "request_counts")
        row["processing_status"] = _field(batch, "processing_status")
        row["request_counts"] = {
            name: _field(counts, name) for name in ("processing", "succeeded", "errored", "canceled", "expired")
        }
        row["created_at"] = _iso(_field(batch, "created_at"))
        row["ended_at"] = _iso(_field(batch, "ended_at"))
        row["expires_at"] = _iso(_field(batch, "expires_at"))
        row["has_results"] = _field(batch, "results_url") is not None
        for name, value in row["request_counts"].items():
            totals[name] += value if isinstance(value, int) else 0
        rows.append(row)
    return {
        "name": info.get("name"),
        "state": info.get("state"),
        "all_ended": bool(rows) and all(row["processing_status"] == "ended" for row in rows),
        "request_counts": {name: totals[name] for name in ("processing", "succeeded", "errored", "canceled", "expired")},
        "batches": rows,
    }


def _usage_record(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    details = _field(usage, "output_tokens_details")
    return {
        "input_tokens": _field(usage, "input_tokens"),
        "output_tokens": _field(usage, "output_tokens"),
        "cache_creation_input_tokens": _field(usage, "cache_creation_input_tokens"),
        "cache_read_input_tokens": _field(usage, "cache_read_input_tokens"),
        "thinking_tokens": _field(details, "thinking_tokens"),
        "service_tier": _field(usage, "service_tier"),
        "inference_geo": _field(usage, "inference_geo"),
    }


def _blank_record(custom_id: str | None, model: str | None, batch_id: str | None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "custom_id": custom_id, "item_id": None, "model": model, "replicate": None, "kind": None,
        "batch_id": batch_id, "result_type": None, "response_model": None, "message_id": None,
        "stop_reason": None, "stop_details": None, "usage": None, "thinking_tokens": None, "cost_usd": None,
        "text": None, "content_types": [], "refused": False, "truncated": False, "error_type": None,
        "error_message": None, "problems": [],
    }
    if custom_id is not None:
        try:
            key = parse_custom_id(custom_id)
        except ValueError:
            record["problems"].append("custom_id was not made by this harness")
        else:
            record.update(item_id=key.item_id, model=key.model, replicate=key.replicate, kind=key.kind)
    return record


def _fill_from_message(record: dict[str, Any], message: Any, batch: bool) -> None:
    """Copy what the model returned. Only text blocks count as the answer; thinking is never parsed."""
    problems: list[str] = record["problems"]
    record["response_model"] = _field(message, "model")
    record["message_id"] = _field(message, "id")
    record["stop_reason"] = _field(message, "stop_reason")
    record["refused"] = record["stop_reason"] == "refusal"
    record["truncated"] = record["stop_reason"] in TRUNCATED_STOPS
    details = _field(message, "stop_details")
    if details is not None:
        record["stop_details"] = {
            name: _field(details, name) for name in ("type", "category", "explanation")
        }
    content = _field(message, "content")
    if not isinstance(content, list):
        content = []
        problems.append("message has no content list")
    record["content_types"] = [str(_field(block, "type")) for block in content]
    parts = [_field(block, "text") for block in content if _field(block, "type") == "text"]
    record["text"] = "".join(part for part in parts if isinstance(part, str))
    usage = _field(message, "usage")
    record["usage"] = _usage_record(usage)
    if record["usage"] is not None:
        record["thinking_tokens"] = record["usage"]["thinking_tokens"]
    model = record["model"]
    response_model = record["response_model"]
    if isinstance(response_model, str) and isinstance(model, str) and not response_model.startswith(model):
        problems.append(f"answered by {response_model}, not the requested {model}")
    try:
        record["cost_usd"] = cost(model, usage, batch=batch)
    except (KeyError, ValueError, TypeError) as exc:
        problems.append(f"cost not computed: {exc}")
    tier = _field(usage, "service_tier")
    if batch and tier is not None and tier != "batch":
        problems.append(f"usage.service_tier is {tier!r}, so the batch price may not apply")
    geo = _field(usage, "inference_geo")
    if geo not in (None, "global", "not_available"):
        problems.append(f"usage.inference_geo is {geo!r}; a regional price multiplier may apply")


def _record_from_result(line: Any, batch_id: str) -> dict[str, Any]:
    """One output line for one result. Anything unexpected is noted in `problems`, never dropped."""
    custom_id = _field(line, "custom_id")
    record = _blank_record(custom_id if isinstance(custom_id, str) else None, None, batch_id)
    result = _field(line, "result")
    result_type = _field(result, "type")
    record["result_type"] = result_type
    if result_type not in RESULT_TYPES:
        record["problems"].append(f"unknown result type {result_type!r}")
    if result_type == "succeeded":
        _fill_from_message(record, _field(result, "message"), batch=True)
    elif result_type == "errored":
        error = _field(_field(result, "error"), "error")
        record["error_type"] = _field(error, "type")
        record["error_message"] = _field(error, "message")
    if result_type in ("errored", "canceled", "expired"):
        record["cost_usd"] = 0.0        # the batch guide: these are not billed
    return record


def _totals(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_records": 0, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0, "other": 0,
        "refused": 0, "truncated": 0, "empty_text": 0, "answered": 0, "cost_unknown": 0,
        "with_problems": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0,
        "cost_usd": 0.0, "cost_usd_refused": 0.0,
    }
    stops: Counter[str] = Counter()
    errors: Counter[str] = Counter()
    for record in records:
        out["n_records"] += 1
        result_type = record.get("result_type")
        out[result_type if result_type in RESULT_TYPES else "other"] += 1
        out["with_problems"] += bool(record.get("problems"))
        if result_type == "errored":
            errors[str(record.get("error_type"))] += 1
        if result_type != "succeeded":
            continue
        stops[str(record.get("stop_reason"))] += 1
        out["refused"] += bool(record.get("refused"))
        out["truncated"] += bool(record.get("truncated"))
        empty = not (record.get("text") or "").strip()
        out["empty_text"] += empty and not record.get("refused")
        out["answered"] += record.get("stop_reason") == "end_turn" and not empty
        usage = record.get("usage") or {}
        for name in ("input_tokens", "output_tokens", "thinking_tokens"):
            out[name] += usage.get(name) if isinstance(usage.get(name), int) else 0
        if record.get("cost_usd") is None:
            out["cost_unknown"] += 1
        else:
            out["cost_usd"] += record["cost_usd"]
            if record.get("refused"):
                out["cost_usd_refused"] += record["cost_usd"]
    out["stop_reasons"] = dict(sorted(stops.items()))
    out["error_types"] = dict(sorted(errors.items()))
    return out


def collect(client: Any, manifest: Mapping[str, Any] | str | Path, out_path: str | Path) -> dict[str, Any]:
    """Download the results of every ended batch into one JSONL file and return the totals.

    Safe to run again at any time: lines already in out_path are kept, a result fetched again replaces its
    own line, and the file is rewritten sorted by custom_id through a temporary file, so two runs over the
    same results give byte-identical files. Totals describe the whole file. `cost_usd` is computed from the
    reported usage; refusals in some categories are not billed, so `cost_usd_refused` is the part of the
    total that the invoice may not contain.
    """
    info = load_manifest(manifest)
    out = Path(out_path).expanduser()
    records: dict[str, dict[str, Any]] = {}
    if out.exists():
        with out.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    records[record["custom_id"]] = record
    n_before = len(records)
    pending: list[str] = []
    failed: list[dict[str, str]] = []
    odd: list[str] = []
    n_expected = 0
    n_fetched = 0
    for entry in info["batches"]:
        batch_id = entry["batch_id"]
        if not batch_id:
            pending.append(f"batch index {entry['index']} (never submitted)")
            continue
        try:
            batch = client.messages.batches.retrieve(batch_id)
            if _field(batch, "processing_status") != "ended":
                pending.append(batch_id)
                continue
            fetched: dict[str, dict[str, Any]] = {}
            for line in client.messages.batches.results(batch_id):
                record = _record_from_result(line, batch_id)
                custom_id = record["custom_id"]
                if custom_id is None:
                    custom_id = f"missing-custom-id-{batch_id}-{len(fetched)}"
                    record["custom_id"] = custom_id
                    record["problems"].append("result line had no custom_id")
                if custom_id in fetched:
                    odd.append(f"{batch_id}: custom_id {custom_id} returned twice, last one kept")
                fetched[custom_id] = record
        except Exception as exc:
            # A batch that cannot be read (results older than 29 days, a network failure) must not hide
            # the others, and must not leave a half-read batch in the file.
            failed.append({"batch_id": batch_id, "error": _safe(exc, client)})
            continue
        n_expected += entry["n_requests"]
        n_fetched += len(fetched)
        if len(fetched) != entry["n_requests"]:
            odd.append(f"{batch_id}: {len(fetched)} results for {entry['n_requests']} requests")
        records.update(fetched)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for custom_id in sorted(records):
            handle.write(json.dumps(records[custom_id], sort_keys=True) + "\n")
    os.replace(tmp, out)
    totals = _totals(records.values())
    totals.update(
        name=info.get("name"),
        out_path=str(out),
        n_requests_in_manifest=info.get("n_requests"),
        n_missing_from_file=(info["n_requests"] - len(records)) if isinstance(info.get("n_requests"), int) else None,
        n_new_records=len(records) - n_before,
        n_expected_from_ended_batches=n_expected,
        n_fetched=n_fetched,
        batches_pending=pending,
        batches_failed=failed,
        anomalies=odd,
        complete=not pending and not failed and not odd and len(records) == info.get("n_requests"),
    )
    return totals


# --------------------------------------------------------------------------------------------- live


def live(client: Any, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    """One direct call at the standard price, for a pilot of the exact request shape the batch will use.

    Streaming is used because a long thinking answer can outlast the HTTP timeout of a plain call; the SDK
    helper assembles the final message. The record has the same fields as a collected batch line.
    """
    params = _message_params(model, prompt, max_tokens)
    failure = None
    try:
        with client.messages.stream(**params) as stream:
            message = stream.get_final_message()
    except Exception as exc:
        failure = _safe(exc, client)
    if failure is not None:
        raise HarnessError(f"live call to {model} failed: {failure}")
    record = _blank_record(None, model, None)
    record["result_type"] = "succeeded"
    _fill_from_message(record, message, batch=False)
    return record


# ---------------------------------------------------------------------------------------------- key


def make_client(key_file: str | Path) -> anthropic.Anthropic:
    """Build the client from a key file. Errors name the path and the reason, never the content.

    The key and the address are passed explicitly, so neither a credential nor ANTHROPIC_BASE_URL from the
    environment can change where the key goes. A key file that other users can read is refused, because
    the cluster home is shared.
    """
    path = Path(key_file).expanduser()
    text = None
    failure = None
    try:
        mode = path.stat().st_mode
        if not stat.S_ISREG(mode):
            failure = "is not a regular file"
        elif mode & 0o077:
            failure = f"is readable by group or others; run: chmod 600 {path}"
        else:
            text = path.read_text(encoding="utf-8")
    except Exception as exc:
        # Only the error type: some decode errors print the bytes they choked on.
        failure = f"cannot be read ({type(exc).__name__})"
    if failure is None and (not text or len(text.split()) != 1):
        failure = "must contain exactly one key and nothing else"
    if failure is not None:
        raise HarnessError(f"key file {path} {failure}")
    client = None
    try:
        client = anthropic.Anthropic(api_key=text.strip(), base_url=API_BASE_URL)
    except Exception as exc:
        failure = type(exc).__name__
    if client is None:
        raise HarnessError(f"could not build the client ({failure})")
    return client
