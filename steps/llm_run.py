"""Build, submit, check and collect the model calls. Nothing is sent without --yes and --cap-usd.

Usage:
  llm_run.py build   --items items_public.csv --max-tokens N --out requests_preview.jsonl [options]
  llm_run.py submit  --items items_public.csv --max-tokens N --name NAME --run-dir DIR --cap-usd X [--yes]
  llm_run.py status  --manifest DIR/NAME/manifest.json
  llm_run.py collect --manifest DIR/NAME/manifest.json [--out responses.jsonl]
`build` and `submit` without --yes never read the key or contact the API. Only the public item file (item_id,
seq, length) is read, so no ground truth can reach a request.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

from foldrecall import llm

DEFAULT_KEY_FILE = "~/.config/fold-recall/anthropic_key"
PUBLIC_COLUMNS = ("item_id", "seq", "length")
AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
MASK = "X"  # accepted only with --allow-mask (the masking test items)
CHARS_PER_TOKEN = 2.5  # deliberately low, so the input estimate errs high; the real count needs an API call


class UsageError(Exception):
    """A problem with the inputs, reported as one line instead of a traceback."""


def read_items(path: str, allow: frozenset[str] = frozenset()) -> list[tuple[str, str]]:
    """(item_id, seq) from the public item file. Any other column is refused: it may be the private file. The letters
    of the 20 amino acids are accepted, and those in `allow` (empty unless --allow-mask)."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        if sorted(columns) != sorted(PUBLIC_COLUMNS):
            raise UsageError(
                f"{path} has columns {list(columns)}; expected exactly {list(PUBLIC_COLUMNS)} "
                "(is this the private item file?)"
            )
        rows = list(reader)
    items: list[tuple[str, str]] = []
    seen: set[str] = set()
    for number, row in enumerate(rows, start=2):
        item_id, seq, length = row["item_id"], row["seq"], row["length"]
        if not item_id or item_id in seen:
            raise UsageError(f"{path} line {number}: item_id {item_id!r} is empty or repeated")
        if not seq or set(seq) - AA20 - allow:
            raise UsageError(f"{path} line {number}: seq is empty or has letters outside the 20 amino acids")
        if length != str(len(seq)):
            raise UsageError(
                f"{path} line {number}: length {length!r} does not match the sequence ({len(seq)})"
            )
        seen.add(item_id)
        items.append((item_id, seq))
    if not items:
        raise UsageError(f"{path} has no items")
    return items


def read_ids(path: str) -> list[str]:
    """Item ids from a CSV with an item_id column (other columns are ignored and never used)."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "item_id" not in (reader.fieldnames or ()):
            raise UsageError(f"{path} has no item_id column")
        ids = [row["item_id"] for row in reader]
    if not ids or len(set(ids)) != len(ids):
        raise UsageError(f"{path} is empty or repeats an item_id")
    return ids


def parse_max_tokens(text: str, models: list[str]) -> dict[str, int]:
    """One number for all models, or model=number pairs (the protocol sets max_tokens per model)."""
    try:
        if "=" not in text:
            out = {model: int(text) for model in models}
        else:
            pairs = dict(part.split("=", 1) for part in text.split(","))
            out = {model.strip(): int(value) for model, value in pairs.items()}
    except ValueError:
        raise UsageError(f"--max-tokens {text!r} is neither a number nor model=number pairs") from None
    if sorted(out) != sorted(models):
        raise UsageError(f"--max-tokens must give a value for exactly these models: {models}")
    return out


def build_requests(args: argparse.Namespace) -> tuple[list[dict], dict[str, int], int]:
    """The requests in a fixed order (model, replicate, item), plus max_tokens and the longest prompt."""
    models = [model.strip() for model in args.models.split(",") if model.strip()]
    unknown = [model for model in models if model not in llm.PRICES]
    if not models or unknown or len(set(models)) != len(models):
        raise UsageError(f"--models must be distinct names from {sorted(llm.PRICES)}; got {args.models!r}")
    if args.replicates < 1 or args.first_replicate < 0:
        raise UsageError("--replicates must be at least 1 and --first-replicate at least 0")
    max_tokens = parse_max_tokens(args.max_tokens, models)
    items = read_items(args.items, frozenset({MASK}) if getattr(args, "allow_mask", False) else frozenset())
    if args.only_split:
        wanted = read_ids(args.only_split)
        known = {item_id for item_id, _ in items}
        missing = [item_id for item_id in wanted if item_id not in known]
        if missing:
            raise UsageError(
                f"{len(missing)} ids in {args.only_split} are not in {args.items}: {missing[:5]}"
            )
        keep = set(wanted)
        items = [(item_id, seq) for item_id, seq in items if item_id in keep]
    requests = [
        llm.build_request(
            item_id, seq, model, replicate, max_tokens[model], kind=args.kind, effort=args.effort
        )
        for model in models
        for replicate in range(args.first_replicate, args.first_replicate + args.replicates)
        for item_id, seq in items
    ]
    longest = max(len(request["params"]["messages"][0]["content"]) for request in requests)
    return requests, max_tokens, longest


def estimates(args: argparse.Namespace, max_tokens: dict[str, int], longest: int) -> tuple[float, float, str]:
    """Per-request token estimates. Defaults are upper bounds: every answer runs to max_tokens."""
    notes = []
    est_in = args.est_tokens_in
    if est_in is None:
        est_in = float(math.ceil(longest / CHARS_PER_TOKEN))
        notes.append(
            f"input = longest prompt ({longest} chars) / {CHARS_PER_TOKEN} (heuristic, not measured)"
        )
    est_out = args.est_tokens_out
    if est_out is None:
        est_out = float(max(max_tokens.values()))
        notes.append("output = max_tokens (upper bound)")
    return est_in, est_out, "; ".join(notes) or "both given on the command line"


def describe(requests: list[dict], est_in: float, est_out: float, note: str) -> float:
    """Print what would be sent and what it is estimated to cost. Returns the estimated total."""
    keys = [llm.parse_custom_id(request["custom_id"]) for request in requests]
    counts = Counter(key.model for key in keys)
    print(
        f"requests: {len(requests)} | items: {len({key.item_id for key in keys})} | "
        f"replicates: {sorted({key.replicate for key in keys})} | kind: {sorted({key.kind for key in keys})}"
    )
    print(f"estimated tokens per request: in {est_in:.0f}, out {est_out:.0f} ({note})")
    total = 0.0
    for model, count in counts.items():
        dollars = llm.estimate_cost([model] * count, est_in, est_out)
        total += dollars
        price = llm.PRICES[model]
        print(
            f"  {model}: {count} requests, ${price['input']:g}/${price['output']:g} per MTok in/out "
            f"before the 50% batch discount, estimated ${dollars:.2f}"
        )
    print(f"estimated batch cost: ${total:.2f}")
    return total


def cmd_build(args: argparse.Namespace) -> int:
    requests, max_tokens, longest = build_requests(args)
    est_in, est_out, note = estimates(args, max_tokens, longest)
    describe(requests, est_in, est_out, note)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for request in requests:
            handle.write(json.dumps(request, sort_keys=True) + "\n")
    print(f"wrote {len(requests)} requests to {out} (preview only; nothing was sent)")
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    requests, max_tokens, longest = build_requests(args)
    est_in, est_out, note = estimates(args, max_tokens, longest)
    total = describe(requests, est_in, est_out, note)
    print(f"cap: ${args.cap_usd:.2f} | run: {Path(args.run_dir).expanduser() / args.name}")
    if total > args.cap_usd:
        print("REFUSED: the estimate is above the cap; nothing was sent")
        return 2
    if not args.yes:
        print("DRY RUN: nothing was sent and the key was not read. Add --yes to submit.")
        return 0
    client = llm.make_client(args.key_file)
    manifest = llm.submit(
        client,
        requests,
        args.name,
        args.run_dir,
        args.cap_usd,
        est_in,
        est_out,
        force=args.force,
        resume=args.resume,
    )
    for entry in manifest["batches"]:
        print(f"batch {entry['index']}: {entry['batch_id']} {entry['model']} {entry['n_requests']} requests")
    print(f"submitted; manifest at {Path(args.run_dir).expanduser() / args.name / 'manifest.json'}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    print(json.dumps(llm.status(llm.make_client(args.key_file), args.manifest), indent=2))
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    manifest = Path(args.manifest).expanduser()
    if manifest.is_dir():
        manifest = manifest / "manifest.json"
    out = args.out or str(manifest.parent / "responses.jsonl")
    totals = llm.collect(llm.make_client(args.key_file), manifest, out)
    print(json.dumps(totals, indent=2))
    return 0 if totals["complete"] else 3


def _add_request_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--items", required=True, help="items_public.csv (columns item_id, seq, length)")
    parser.add_argument("--models", default=",".join(llm.PRICES), help="comma-separated model names")
    parser.add_argument("--replicates", type=int, default=1, help="calls per item and model")
    parser.add_argument("--first-replicate", type=int, default=1, help="number of the first replicate")
    parser.add_argument("--max-tokens", required=True, help="one number, or model=number,model=number")
    parser.add_argument("--kind", choices=sorted(llm.KIND_TAGS), default="main")
    parser.add_argument(
        "--effort",
        choices=llm.EFFORTS,
        default=llm.EFFORT,
        help="output_config.effort for every request (registered: high; arm L: low)",
    )
    parser.add_argument("--only-split", help="CSV with an item_id column: only these items are included")
    parser.add_argument(
        "--allow-mask",
        action="store_true",
        help="also accept the letter X (an unknown residue) in the sequences: the masking test's items",
    )
    parser.add_argument("--est-tokens-in", type=float, help="input tokens per request for the estimate")
    parser.add_argument("--est-tokens-out", type=float, help="output tokens per request for the estimate")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="write the requests to a file and print the estimate; no API")
    _add_request_args(build)
    build.add_argument("--out", required=True, help="where to write the request preview (JSONL)")
    build.set_defaults(run=cmd_build)

    submit = sub.add_parser("submit", help="submit the batches (a dry run unless --yes is given)")
    _add_request_args(submit)
    submit.add_argument("--name", required=True, help="run name; one folder and one manifest per name")
    submit.add_argument("--run-dir", default=os.environ.get("FOLDRECALL_RUNS"), help="parent folder of runs")
    submit.add_argument("--cap-usd", type=float, required=True, help="refuse if the estimate is above this")
    submit.add_argument("--yes", action="store_true", help="really submit; without it nothing is sent")
    submit.add_argument("--force", action="store_true", help="resubmit everything under an existing name")
    submit.add_argument(
        "--resume", action="store_true", help="send only the batches a failed submit left out"
    )
    submit.add_argument("--key-file", default=DEFAULT_KEY_FILE)
    submit.set_defaults(run=cmd_submit)

    status = sub.add_parser("status", help="ask the API where each batch stands (one call per batch)")
    status.add_argument("--manifest", required=True, help="manifest.json or the run folder")
    status.add_argument("--key-file", default=DEFAULT_KEY_FILE)
    status.set_defaults(run=cmd_status)

    collect = sub.add_parser("collect", help="download the results of ended batches into one JSONL file")
    collect.add_argument("--manifest", required=True, help="manifest.json or the run folder")
    collect.add_argument("--out", help="output JSONL (default: responses.jsonl beside the manifest)")
    collect.add_argument("--key-file", default=DEFAULT_KEY_FILE)
    collect.set_defaults(run=cmd_collect)

    args = parser.parse_args(argv)
    if args.command == "submit" and not args.run_dir:
        parser.error("--run-dir is required (or set FOLDRECALL_RUNS)")
    try:
        return args.run(args)
    except (UsageError, llm.HarnessError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
