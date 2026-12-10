"""Arm W (wild type and substitution given): make the item file, build, submit, check and collect.

  run_wildtype_arm.py items   --private items_private.csv --out items_wildtype.csv
  run_wildtype_arm.py build   --items items_wildtype.csv --out requests_preview.jsonl [options]
  run_wildtype_arm.py submit  --items items_wildtype.csv --name NAME --run-dir DIR --cap-usd X [--yes]
  run_wildtype_arm.py status  --manifest DIR/NAME
  run_wildtype_arm.py collect --manifest DIR/NAME [--out responses.jsonl]

Nothing is sent without --yes and --cap-usd; `items` is the only step that opens the private item table.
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

from foldrecall import llm, wildtype

DEFAULT_KEY_FILE = "~/.config/fold-recall/anthropic_key"
MAX_TOKENS = 16000  # PROTOCOL.md section 3: the same for every request
CHARS_PER_TOKEN = 2.5  # deliberately low, so the input estimate errs high; the real count needs an API call


class UsageError(Exception):
    """A problem with the inputs, reported as one line instead of a traceback."""


def cmd_items(args: argparse.Namespace) -> int:
    with open(args.private, newline="", encoding="utf-8") as handle:
        rows = wildtype.arm_items(csv.DictReader(handle), split=args.split)
    wildtype.write_items(rows, args.out)
    lengths = sorted(row["length"] for row in rows)
    print(
        f"wrote {len(rows)} variants of split {args.split!r} to {args.out} "
        f"(columns {list(wildtype.ARM_COLUMNS)}; lengths {lengths[0]} to {lengths[-1]})"
    )
    return 0


def build_requests(args: argparse.Namespace) -> tuple[list[dict], int]:
    """The requests in a fixed order (model, item), and the length of the longest prompt."""
    models = [model.strip() for model in args.models.split(",") if model.strip()]
    unknown = [model for model in models if model not in llm.PRICES]
    if not models or unknown or len(set(models)) != len(models):
        raise UsageError(f"--models must be distinct names from {sorted(llm.PRICES)}; got {args.models!r}")
    if args.replicate < 0 or args.max_tokens < 1:
        raise UsageError("--replicate must be 0 or more and --max-tokens at least 1")
    items = wildtype.read_items(args.items)
    if args.limit is not None:
        if args.limit < 1:
            raise UsageError("--limit must be at least 1")
        items = items[: args.limit]
    requests = [
        wildtype.build_request(
            item_id, seq, wt_seq, model, args.replicate, args.max_tokens, effort=args.effort
        )
        for model in models
        for item_id, seq, wt_seq in items
    ]
    longest = max(len(request["params"]["messages"][0]["content"]) for request in requests)
    return requests, longest


def estimates(args: argparse.Namespace, longest: int) -> tuple[float, float, str]:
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
        est_out = float(args.max_tokens)
        notes.append("output = max_tokens (upper bound)")
    return est_in, est_out, "; ".join(notes) or "both given on the command line"


def describe(requests: list[dict], est_in: float, est_out: float, note: str) -> float:
    """Print what would be sent and what it is estimated to cost. Returns the estimated total."""
    keys = [wildtype.parse_custom_id(request["custom_id"]) for request in requests]
    counts = Counter(key.model for key in keys)
    efforts = sorted({request["params"]["output_config"]["effort"] for request in requests})
    print(
        f"requests: {len(requests)} | items: {len({key.item_id for key in keys})} | "
        f"replicates: {sorted({key.replicate for key in keys})} | kind: {wildtype.KIND} | effort: {efforts}"
    )
    print(f"prompt {wildtype.WILDTYPE_PROMPT_VERSION} sha256 {wildtype.template_sha256()[:16]}")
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
    requests, longest = build_requests(args)
    est_in, est_out, note = estimates(args, longest)
    describe(requests, est_in, est_out, note)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for request in requests:
            handle.write(json.dumps(request, sort_keys=True) + "\n")
    print(f"wrote {len(requests)} requests to {out} (preview only; nothing was sent)")
    return 0


def cmd_submit(args: argparse.Namespace) -> int:
    requests, longest = build_requests(args)
    est_in, est_out, note = estimates(args, longest)
    total = describe(requests, est_in, est_out, note)
    print(f"cap: ${args.cap_usd:.2f} | run: {Path(args.run_dir).expanduser() / args.name}")
    if total > args.cap_usd:
        print("REFUSED: the estimate is above the cap; nothing was sent")
        return 2
    if not args.yes:
        print("DRY RUN: nothing was sent and the key was not read. Add --yes to submit.")
        return 0
    client = llm.make_client(args.key_file)
    manifest = wildtype.submit(client, requests, args.name, args.run_dir, args.cap_usd, est_in, est_out)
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
    totals = wildtype.collect(llm.make_client(args.key_file), manifest, out)
    print(json.dumps(totals, indent=2))
    return 0 if totals["complete"] else 3


def _add_request_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--items", required=True, help="the arm file (columns item_id, seq, length, wt_seq)")
    parser.add_argument("--models", default=",".join(llm.PRICES), help="comma-separated model names")
    parser.add_argument("--replicate", type=int, default=1, help="replicate number in the record ids")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument(
        "--effort",
        choices=llm.EFFORTS,
        default=wildtype.EFFORT,
        help="output_config.effort for every request (the arm is registered at low)",
    )
    parser.add_argument("--limit", type=int, help="only the first N items of the file (a trial)")
    parser.add_argument("--est-tokens-in", type=float, help="input tokens per request for the estimate")
    parser.add_argument("--est-tokens-out", type=float, help="output tokens per request for the estimate")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    items = sub.add_parser("items", help="write the arm file from the private item table; no API")
    items.add_argument("--private", required=True, help="items_private.csv")
    items.add_argument("--out", required=True, help="where to write the arm file")
    items.add_argument("--split", default="test")
    items.set_defaults(run=cmd_items)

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
