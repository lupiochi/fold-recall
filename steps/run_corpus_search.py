"""Count the public item sequences in an infini-gram index, window by window. Resumable through the cache.

  run_corpus_search.py --items items_public.csv --out DIR [--ids split.csv] [--index v4_olmo-mix-1124_llama]
                       [--windows 12,16] [--forms ids] [--stride 1] [--max-requests N] [--limit K] [--yes]

Only the public item file (item_id, seq, length) is read; any other column is refused, so no label can reach
the service. Without --yes nothing is sent. Run one script at a time against one cache file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from foldrecall import corpus_search as cs

PUBLIC_COLUMNS = ("item_id", "seq", "length")


class UsageError(Exception):
    """A problem with the inputs, reported as one line."""


def read_public_items(path: str) -> list[tuple[str, str]]:
    """(item_id, seq) from the public item file. Any other column is refused: it may be the private file."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        if sorted(columns) != sorted(PUBLIC_COLUMNS):
            raise UsageError(f"{path} has columns {list(columns)}; expected exactly {list(PUBLIC_COLUMNS)}")
        rows = list(reader)
    items, seen = [], set()
    for number, row in enumerate(rows, start=2):
        item_id, seq = row["item_id"], row["seq"]
        if not item_id or item_id in seen or not seq or set(seq) - cs.AA20 or row["length"] != str(len(seq)):
            raise UsageError(f"{path} line {number}: bad or repeated item")
        seen.add(item_id)
        items.append((item_id, seq))
    return items


def read_ids(path: str) -> list[str]:
    """Item ids from a CSV with an item_id column (other columns are never read)."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "item_id" not in (reader.fieldnames or ()):
            raise UsageError(f"{path} has no item_id column")
        ids = [row["item_id"] for row in reader]
    if not ids or len(set(ids)) != len(ids):
        raise UsageError(f"{path} is empty or repeats an item_id")
    return ids


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def upper_bound(lengths: list[int], windows: list[int], forms: list[str], stride: int) -> int:
    """Requests if nothing were cached and no two ids windows shared a span: two per sequence plus windows."""
    per_form = sum(len(cs.letter_windows(n, w, stride)) for n in lengths for w in windows)
    return 2 * len(lengths) + per_form * len(forms)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--items", required=True, help="items_public.csv (item_id, seq, length)")
    parser.add_argument("--ids", help="CSV with an item_id column: only these items are searched")
    parser.add_argument("--index", default=cs.DEFAULT_INDEX)
    parser.add_argument("--windows", default="12,16", help="window widths in letters")
    parser.add_argument("--forms", default="ids", help=f"comma-separated, from {','.join(cs.FORMS)}")
    parser.add_argument("--stride", type=int, default=1, help="letters between window starts")
    parser.add_argument(
        "--margin", type=int, default=1, help="ids form: tokens left out at each end of the run"
    )
    parser.add_argument("--min-tokens", type=int, default=2, help="ids form: shortest span worth a request")
    parser.add_argument(
        "--rate",
        type=float,
        default=cs.DEFAULT_RATE,
        help=f"requests per second (default {cs.DEFAULT_RATE}, at most {cs.MAX_RATE})",
    )
    parser.add_argument("--max-requests", type=int, default=3000, help="hard cap on requests sent this run")
    parser.add_argument("--limit", type=int, help="only the first K selected items (a smoke run)")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--cache", help="JSONL cache (default: the output folder's parent/cache.jsonl)")
    parser.add_argument("--yes", action="store_true", help="really send; without it only the plan is printed")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        windows = [int(w) for w in args.windows.split(",") if w.strip()]
        forms = [f.strip() for f in args.forms.split(",") if f.strip()]
        if not windows or set(forms) - set(cs.FORMS) or not forms:
            raise UsageError(f"--windows must be integers and --forms a subset of {cs.FORMS}")
        items = read_public_items(args.items)
        if args.ids:
            wanted = read_ids(args.ids)
            known = dict(items)
            missing = [i for i in wanted if i not in known]
            if missing:
                raise UsageError(f"{len(missing)} ids are not in the item file, e.g. {missing[:3]}")
            items = [(i, known[i]) for i in wanted]
        if args.limit:
            items = items[: args.limit]
    except (UsageError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out = Path(args.out).expanduser()
    cache = Path(args.cache).expanduser() if args.cache else out.parent / "cache.jsonl"
    bound = upper_bound([len(s) for _, s in items], windows, forms, args.stride)
    print(
        f"{len(items)} items | index {args.index} | windows {windows} | forms {forms} | stride {args.stride}"
    )
    print(f"at most {bound} requests before the cache is consulted; cap {args.max_requests}; cache {cache}")
    if not args.yes:
        print("PLAN ONLY: nothing was sent. Add --yes to run.")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "script": "run_corpus_search.py",
        "api_url": cs.API_URL,
        "index": args.index,
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "finished": None,
        "status": "running",
        "parameters": {
            "windows": windows,
            "forms": forms,
            "stride": args.stride,
            "margin": args.margin,
            "min_tokens": args.min_tokens,
            "rate": args.rate,
            "max_requests": args.max_requests,
            "limit": args.limit,
            "user_agent": cs.USER_AGENT,
        },
        "items_file": os.path.abspath(args.items),
        "items_sha256": sha256_file(args.items),
        "ids_file": os.path.abspath(args.ids) if args.ids else None,
        "ids_sha256": sha256_file(args.ids) if args.ids else None,
        "module_sha256": sha256_file(cs.__file__),
        "cache": str(cache),
        "n_items": len(items),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    sequences, summary, status = [], [], "complete"
    with (
        cs.InfiniGramClient(cache, rate=args.rate, max_requests=args.max_requests) as client,
        (out / "windows.jsonl").open("w", encoding="utf-8") as handle,
    ):
        try:
            for number, (item_id, seq) in enumerate(items, start=1):
                found = cs.search_sequence(
                    client,
                    args.index,
                    seq,
                    windows=windows,
                    forms=forms,
                    stride=args.stride,
                    margin=args.margin,
                    min_tokens=args.min_tokens,
                )
                sequences.append(cs.sequence_record(item_id, found))
                for record in cs.window_records(item_id, found):
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                summary.extend({"id": item_id, **row} for row in cs.summarise(found.windows))
                print(
                    f"[{number}/{len(items)}] {item_id}: sent {client.requests_sent}, "
                    f"cached {client.cache_hits}",
                    flush=True,
                )
        except (cs.BudgetExceeded, cs.ServiceRefused) as exc:
            status = f"stopped: {type(exc).__name__}: {exc} (run again later to resume)"
            print(status)
        n_errors = sum(row["n_error"] for row in summary) + sum(
            (row["full_text_error"] is not None) + (row["full_newline_error"] is not None)
            for row in sequences
        )
        manifest.update(
            {
                "finished": datetime.now(UTC).isoformat(timespec="seconds"),
                "status": status,
                "requests_sent": client.requests_sent,
                "cache_hits": client.cache_hits,
                "errors": n_errors,
                "items_done": len(sequences),
            }
        )
    write_csv(out / "sequences.csv", sequences)
    write_csv(out / "summary.csv", summary)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"{status}; {manifest['requests_sent']} requests sent, {manifest['cache_hits']} from the cache, "
        f"{n_errors} errors; outputs in {out}"
    )
    return 0 if status == "complete" and n_errors == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
