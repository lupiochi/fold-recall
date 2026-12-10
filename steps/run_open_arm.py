#!/usr/bin/env python
"""Run one read-out of one open-weight model over items of the public item file.

  run_open_arm.py --model <repo or tag> --readout V|Y|S|M --items <items_public.csv> --out <jsonl>
                  [--only-split ids.csv] [--max-items N] [--seed 0] [--replicate 1]

Read-outs (src/foldrecall/openmodels.py): V registered prompt answered in text, Y log p(Yes) - log p(No), S
sequence log-likelihood, M memorisation probe (wild types and shuffles only; their ids go in --only-split).
Only the public item file is read, so no label can reach a prompt. Resumable: items already in --out are
skipped."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import socket
import sys
import time
from pathlib import Path

from foldrecall import openmodels as om


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="repo id or tag of a model in the registry")
    parser.add_argument("--readout", required=True, choices=om.READOUTS)
    parser.add_argument("--items", required=True, help="the PUBLIC item file (item_id, seq, length)")
    parser.add_argument("--only-split", help="CSV with an item_id column: run only these items")
    parser.add_argument("--max-items", type=int, help="run at most this many items (in file order)")
    parser.add_argument("--out", required=True, help="output JSONL, one line per item; appended to on resume")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replicate", type=int, default=1, help="replicate number of the verbal read-out")
    parser.add_argument("--batch-size", type=int, help=f"default per read-out: {om.DEFAULT_BATCH}")
    parser.add_argument("--max-new-tokens", type=int, default=om.MAX_NEW_TOKENS, help="verbal read-out only")
    parser.add_argument(
        "--sampling",
        choices=("generation_config", "card"),
        default="generation_config",
        help="verbal read-out: decode with the model's own generation_config (default), or "
        "with the model card's advice for answers without thinking where it differs",
    )
    parser.add_argument(
        "--y-form",
        choices=("auto", "plain"),
        default="auto",
        help="yes/no read-out: auto = chat template for chat models and plain text for base "
        "models; plain = plain text also for a chat model",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", *sorted(om.DTYPE_BYTES)),
        default="auto",
        help="weights and arithmetic: auto = float32 for Y, S and M (scores) and bfloat16 for V (text)",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args: argparse.Namespace) -> int:
    spec = om.resolve(args.model)
    readout = args.readout
    # Everything that can be refused without the GPU is checked before the weights are loaded.
    if readout == "V" and spec.kind != "chat":
        raise om.OpenArmError(f"{spec.repo} is a base model; the verbal read-out is for chat models only")
    if readout == "M" and not args.only_split:
        raise om.OpenArmError(
            "the memorisation probe is for wild types and shuffles only; this script reads "
            "no labels, so give their ids with --only-split"
        )
    if args.replicate < 0 or (readout != "V" and args.replicate != 1):
        raise om.OpenArmError("--replicate must be >= 0, and only the verbal read-out has replicates")
    if args.batch_size is not None and args.batch_size < 1:
        raise om.OpenArmError("--batch-size must be at least 1")
    if args.max_new_tokens < 1:
        raise om.OpenArmError("--max-new-tokens must be at least 1")
    overrides: dict[str, object] = {}
    if readout == "V" and args.sampling == "card":
        overrides = dict(spec.card_nothink_sampling)
        if not overrides:
            raise om.OpenArmError(
                f"the card of {spec.repo} gives no separate sampling advice; use --sampling generation_config"
            )
    only = om.read_ids(args.only_split) if args.only_split else None
    items = om.select_items(om.read_public_items(args.items), only, args.max_items)
    batch_size = args.batch_size or om.DEFAULT_BATCH[readout]
    yn_form = ("chat" if spec.kind == "chat" else "plain") if args.y_form == "auto" else args.y_form
    dtype = om.default_dtype(readout) if args.dtype == "auto" else args.dtype

    print(
        f"{now()} loading {spec.repo} ({spec.tag}) in {dtype}, read-out {readout}, {len(items)} items",
        flush=True,
    )
    started = time.time()
    model, tokenizer, meta = om.load_model(spec, args.device, dtype)
    print(
        f"{now()} loaded revision {meta['revision']} in {time.time() - started:.0f} s: "
        f"{meta['n_params_model'] / 1e9:.3f} B parameters, {meta['dtype']} on {meta['gpu']}, "
        f"transformers {meta['transformers']}, torch {meta['torch']}",
        flush=True,
    )

    if readout == "V":
        settings: dict[str, object] = om.generation_settings(model, overrides, args.max_new_tokens)
        settings.update(sampling=args.sampling, thinking="off" if spec.thinking_switch else "no switch")
    elif readout == "Y":
        settings = {"yn_form": yn_form, "thinking": "off" if spec.thinking_switch else "no switch"}
    else:
        settings = {}
    settings["batch_size"] = batch_size
    identity = om.run_identity(meta, readout, args.seed, args.replicate, settings)
    manifest = om.open_manifest(args.out, identity)
    session = {
        "started": now(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "argv": list(sys.argv[1:]),
        "items_file": str(args.items),
        "items_sha256": file_sha256(args.items),
        "only_split": args.only_split,
        "max_items": args.max_items,
        "n_items_selected": len(items),
        "script_sha256": file_sha256(__file__),
        "model_meta": meta,
        "finished": None,
    }
    manifest["sessions"].append(session)
    om.save_manifest(args.out, manifest)  # before the first record: records never lack a manifest

    summary = om.run_readout(
        model,
        tokenizer,
        spec,
        meta["revision"],
        readout,
        items,
        args.out,
        seed=args.seed,
        replicate=args.replicate,
        batch_size=batch_size,
        max_new_tokens=args.max_new_tokens,
        overrides=overrides,
        yn_form=yn_form,
        log=lambda line: print(f"{now()} {line}", flush=True),
    )
    session.update(summary, finished=now(), seconds=round(time.time() - started, 1))
    om.save_manifest(args.out, manifest)
    shown = {name: value for name, value in summary.items() if name != "answer_token_sets"}
    print(json.dumps({"out": str(args.out), "manifest": str(om.manifest_path(args.out)), **shown}, indent=2))
    if summary["n_with_problems"]:
        print(f"NOTE: {summary['n_with_problems']} new records carry a problem note (see their 'problems')")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except om.OpenArmError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
