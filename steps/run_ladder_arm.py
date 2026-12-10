#!/usr/bin/env python
"""Arm G, the retrieval ladder: one open-weight chat model, the yes/no read-out, eight conditions.

  run_ladder_arm.py --model <repo or tag> --items <items_public.csv> --only-split <ids.csv>
                    --contexts <retrieval_v2/contexts.jsonl> --wt-items <items_wildtype.csv> --out-dir <dir>
                    [--conditions none,rag@0.50,...] [--dtype float32] [--device cuda]

Writes one ladder_<tag>_<label>.jsonl per condition with a manifest; files resume, a different set-up is
refused. Inputs are public sequences only (--only-split is read for item_id alone); no label is opened."""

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

from foldrecall import ladder
from foldrecall import openmodels as om


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="repo id or tag of a chat model in the registry")
    parser.add_argument("--items", required=True, help="the PUBLIC item file (item_id, seq, length)")
    parser.add_argument("--only-split", required=True, help="CSV with an item_id column: the items to run")
    parser.add_argument("--contexts", required=True, help="contexts.jsonl written by run_retrieval.py")
    parser.add_argument(
        "--wt-items", required=True, help="the arm-W item file (item_id, seq, length, wt_seq)"
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--conditions", default=",".join(ladder.CONDITIONS), help=f"comma-separated, from {ladder.CONDITIONS}"
    )
    parser.add_argument("--dtype", choices=sorted(om.DTYPE_BYTES), default=om.SCORE_DTYPE)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args: argparse.Namespace) -> int:
    spec = om.resolve(args.model)
    if spec.kind != "chat":
        raise ladder.LadderError(f"{spec.repo} is a base model; the ladder asks chat models only")
    conditions = [name.strip() for name in args.conditions.split(",") if name.strip()]
    for condition in conditions:
        ladder.parse_condition(condition)
    if not conditions or len(set(conditions)) != len(conditions):
        raise ladder.LadderError("--conditions is empty or repeats a condition")
    # Everything that can be refused without the GPU is built before the weights are loaded: every prompt.
    items = om.select_items(om.read_public_items(args.items), om.read_ids(args.only_split))
    contexts = ladder.read_contexts(args.contexts)
    wild = ladder.read_wildtypes(args.wt_items)
    prompts = {condition: ladder.entries(items, condition, contexts, wild) for condition in conditions}
    retriever = next(iter(contexts.values()))["retriever"]
    inputs = {
        "items_sha256": file_sha256(args.items),
        "only_split_sha256": file_sha256(args.only_split),
        "contexts_sha256": file_sha256(args.contexts),
        "wt_items_sha256": file_sha256(args.wt_items),
        "retriever": retriever,
    }
    print(
        f"{now()} {spec.repo} ({spec.tag}): {len(items)} items x {len(conditions)} conditions, contexts from "
        f"the {retriever!r} retriever; loading in {args.dtype}",
        flush=True,
    )

    started = time.time()
    model, tokenizer, meta = om.load_model(spec, args.device, args.dtype)
    sets = om.answer_token_sets(tokenizer)
    print(
        f"{now()} loaded revision {meta['revision']} in {time.time() - started:.0f} s on {meta['gpu']}; "
        f"context {ladder.context_limit(model)} tokens",
        flush=True,
    )
    out_dir = Path(args.out_dir)
    results = []
    for condition in conditions:
        out = out_dir / f"ladder_{spec.tag}_{ladder.condition_label(condition)}.jsonl"
        settings = {
            "condition": condition,
            "form": ladder.FORM,
            "batch_size": 1,
            "thinking": "off" if spec.thinking_switch else "no switch",
            "template_sha256": ladder.template_sha256(condition),
            **inputs,
        }
        identity = om.run_identity(meta, ladder.READOUT, 0, 1, settings)
        identity["fingerprints"].update(ladder.fingerprints())
        identity["code_sha256"]["ladder.py"] = om.code_sha256(ladder.__file__)
        manifest = om.open_manifest(out, identity)
        session = {
            "started": now(),
            "host": socket.gethostname(),
            "python": platform.python_version(),
            "argv": list(sys.argv[1:]),
            "script_sha256": file_sha256(__file__),
            "model_meta": meta,
            "answer_token_sets": sets,
            "finished": None,
        }
        manifest["sessions"].append(session)
        om.save_manifest(out, manifest)
        condition_started = time.time()
        summary = ladder.run_condition(
            model,
            tokenizer,
            spec,
            meta["revision"],
            condition,
            prompts[condition],
            out,
            sets,
            log=lambda line: print(f"{now()} {line}", flush=True),
        )
        session.update(summary, finished=now(), seconds=round(time.time() - condition_started, 1))
        om.save_manifest(out, manifest)
        results.append({"out": str(out), **summary})
    print(json.dumps(results, indent=1))
    flagged = sum(result["n_with_problems"] for result in results)
    if flagged:
        print(f"NOTE: {flagged} new records carry a problem note (see their 'problems')")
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
