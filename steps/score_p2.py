"""Part 2: score a trained arm with arm O's read-out, in float32, on the registered items (PROTOCOL.md, 9 Dec 01:10).

    python scripts/score_p2.py --arm F1 --adapter-dir <runs/p2/F1/adapter_epoch3> --out-dir <runs/p2/F1/scores> \
        --items <items_public.csv> --test-ids <test_ids.csv> --masked-items <items_mask_public.csv>

The adapter is merged into the float32 OLMo-2 weights and the unchanged arm O functions do the rest: the plain-text
yes/no question, log p(Yes) - log p(No), one prompt per forward pass. Two output files, in arm O's record format:

  Y_<arm>.jsonl       the 600 test items (400 variants, 100 wild types, 100 shuffles)
  Ymask_<arm>.jsonl   the masked variants of scripts/build_p2_mask_items.py
  Yshuf_<arm>.jsonl   the residue-shuffled variants of scripts/build_p2_shuffle_items.py (the composition control,
                      PROTOCOL.md 9 Dec 09:42)

`--arm base` scores the UNTRAINED model on the masked and/or shuffled items (no adapter), for the reference rows; the
untrained model's rows on the 600 test items are arm O's own and are not re-run.
With --smoke the scored items are the first N of the (development) ids given; never run a smoke test on test ids.
Needs the training environment (peft) and a GPU.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import platform
import socket
import sys
import time
from pathlib import Path

from foldrecall import finetune as ft
from foldrecall import openmodels as om


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", required=True, choices=["F1", "F0", "F3", "base"])
    p.add_argument("--adapter-dir", help="a saved adapter (adapter_epoch<k>); not for --arm base")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--items", help="the PUBLIC item file (item_id, seq, length)")
    p.add_argument("--test-ids", help="CSV with an item_id column: the items of Y_<arm>.jsonl")
    p.add_argument("--masked-items", help="items_mask_public.csv: the masked variants")
    p.add_argument("--shuffled-items", help="items_shuf_public.csv: the residue-shuffled variants")
    p.add_argument("--model", default="ol7b")
    p.add_argument("--smoke", type=int, help="score only the first N items of each file (development ids only)")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    if (args.arm == "base") == bool(args.adapter_dir):
        raise ft.FinetuneError("give --adapter-dir for F1, F0 and F3, and none for --arm base")
    if args.arm == "base" and (args.items or args.test_ids):
        raise ft.FinetuneError("--arm base scores only the masked and shuffled items; the other rows are arm O's")
    if not args.masked_items and not args.shuffled_items and not (args.items and args.test_ids):
        raise ft.FinetuneError("nothing to score: give --items with --test-ids, --masked-items and/or "
                               "--shuffled-items")
    spec = om.resolve(args.model)
    tag = args.arm.lower()
    # the untrained model keeps arm O's own spec (its records say what ran); a trained arm is a different "model"
    derived = spec if args.arm == "base" else dataclasses.replace(spec, tag=tag, repo=f"{spec.repo}+lora-{tag}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, list[tuple[str, str]]]] = []
    if args.items and args.test_ids:
        items = om.select_items(om.read_public_items(args.items), om.read_ids(args.test_ids), args.smoke)
        jobs.append((f"Y_{tag}.jsonl", items))
    if args.masked_items:
        masked = ft.read_masked_items(args.masked_items)
        jobs.append((f"Ymask_{tag}.jsonl", masked[: args.smoke] if args.smoke else masked))
    if args.shuffled_items:
        shuffled = om.read_public_items(args.shuffled_items)      # letters of the 20 residues only, no mask
        jobs.append((f"Yshuf_{tag}.jsonl", shuffled[: args.smoke] if args.smoke else shuffled))

    import torch
    from peft import PeftModel

    print(f"{now()} loading {spec.repo} in float32; arm {args.arm}", flush=True)
    started = time.time()
    model, tokenizer, meta = om.load_model(spec, args.device, "float32")
    adapter_sha = None
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
        model = model.merge_and_unload()
        adapter_sha = sha256(Path(args.adapter_dir) / "adapter_model.safetensors")
    model.eval()
    bad = [p for p in model.parameters() if p.dtype != torch.float32]
    if bad:
        raise ft.FinetuneError(f"{len(bad)} parameter tensors are not float32 after the merge")
    print(f"{now()} ready after {time.time() - started:.0f} s (adapter sha256 {adapter_sha})", flush=True)

    sessions = []
    for name, items in jobs:
        out = out_dir / name
        settings = {"yn_form": "plain", "thinking": "no switch", "batch_size": 1, "arm": args.arm,
                    "adapter_dir": args.adapter_dir, "adapter_sha256": adapter_sha, "merged_in": "float32"}
        identity = om.run_identity(meta, "Y", 0, 1, settings)
        manifest = om.open_manifest(out, identity)
        session = {"started": now(), "host": socket.gethostname(), "python": platform.python_version(),
                   "argv": sys.argv[1:], "n_items": len(items), "script_sha256": sha256(__file__),
                   "finetune_sha256": sha256(ft.__file__), "model_meta": meta, "finished": None}
        manifest["sessions"].append(session)
        om.save_manifest(out, manifest)
        summary = om.run_readout(model, tokenizer, derived, meta["revision"], "Y", items, out, seed=0, replicate=1,
                                 batch_size=1, yn_form="plain", log=lambda line: print(f"{now()} {line}", flush=True))
        session.update(summary, finished=now())
        om.save_manifest(out, manifest)
        sessions.append({name: {k: v for k, v in summary.items() if k != "answer_token_sets"}})
    print(json.dumps(sessions, indent=1, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (ft.FinetuneError, om.OpenArmError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
