#!/usr/bin/env python
"""How much do the score read-outs of an open-weight model move with the dtype and with the batch?

  check_open_numerics.py --model <repo or tag> --items <items_public.csv> --ids <ids.csv> --out <json>

Scores the same sequences with float32 or bfloat16 weights, one prompt per pass or several (float32, one per
pass, is the reference); --ids is a CSV with columns item_id and group, and no label is read. Use development
items: test items are not scored before their run is registered."""

from __future__ import annotations

import argparse
import csv
import gc
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

from foldrecall import openmodels as om

SETUPS = (("float32", 1), ("float32", None), ("bfloat16", 1), ("bfloat16", None))  # None = --batch
GRID = 0.125
GRID_TOLERANCE = 1e-4  # nat; the float32 log-softmax adds about 1e-6 to a score that sits on the grid


def read_groups(path: str) -> dict[str, str]:
    """item_id -> group, from the two columns of that name; every other column is ignored."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"item_id", "group"} <= set(reader.fieldnames or ()):
            raise om.OpenArmError(f"{path} needs the columns item_id and group")
        groups = {row["item_id"]: row["group"] for row in reader}
    if not groups:
        raise om.OpenArmError(f"{path} lists no item")
    return groups


def spread(values: np.ndarray) -> dict[str, float]:
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def compare(scores: dict[str, np.ndarray], reference: str, pairs: list[tuple[int, int]]) -> dict:
    """Each set-up against the reference: per-score movement and what happens to within-group differences."""
    ref = scores[reference]
    i, j = (np.array(side) for side in zip(*pairs, strict=True))
    ref_diff = ref[i] - ref[j]
    out: dict = {
        "reference": reference,
        "n_scores": int(ref.size),
        "n_pairs": len(pairs),
        "pair_abs_difference_reference": {
            "q25": float(np.percentile(np.abs(ref_diff), 25)),
            "median": float(np.median(np.abs(ref_diff))),
            "q75": float(np.percentile(np.abs(ref_diff), 75)),
            "min": float(np.abs(ref_diff).min()),
            "n_exact_ties": int((ref_diff == 0).sum()),
        },
        "setups": {},
    }
    for name, values in scores.items():
        if name == reference:
            continue
        diff = values[i] - values[j]
        out["setups"][name] = {
            "score_abs_change": spread(np.abs(values - ref)),
            "pair_difference_abs_change": spread(np.abs(diff - ref_diff)),
            "n_pairs_sign_opposite": int(((diff * ref_diff) < 0).sum()),
            "n_pairs_exact_tie": int((diff == 0).sum()),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="repo id or tag of a model in the registry")
    parser.add_argument("--items", required=True, help="the PUBLIC item file (item_id, seq, length)")
    parser.add_argument("--ids", required=True, help="CSV with the columns item_id and group")
    parser.add_argument(
        "--batch", type=int, default=8, help="the batch size compared with one prompt per pass"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    try:
        import torch

        spec = om.resolve(args.model)
        groups = read_groups(args.ids)
        items = om.select_items(om.read_public_items(args.items), list(groups))
        items = sorted(items, key=lambda item: (len(item[1]), item[0]))  # the order run_readout uses
        ids = [item_id for item_id, _ in items]
        seqs = [seq for _, seq in items]
        pairs = [
            (a, b) for a, b in itertools.combinations(range(len(ids)), 2) if groups[ids[a]] == groups[ids[b]]
        ]
        if not pairs:
            raise om.OpenArmError("no two items share a group")
        yn_form = "chat" if spec.kind == "chat" else "plain"
        scores: dict[str, dict[str, np.ndarray]] = {"S_contiguous": {}, "S_spaced": {}, "Y": {}}
        loads = []
        for dtype in dict.fromkeys(dtype for dtype, _ in SETUPS):
            started = time.time()
            model, tokenizer, meta = om.load_model(spec, args.device, dtype)
            loads.append(
                {
                    name: meta[name]
                    for name in (
                        "dtype",
                        "revision",
                        "gpu",
                        "torch",
                        "transformers",
                        "allow_tf32",
                        "gpu_allocated_bytes_after_load",
                    )
                }
            )
            sets = om.answer_token_sets(tokenizer)
            for setup_dtype, batch in SETUPS:
                if setup_dtype != dtype:
                    continue
                size = batch or args.batch
                name = f"{dtype}_batch{size}"
                for form in om.SEQ_FORMS:
                    rows = om.sequence_loglik(model, tokenizer, seqs, form, size)
                    scores[f"S_{form}"][name] = np.array([row["ll"] for row in rows], dtype=np.float64)
                rows = om.yes_no_scores(model, tokenizer, seqs, yn_form, spec.thinking_switch, sets, size)
                scores["Y"][name] = np.array([row["score"] for row in rows], dtype=np.float64)
            print(
                f"{dtype}: loaded and scored {len(seqs)} sequences in {time.time() - started:.0f} s",
                flush=True,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
        reference = "float32_batch1"
        report = {
            "model": spec.repo,
            "n_items": len(ids),
            "n_groups": len(set(groups[i] for i in ids)),
            "batch": args.batch,
            "yn_form": yn_form,
            "loads": loads,
            "readouts": {name: compare(table, reference, pairs) for name, table in scores.items()},
            "Y_on_grid": {
                name: int((np.abs(values - GRID * np.round(values / GRID)) < GRID_TOLERANCE).sum())
                for name, values in scores["Y"].items()
            },
            "Y_distinct_values": {name: int(np.unique(values).size) for name, values in scores["Y"].items()},
            "scores": {
                name: {setup: [round(float(v), 6) for v in values] for setup, values in table.items()}
                for name, table in scores.items()
            },
            "item_ids": ids,
        }
    except om.OpenArmError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    shown = {
        name: report[name]
        for name in (
            "model",
            "n_items",
            "n_groups",
            "batch",
            "yn_form",
            "loads",
            "readouts",
            "Y_on_grid",
            "Y_distinct_values",
        )
    }
    print(json.dumps(shown, indent=1))
    print("written", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
