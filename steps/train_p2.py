"""Part 2: train one arm (F1, F0 or F3) of "an open model trained to read a substitution" (PROTOCOL.md, 9 Dec 01:10).

    python scripts/train_p2.py --arm F1 --pairs-dir <runs/p2> --out-dir <runs/p2/F1> [--model ol7b]
    python scripts/train_p2.py --arm F0 ... --epoch-from <runs/p2/F1/training_summary.json>

LoRA on OLMo-2 (bfloat16 base, float32 adapters, gradient checkpointing), arm O's plain-text yes/no question, the
loss -log sigmoid(s_tolerated - s_broken) on matched pairs. All hyper-parameters are in `foldrecall.finetune` and
registered; nothing here is tuned. Every epoch the validation pairs (8 held-out domains, true labels) are scored and
the adapter is saved, so the choice of the checkpoint (best validation accuracy, the earlier epoch on a tie) can be
made, and for F0 replaced by F1's epoch, after the run. The test items are never touched here.

Needs the training environment (peft): $E/fold-recall/venv-train. Must run on a GPU.
"""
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

import pandas as pd

from foldrecall import finetune as ft
from foldrecall import openmodels as om

ARMS = {"F1": "pairs_F1_train.csv", "F0": "pairs_F0_train.csv", "F3": "pairs_F3_train.csv"}


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--pairs-dir", required=True, help="the output folder of scripts/build_p2_pairs.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="ol7b", help="registry tag; the registration fixes ol7b")
    p.add_argument("--epochs", type=int, default=ft.TRAIN["max_epochs"])
    p.add_argument("--epoch-from", help="F0 only: a training_summary.json of F1; its selected epoch becomes F0's")
    p.add_argument("--max-pairs", type=int, help="SMOKE TEST ONLY: use the first N training and validation pairs")
    p.add_argument("--log-every", type=int, default=25, help="steps between log lines (loss and train accuracy)")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def validation_accuracy(model, rows_pos, rows_neg, pad_id, yes, no, torch, batch=32) -> tuple[float, float]:
    """(pair accuracy, mean margin s_tolerated - s_broken) over the validation pairs, no gradients."""
    model.eval()
    pos: list[float] = []
    neg: list[float] = []
    with torch.no_grad():
        for start in range(0, len(rows_pos), batch):
            pos += ft.score_rows(model, rows_pos[start : start + batch], pad_id, yes, no).tolist()
            neg += ft.score_rows(model, rows_neg[start : start + batch], pad_id, yes, no).tolist()
    margin = sum(a - b for a, b in zip(pos, neg, strict=True)) / len(pos)
    return ft.pair_accuracy(pos, neg), margin


def run(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig, get_peft_model

    pairs_dir, out_dir = Path(args.pairs_dir), Path(args.out_dir)
    train = pd.read_csv(pairs_dir / ARMS[args.arm])
    val = pd.read_csv(pairs_dir / "pairs_val.csv")
    if args.max_pairs:
        train, val = train.head(args.max_pairs), val.head(args.max_pairs)
    if args.epoch_from and args.arm != "F0":
        raise ft.FinetuneError("--epoch-from is for F0")
    if args.arm == "F0" and not args.epoch_from:
        raise ft.FinetuneError("F0 takes F1's selected epoch: give --epoch-from <F1 training_summary.json>")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ft.FinetuneError(f"{out_dir} is not empty; one run per folder")
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(ft.SEED)              # adapter initialisation and dropout; the batch order has its own seeded draw
    torch.cuda.manual_seed_all(ft.SEED)
    spec = om.resolve(args.model)
    print(f"{now()} loading {spec.repo} in bfloat16 ({len(train)} training pairs, {len(val)} validation pairs)",
          flush=True)
    started = time.time()
    model, tokenizer, meta = om.load_model(spec, args.device, "bfloat16")
    model.config.use_cache = False
    # transformers 5 renamed the call (the old name still works but warns that it will go); same behaviour either way
    getattr(model, "activation_checkpointing_enable", model.gradient_checkpointing_enable)()
    model.enable_input_require_grads()
    peft_model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **ft.LORA))
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    wrong = [p for p in trainable if p.dtype != torch.float32]
    if wrong:
        raise ft.FinetuneError(f"{len(wrong)} adapter tensors are not float32")
    print(f"{now()} {n_trainable / 1e6:.1f} M trainable parameters in float32; revision {meta['revision']}", flush=True)

    sets = om.answer_token_sets(tokenizer)
    yes, no = sets["yes"], sets["no"]
    pad_id = om._pad_id(tokenizer)
    pos_rows, neg_rows = ft.prompt_rows(tokenizer, train["pos_seq"]), ft.prompt_rows(tokenizer, train["neg_seq"])
    val_pos, val_neg = ft.prompt_rows(tokenizer, val["pos_seq"]), ft.prompt_rows(tokenizer, val["neg_seq"])
    epochs = args.epochs
    steps_total = ft.total_steps(len(train), epochs)
    optimizer = torch.optim.AdamW(trainable, lr=ft.TRAIN["learning_rate"], weight_decay=ft.TRAIN["weight_decay"])

    acc0, margin0 = validation_accuracy(peft_model, val_pos, val_neg, pad_id, yes, no, torch)
    print(f"{now()} before training: validation accuracy {acc0:.3f}, margin {margin0:+.3f}", flush=True)
    curve = [{"epoch": 0, "val_accuracy": acc0, "val_margin": margin0}]
    log: list[dict] = []
    step = 0
    for epoch in range(1, epochs + 1):
        peft_model.train()
        running, hits, count = 0.0, 0.0, 0
        for batch in ft.epoch_batches(len(train), ft.SEED, epoch - 1):
            n = len(batch)
            rows = [pos_rows[i] for i in batch] + [neg_rows[i] for i in batch]
            scores = ft.score_rows(peft_model, rows, pad_id, yes, no)
            loss = ft.pair_loss(scores[:n], scores[n:])
            if not torch.isfinite(loss):
                raise ft.FinetuneError(f"the loss is {float(loss)} at step {step + 1} of epoch {epoch}; stopping "
                                       "instead of training on it")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, ft.TRAIN["grad_clip"])
            lr = ft.lr_at(step, steps_total)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            running += loss.item() * n
            hits += float(((scores[:n] > scores[n:]).float() + 0.5 * (scores[:n] == scores[n:]).float()).sum())
            count += n
            step += 1
            if step % args.log_every == 0 or step == steps_total:
                row = {"step": step, "epoch": epoch, "lr": lr, "loss": running / count, "train_pair_accuracy": hits / count}
                log.append(row)
                print(f"{now()} step {step}/{steps_total} epoch {epoch} lr {lr:.2e} loss {row['loss']:.4f} "
                      f"train pair accuracy {row['train_pair_accuracy']:.3f}", flush=True)
                running, hits, count = 0.0, 0.0, 0
        acc, margin = validation_accuracy(peft_model, val_pos, val_neg, pad_id, yes, no, torch)
        curve.append({"epoch": epoch, "val_accuracy": acc, "val_margin": margin})
        peft_model.save_pretrained(out_dir / f"adapter_epoch{epoch}")
        print(f"{now()} epoch {epoch}: validation accuracy {acc:.3f}, margin {margin:+.3f}; adapter saved", flush=True)

    by_epoch = [row["val_accuracy"] for row in curve[1:]]
    chosen_by_rule = ft.select_epoch(by_epoch) + 1
    if args.epoch_from:
        selected = int(json.loads(Path(args.epoch_from).read_text())["selected_epoch"])
        reason = f"F1's selected epoch ({args.epoch_from})"
    else:
        selected, reason = chosen_by_rule, "highest validation accuracy, the earlier epoch on a tie"
    summary = {
        "arm": args.arm, "model": spec.repo, "tag": spec.tag, "revision": meta["revision"],
        "selected_epoch": selected, "selection": reason, "epoch_by_validation_rule": chosen_by_rule,
        "curve": curve, "log": log, "smoke_test_max_pairs": args.max_pairs,
        "n_train_pairs": len(train), "n_val_pairs": len(val), "steps": steps_total, "epochs": epochs,
        "hyperparameters": {"lora": ft.LORA, "train": ft.TRAIN, "seed": ft.SEED, "dtype_base": "bfloat16",
                            "dtype_adapter": "float32", "n_trainable": n_trainable},
        "inputs_sha256": {"pairs": sha256(pairs_dir / ARMS[args.arm]), "val": sha256(pairs_dir / "pairs_val.csv"),
                          "pairs_manifest": sha256(pairs_dir / "manifest.json")},
        "code_sha256": {"train_p2.py": sha256(__file__), "finetune.py": sha256(ft.__file__),
                        "openmodels.py": om.code_sha256()},
        "host": socket.gethostname(), "python": platform.python_version(), "torch": torch.__version__,
        "gpu": meta["gpu"], "seconds": round(time.time() - started, 1), "finished": now(),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"{now()} done: selected epoch {selected} ({reason}); curve {[round(a, 3) for a in by_epoch]}", flush=True)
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
