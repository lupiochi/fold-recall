"""Part 3: train one arm of the template-switchable structure head.

    python scripts/p3_train.py --arm S-ESM|S-LLM|S0-ESM|S0-LLM|S-LLME --data-dir <p3 data> --out-dir <run dir>

S0 arms pair each chain with another chain's structure of the same length (the control). Every epoch is kept
and a run resumes from the last complete one; the test split is not read here. Needs torch, transformers, peft
and, for the LLM arms, a GPU."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from foldrecall import finetune as ft
from foldrecall import fold3
from foldrecall import fold3_llm as fl
from foldrecall import fold3_model as fm

ARMS = {
    "S-ESM": ("esm", False),
    "S-LLM": ("llm", False),
    "S0-ESM": ("esm", True),
    "S0-LLM": ("llm", True),
    "S-LLME": ("bridge", False),
}  # bridge: frozen ESM-2 vectors, projected, replace the residue tokens of OLMo
RECIPE = {
    "batch_chains": 16,
    "lr_lora": 1e-4,
    "lr_head": 5e-4,
    "weight_decay_head": 0.01,
    "warmup_fraction": 0.03,
    "final_fraction": 0.10,
    "grad_clip": 1.0,
    "template_drop": 0.5,
    "max_epochs": 8,
    "seed": 20261209,
}
HERE = Path(__file__).resolve().parent
CODE_FILES = [
    HERE.parent / "src/foldrecall/fold3_model.py",
    HERE.parent / "src/foldrecall/fold3_llm.py",
    HERE.parent / "src/foldrecall/fold3.py",
    Path(__file__).resolve(),
]


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--template", default="none", choices=["none", "dropout"])
    p.add_argument("--read-twice", action="store_true")
    p.add_argument("--init", default="pretrained", choices=["pretrained", "random"])
    p.add_argument("--pool", default="pdb", choices=["pdb", "pdb+afdb"])
    p.add_argument(
        "--distractor",
        type=float,
        default=0.0,
        help="Amendment 5, arm S-ESM-D: probability that the template of a chain is replaced, before the 50%% "
        "dropout, by the content of an unrelated donor chain (identity and coverage scalars kept)",
    )
    p.add_argument("--epochs", type=int, default=RECIPE["max_epochs"])
    p.add_argument("--seed", type=int, default=RECIPE["seed"])
    p.add_argument("--data-dir", required=True, help="the p3 data folder ($E/fold-recall/p3)")
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--feature-cache", default="/tmp/foldrecall-feats", help="node-local cache of frozen ESM-2 features"
    )
    p.add_argument("--esm-id", default=fl.ESM_ID)
    p.add_argument("--olmo-id", default=fl.OLMO_ID)
    p.add_argument("--train-hits", default=None, help="default: <data-dir>/templates/train_hits.csv")
    p.add_argument("--val-hits", default=None, help="default: <data-dir>/hits_val.csv")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--max-train-chains", type=int, default=0, help="smoke tests only: a seeded subset of the pool"
    )
    p.add_argument(
        "--max-val-chains", type=int, default=0, help="smoke tests only: the first n validation chains"
    )
    args = p.parse_args(argv)
    if not 1 <= args.epochs <= RECIPE["max_epochs"]:
        p.error(f"--epochs must be between 1 and {RECIPE['max_epochs']}")
    kind, _ = ARMS[args.arm]
    if kind == "esm" and (args.read_twice or args.init != "pretrained"):
        p.error("--read-twice and --init apply to the LLM arms only")
    if not 0.0 <= args.distractor <= 1.0 or (args.distractor > 0 and args.template != "dropout"):
        p.error("--distractor is a probability and needs --template dropout")
    if args.pool == "pdb+afdb" and args.template == "dropout":
        print(
            "note: AFDB chains have no template (the hit tables cover the PDB pool); they train with the none input",
            file=sys.stderr,
        )
    return args


def template_arrays(
    bins: list[np.ndarray], scal: list[np.ndarray], drop: np.ndarray, length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Padded (B, L, L) int16 classes and (B, 2) scalars; a dropped chain is all -1 and zeros."""
    tb = np.full((len(bins), length, length), -1, dtype=np.int16)
    ts = np.zeros((len(bins), 2), dtype=np.float32)
    for row, (b, s) in enumerate(zip(bins, scal, strict=True)):
        if drop[row]:
            continue
        n = b.shape[0]
        tb[row, :n, :n] = b
        ts[row] = s
    return torch.from_numpy(tb).to(device), torch.from_numpy(ts).to(device)


def validation_precision(
    head: fm.StructureHead, encoder: Any, chains: list[dict], templates: Any, device: str, chunk: int = 8
) -> dict[str, float]:
    """Mean long-range contact precision over the validation chains (chains with no resolved long-range pair skipped)."""
    head.eval()
    values = []
    order = sorted(range(len(chains)), key=lambda i: len(chains[i]["seq"]))
    with torch.no_grad():
        for start in range(0, len(order), chunk):
            idx = order[start : start + chunk]
            batch = [chains[i] for i in idx]
            h, real = encoder.batch(batch, device)
            tb = ts = None
            if templates is not None:
                pairs = [templates(c) for c in batch]
                tb, ts = template_arrays(
                    [p[0] for p in pairs],
                    [p[1] for p in pairs],
                    np.zeros(len(batch), bool),
                    h.shape[1],
                    device,
                )
            logits, tors = head(h, real, tb, ts)
            for row, chain in enumerate(batch):
                n = len(chain["seq"])
                prob, _ = fl.predict_chain_maps(logits[row, :, :n, :n], tors[row, : n - 3], n)
                value = fold3.contact_precision(prob, chain["coords"])
                if np.isfinite(value):
                    values.append(value)
    head.train()
    return {"contact_precision": float(np.mean(values)) if values else float("nan"), "n_chains": len(values)}


class ChainEncoder:
    """One interface for both encoders: batch(chains, device) -> (h, real), gradients only for the LLM."""

    def __init__(
        self,
        kind: str,
        frozen: fl.FrozenFeatures | None,
        llm: fl.OlmoEncoder | None,
        projector: torch.nn.Module | None = None,
    ):
        self.kind, self.frozen, self.llm, self.projector = kind, frozen, llm, projector

    def batch(self, chains: list[dict], device: str) -> tuple[torch.Tensor, torch.Tensor]:
        if self.kind == "esm":
            return self.frozen.batch([c["chain_id"] for c in chains], device)
        if self.kind == "bridge":
            feats, _ = self.frozen.batch([c["chain_id"] for c in chains], device)
            return self.llm.forward_bridge([c["seq"] for c in chains], feats, self.projector)
        return self.llm.forward([c["seq"] for c in chains])


def train_batch(
    head: fm.StructureHead,
    encoder: ChainEncoder,
    optimizer: torch.optim.Optimizer,
    groups: list[dict],
    chains: list[dict],
    coords_b: torch.Tensor,
    pairs: list | None,
    drop: np.ndarray,
    device: str,
    step: int,
    total_steps: int,
    use_template: bool,
) -> tuple[float, dict]:
    """One optimiser step: forward, structure loss, backward, clipping, the scheduled learning rates, the update."""
    h, real = encoder.batch(chains, device)
    tb = ts = None
    if use_template:
        tb, ts = template_arrays([p[0] for p in pairs], [p[1] for p in pairs], drop, h.shape[1], device)
    logits, tors = head(h, real, tb, ts)
    loss, parts = fm.structure_loss(logits, tors, coords_b)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], RECIPE["grad_clip"])
    for group in optimizer.param_groups:
        group["lr"] = ft.lr_at(
            step, total_steps, group["base"], RECIPE["warmup_fraction"], RECIPE["final_fraction"]
        )
    optimizer.step()
    return float(loss), parts


def save_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def run(args: argparse.Namespace) -> int:
    started = time.time()
    kind, scramble = ARMS[args.arm]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_dir)
    device = args.device
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train = fl.load_chains(data, "train")
    if args.pool == "pdb+afdb":
        train = train + fl.load_afdb(data)
    val = fl.load_chains(data, "val")
    if args.max_train_chains:
        pick = np.sort(
            np.random.default_rng(args.seed).choice(len(train), args.max_train_chains, replace=False)
        )
        train = [train[i] for i in pick]
    if args.max_val_chains:
        val = val[: args.max_val_chains]
    if scramble:
        train = fm.scramble_structures(train, args.seed)

    pdb_of = {c["chain_id"]: c["pdb_id"] for c in fl.load_chains(data, "train") if "pdb_id" in c}
    # training templates: train_hits_nodate.csv, coordinates keyed by PDB entry id (no release-date rule);
    # validation templates: hits_val.csv with coords_train.npz (keyed by chain id)
    templates_dir = data / "templates"
    coords = fl.CoordLookup(data / "coords_train.npz", templates_dir / "coords_train_unreduced_nodate.npz")
    train_hits = Path(args.train_hits or templates_dir / "train_hits_nodate.csv")
    afdb_hits = templates_dir / "train_hits_nodate_afdb.csv"
    val_hits = Path(args.val_hits or data / "hits_val.csv")
    use_template = args.template == "dropout"
    tsrc_train = fl.TemplateSource(train_hits, coords, pdb_of) if use_template else None
    if tsrc_train is not None and args.pool == "pdb+afdb" and afdb_hits.exists():
        tsrc_train.add_hits(afdb_hits)
    tsrc_val = fl.TemplateSource(val_hits, coords, pdb_of) if use_template else None

    projector = None
    d_plm = 0
    if kind in ("esm", "bridge"):
        esm = fl.ESM2Encoder.load(args.esm_id, device, Path(args.feature_cache) / "esm2_t33_650M")
        feats = esm.features([(c["chain_id"], c["seq"]) for c in train + val])
        frozen = fl.FrozenFeatures(feats, {c["chain_id"]: c["seq"] for c in train + val})
        d_plm = next(iter(feats.values())).shape[1]
        del esm
    if kind == "esm":
        encoder = ChainEncoder("esm", frozen, None)
        d_in = d_plm
        base_fp = None
    else:
        llm = fl.OlmoEncoder.load(
            args.olmo_id, init=args.init, read_twice=args.read_twice, device=device, lora=True, seed=args.seed
        )
        d_in = llm.model.config.hidden_size
        base_fp = llm.base_fingerprint
        if kind == "bridge":
            torch.manual_seed(args.seed)
            projector = fl.BridgeProjector(d_plm, d_in, fl.embedding_rms(llm.model)).to(device)
            encoder = ChainEncoder("bridge", frozen, llm, projector)
        else:
            encoder = ChainEncoder("llm", None, llm)
    torch.manual_seed(args.seed)
    head = fl.build_head(d_in).to(device)

    lora_params = [] if kind == "esm" else encoder.llm.trainable_parameters()
    head_params = list(head.parameters()) + (list(projector.parameters()) if projector is not None else [])
    groups = [
        {
            "params": head_params,
            "lr": RECIPE["lr_head"],
            "base": RECIPE["lr_head"],
            "weight_decay": RECIPE["weight_decay_head"],
        }
    ]
    if lora_params:
        groups.insert(
            0,
            {"params": lora_params, "lr": RECIPE["lr_lora"], "base": RECIPE["lr_lora"], "weight_decay": 0.0},
        )
    optimizer = torch.optim.AdamW(groups)

    lengths = [len(c["seq"]) for c in train]
    batches = fm.length_batches(lengths, RECIPE["batch_chains"], args.seed, 0)
    steps_per_epoch = len(batches)
    total_steps = steps_per_epoch * args.epochs

    summary_path = out / "training_summary.json"
    hashes = {
        p.name: fl.sha256_file(p)
        for p in [data / "chains_train.csv", data / "chains_val.csv", train_hits, val_hits]
        if p.exists()
    }
    if args.pool == "pdb+afdb":
        hashes["chains_afdb.csv"] = fl.sha256_file(data / "afdb" / "chains_afdb.csv")
    summary: dict[str, Any] = {
        "status": "running",
        "arm": args.arm,
        "template": args.template,
        "read_twice": args.read_twice,
        "init": args.init,
        "pool": args.pool,
        "encoder": kind,
        "seed": args.seed,
        "epochs": args.epochs,
        "recipe": RECIPE,
        "distractor": args.distractor,
        "lora": ft.LORA if kind in ("llm", "bridge") else None,
        "d_in": d_in,
        "bridge": (
            {
                "d_plm": d_plm,
                "d_llm": d_in,
                "scale_init": float(projector.scale),
                "parameters": sum(p.numel() for p in projector.parameters()),
            }
            if projector is not None
            else None
        ),
        "n_train_chains": len(train),
        "n_val_chains": len(val),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "esm_id": args.esm_id if kind in ("esm", "bridge") else None,
        "olmo_id": args.olmo_id if kind in ("llm", "bridge") else None,
        "base_fingerprint": base_fp,
        "input_hashes": hashes,
        "code_sha256": fl.code_sha256(CODE_FILES),
        "s0_note": (
            "S0 with template dropout: the template is built from the real relatives of the chain, so it still "
            "carries structure; use --template none for the label-scramble control"
            if scramble and use_template
            else None
        ),
        "smoke": bool(args.max_train_chains or args.max_val_chains),
    }
    save_json(summary_path, summary)

    # resume: the last epoch with a DONE marker and the state written with it
    done = [e for e in range(1, args.epochs + 1) if (out / f"epoch_{e:02d}" / "DONE").exists()]
    history: list[dict] = []
    if done:
        state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        if state["epoch"] != max(done):
            raise RuntimeError(
                f"state.pt is at epoch {state['epoch']} but epoch {max(done)} is complete: remove the folder"
            )
        head.load_state_dict(state["head"])
        if projector is not None:
            projector.load_state_dict(state["projector"])
        if lora_params:
            named = dict(encoder.llm.model.named_parameters())
            for name, tensor in state["lora"].items():
                named[name].data.copy_(tensor.to(device))
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        print(f"resuming after epoch {max(done)}", flush=True)
    start_epoch = (max(done) + 1) if done else 1
    step = (start_epoch - 1) * steps_per_epoch

    log = (out / "train_log.jsonl").open("a", encoding="utf-8")
    template_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if tsrc_train is not None:
        for c in train:
            template_cache[c["chain_id"]] = tsrc_train.inputs(c["chain_id"], c["seq"], c.get("pdb_id"))
    donor_pool = fl.pool_arrays(
        [c for c in train if c.get("source") != "afdb"]
    )  # PDB chains only: they have coordinates
    val_templates = None
    if tsrc_val is not None:
        val_templates = lambda c: tsrc_val.inputs(c["chain_id"], c["seq"], c.get("pdb_id"))  # noqa: E731
    if tsrc_train is not None:
        summary["template_counts_train"] = dict(tsrc_train.counts)
        summary["template_chains_with_hit_train"] = sum(
            1 for v in template_cache.values() if (v[0] >= 0).any()
        )

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        torch.manual_seed(args.seed + 7919 * epoch)
        drop_rng = np.random.default_rng([args.seed, epoch, 11])
        batches = fm.length_batches(lengths, RECIPE["batch_chains"], args.seed, epoch)
        distract = (
            np.random.default_rng([args.seed, epoch, 13]).random(len(train)) < args.distractor
            if use_template and args.distractor > 0
            else np.zeros(len(train), bool)
        )
        head.train()
        if projector is not None:
            projector.train()
        if kind in ("llm", "bridge"):
            encoder.llm.model.train()
        tokens = 0
        for idx in batches:
            chains = [train[i] for i in idx]
            step_start = time.time()
            coords_b = fm.pad_coords(train, idx).to(device)
            drop = (
                drop_rng.random(len(idx)) < RECIPE["template_drop"]
                if use_template
                else np.zeros(len(idx), bool)
            )
            pairs = [template_cache[c["chain_id"]] for c in chains] if use_template else None
            if use_template and distract[idx].any():
                pairs = [
                    (
                        tsrc_train.shuffled(
                            c["chain_id"],
                            p[0],
                            len(c["seq"]),
                            str(c.get("c30", "")),
                            donor_pool,
                            np.random.default_rng([args.seed, epoch, 13, int(i)]),
                        ),
                        p[1],
                    )
                    if distract[i]
                    else p
                    for i, c, p in zip(idx, chains, pairs, strict=True)
                ]
            loss_value, parts = train_batch(
                head,
                encoder,
                optimizer,
                groups,
                chains,
                coords_b,
                pairs,
                drop,
                device,
                step,
                total_steps,
                use_template,
            )
            step += 1
            loss = loss_value
            n_tok = sum(len(c["seq"]) for c in chains)
            tokens += n_tok
            elapsed = time.time() - step_start
            record = {
                "step": step,
                "epoch": epoch,
                "loss": loss,
                **parts,
                "lr_head": optimizer.param_groups[-1]["lr"],
                "chains": len(chains),
                "residues": n_tok,
                "seconds": round(elapsed, 4),
                "residues_per_s": round(n_tok / max(elapsed, 1e-9), 1),
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(
                f"epoch {epoch} step {step}/{total_steps} loss {record['loss']:.4f} "
                f"dist {parts['distogram']:.4f} {record['seconds']:.2f}s",
                flush=True,
            )
        train_seconds = time.time() - epoch_start
        val_start = time.time()
        val_metrics = validation_precision(head, encoder, val, val_templates, device)
        peak = (
            int(torch.cuda.max_memory_allocated())
            if torch.cuda.is_available() and device.startswith("cuda")
            else 0
        )
        epoch_dir = out / f"epoch_{epoch:02d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        torch.save(head.state_dict(), epoch_dir / "head.pt")
        if projector is not None:
            torch.save(projector.state_dict(), epoch_dir / "projector.pt")
        if kind in ("llm", "bridge"):
            encoder.llm.model.save_pretrained(epoch_dir / "adapter")
        entry = {
            "epoch": epoch,
            **val_metrics,
            "train_seconds": round(train_seconds, 2),
            "val_seconds": round(time.time() - val_start, 2),
            "residues": tokens,
            "peak_gpu_bytes": peak,
            "template_mode_validation": "real" if use_template else "none",
        }
        history.append(entry)
        state = {
            "epoch": epoch,
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "projector": projector.state_dict() if projector is not None else None,
            "lora": {n: p.detach().cpu() for n, p in encoder.llm.model.named_parameters() if p.requires_grad}
            if kind in ("llm", "bridge")
            else {},
        }
        torch.save(state, out / "state.tmp.pt")
        (out / "state.tmp.pt").replace(out / "state.pt")
        (epoch_dir / "DONE").write_text(json.dumps(entry), encoding="utf-8")
        print(
            f"epoch {epoch} validation contact precision {val_metrics['contact_precision']:.4f} "
            f"({val_metrics['n_chains']} chains)",
            flush=True,
        )

    log.close()
    best = max(history, key=lambda e: e["contact_precision"] if np.isfinite(e["contact_precision"]) else -1.0)
    summary.update(
        {
            "status": "done",
            "curve": history,
            "best_epoch": best["epoch"],
            "best_contact_precision": best["contact_precision"],
            "wall_seconds_this_invocation": round(time.time() - started, 2),
            "residues_per_s_mean": float(
                np.mean([e["residues"] / max(e["train_seconds"], 1e-9) for e in history])
            ),
        }
    )
    if tsrc_val is not None:
        summary["template_counts_val"] = dict(tsrc_val.counts)
    save_json(summary_path, summary)
    print(
        json.dumps(
            {"best_epoch": best["epoch"], "curve": [round(e["contact_precision"], 4) for e in history]}
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse(argv))


if __name__ == "__main__":
    raise SystemExit(main())
