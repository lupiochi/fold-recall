"""Part 4 (LMFold): train one arm of the sequence-only folding trunk (Amendment 6, PROTOCOL.md).

Input at every step: the residue letters only, as frozen ESM-2 650M vectors (no MSA, no template, no retrieved structure).
Output: one frame (rotation, position) per residue, hence N, CA, C. Loss: FAPE + bond + clash (`lmfold.fold_loss`).

Arms
  P4-LLM    OLMo-2-1124-7B (pretrained, frozen base) + LoRA r64, bridge, recycling gate, frame head; bidirectional reading
  P4-LLM-R  the same architecture with the base weights re-initialised from the seed (text-pretraining control)
  P4-LLM-C  (stage 2 control, Amendment 7) a finished P4-LLM run continued with the same recipe and the same number of
            steps as the notes arms, WITHOUT notes; warm start from its best epoch (--init-from)
  P4-SCR    no LLM: a transformer trained from scratch on the same ESM-2 vectors, same gate and head (--lr-new is searched
            on validation for this arm, so that the baseline is not run at one arbitrary setting)

Recipe (fixed, not searched; Amendment 6): AdamW; LoRA lr 1e-4 (no weight decay); bridge, gate, head 5e-4 with weight decay
0.01; 3% warm-up then cosine to 10%; gradient clipping 1.0; 16 chains per step grouped by length; seed 20261209.
Validation after every epoch: full-length TM-score of the predicted CA trace on the validation chains (2024). The epoch is
chosen on validation only; the test split is not read here.
"""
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
from foldrecall import lmfold as lf
from foldrecall import lmfold_llm as ll

ARMS = {"P4-LLM": ("llm", "pretrained"), "P4-LLM-R": ("llm", "random"), "P4-SCR": ("scratch", None),
        "P4-LLM-C": ("llm", "pretrained")}      # C: the control of stage 2, P4-LLM continued WITHOUT notes (needs --init-from)
RECIPE = {"batch_chains": 16, "lr_llm": 1e-4, "lr_new": 5e-4, "weight_decay_new": 0.01, "warmup_fraction": 0.03,
          "final_fraction": 0.10, "grad_clip": 1.0, "max_epochs": 8, "seed": 20261209, "val_batch": 8,
          "fape_clamp": 10.0, "fape_tail": 0.1, "w_bond": 0.5, "w_clash": 0.01}
HERE = Path(__file__).resolve().parent
CODE_FILES = [HERE.parent / "src/foldrecall/lmfold.py", HERE.parent / "src/foldrecall/lmfold_llm.py",
              HERE.parent / "src/foldrecall/fold3_llm.py", HERE.parent / "src/foldrecall/fold3.py", Path(__file__).resolve()]


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm", required=True, choices=sorted(ARMS))
    p.add_argument("--pool", default="pdb+afdb", choices=["pdb", "pdb+afdb", "pdb+afdb-big"],
                   help="afdb-big: the 90%%-cluster AFDB pool of $E/fold-recall/p3/afdb_big (Amendment 6a)")
    p.add_argument("--epoch-chains", type=int, default=0,
                   help="0: an epoch is one pass over the pool. K > 0: an epoch is the next K chains of one fixed seeded "
                        "permutation of the pool (a 'pseudo-epoch'), so that a large pool is validated and checkpointed often")
    p.add_argument("--pdb-every-epoch", action="store_true",
                   help="with --epoch-chains: every pseudo-epoch holds ALL PDB chains and rotates only the AFDB ones, so the "
                        "share of PDB chains equals that of the registered arms of Amendment 6")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seed", type=int, default=RECIPE["seed"])
    p.add_argument("--init-from", default=None, help="P4-LLM-C only: the finished P4-LLM run folder to continue from")
    p.add_argument("--chain-list", default=None, help="train only on the chain ids listed in this file (the control of stage 2 "
                   "uses the chains the notes arms kept: <notes run>/train_chains.txt)")
    p.add_argument("--lr-new", type=float, default=RECIPE["lr_new"], help="bridge/gate/head (and the whole body of P4-SCR)")
    p.add_argument("--data-dir", required=True, help="the p3 data folder ($E/fold-recall/p3)")
    p.add_argument("--bb-dir", default=None, help="default: <data-dir>/bb")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--feature-cache", default="/tmp/foldrecall-feats")
    p.add_argument("--esm-id", default=fl.ESM_ID)
    p.add_argument("--olmo-id", default=fl.OLMO_ID)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-train-chains", type=int, default=0, help="smoke tests only: a seeded subset of the pool")
    p.add_argument("--max-val-chains", type=int, default=0, help="smoke tests only: the first n validation chains")
    args = p.parse_args(argv)
    if not 1 <= args.epochs <= RECIPE["max_epochs"]:
        p.error(f"--epochs must be between 1 and {RECIPE['max_epochs']}")
    if (args.arm == "P4-LLM-C") != bool(args.init_from):
        p.error("--init-from is required for P4-LLM-C and only for it")
    return args


# ------------------------------------------------------------------------------------------------ data
def load_bb(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        return {k: archive[k].astype(np.float32) for k in archive.files}


def attach_backbone(chains: list[dict], bb: dict[str, np.ndarray]) -> list[dict]:
    """Chains with `bb` (L, 3, 3) N/CA/C; the CA slice must equal the C-alpha array of the chain wherever both are finite."""
    out = []
    for c in chains:
        arr = bb[c["chain_id"]]
        if arr.shape[0] != len(c["seq"]):
            raise ValueError(f"{c['chain_id']}: {arr.shape[0]} backbone rows for {len(c['seq'])} residues")
        both = np.isfinite(arr[:, 1, 0]) & np.isfinite(c["coords"][:, 0])
        if both.any() and np.abs(arr[both, 1] - c["coords"][both]).max() > 1e-3:
            raise ValueError(f"{c['chain_id']}: the CA of the backbone file differs from the C-alpha file")
        out.append({"chain_id": c["chain_id"], "seq": c["seq"], "bb": arr, "c30": c.get("c30", ""),
                    "source": c.get("source", "pdb")})
    return out


def pad_bb(chains: list[dict], idx: list[int]) -> torch.Tensor:
    length = max(len(chains[i]["seq"]) for i in idx)
    out = np.full((len(idx), length, 3, 3), np.nan, dtype=np.float32)
    for row, i in enumerate(idx):
        out[row, : len(chains[i]["seq"])] = chains[i]["bb"]
    return torch.from_numpy(out)


class DiskFeatures:
    """Frozen ESM-2 vectors read from the node-local .npy cache one batch at a time (the pool is ~17 GB in float16)."""

    def __init__(self, paths: dict[str, Path], seqs: dict[str, str]):
        self.paths, self.seqs = paths, seqs

    def batch(self, chain_ids: list[str], device: str | torch.device = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        states = []
        for cid in chain_ids:
            f = np.load(self.paths[cid])
            if f.shape[0] != len(self.seqs[cid]):
                raise fl.FeatureError(f"{cid}: {f.shape[0]} feature rows for {len(self.seqs[cid])} residues")
            states.append(torch.from_numpy(f.astype(np.float32)))
        h, real = fl._pad_states(states)
        return h.to(device), real.to(device)


def prepare_features(chains: list[dict], esm_id: str, cache: Path, device: str) -> DiskFeatures:
    """Compute the missing ESM-2 vectors (cached on disk by sequence hash) and return a lazy reader for all of them."""
    esm = fl.ESM2Encoder.load(esm_id, device, cache)
    missing = [(c["chain_id"], c["seq"]) for c in chains if not esm._path(c["chain_id"], c["seq"]).exists()]
    print(f"ESM-2 features: {len(chains) - len(missing)} cached, {len(missing)} to compute", flush=True)
    if missing:
        esm.features(missing)
    paths = {c["chain_id"]: esm._path(c["chain_id"], c["seq"]) for c in chains}
    del esm
    torch.cuda.empty_cache()
    return DiskFeatures(paths, {c["chain_id"]: c["seq"] for c in chains})


# ------------------------------------------------------------------------------------------------ steps
def predict_ca(trunk: torch.nn.Module, source: Any, chains: list[dict], device: str, batch: int
               ) -> dict[str, np.ndarray]:
    """Predicted backbones (L, 3, 3) per chain id, length order, no gradient, eval mode."""
    trunk.eval()
    out: dict[str, np.ndarray] = {}
    order = sorted(range(len(chains)), key=lambda i: len(chains[i]["seq"]))
    with torch.no_grad():
        for start in range(0, len(order), batch):
            part = [chains[i] for i in order[start : start + batch]]
            feats, real = source.batch([c["chain_id"] for c in part], device)
            bb = trunk(feats, real)["bb"].float().cpu().numpy()
            for row, c in enumerate(part):
                out[c["chain_id"]] = bb[row, : len(c["seq"])]
    return out


def validate(trunk: torch.nn.Module, source: Any, chains: list[dict], device: str, batch: int) -> dict[str, float]:
    pred = predict_ca(trunk, source, chains, device, batch)
    tm, ld = [], []
    for c in chains:
        true_ca = c["bb"][:, 1]
        tm.append(fold3.tm_score(pred[c["chain_id"]][:, 1], true_ca, norm="full"))
        ld.append(fold3.lddt_ca(pred[c["chain_id"]][:, 1], true_ca))
    return {"tm_full": float(np.mean(tm)), "lddt": float(np.mean(ld)), "n_chains": len(tm)}


def train_step(trunk: torch.nn.Module, optimizer: torch.optim.Optimizer, params: list, source: Any, chains: list[dict],
               idx: list[int], device: str, step: int, total_steps: int) -> tuple[float, dict, float]:
    batch = [chains[i] for i in idx]
    feats, real = source.batch([c["chain_id"] for c in batch], device)
    true_bb = pad_bb(chains, idx).to(device)
    out = trunk(feats, real)
    loss, parts = lf.fold_loss(out["R"], out["t"], true_bb, real, RECIPE["fape_clamp"], RECIPE["fape_tail"],
                               RECIPE["w_bond"], RECIPE["w_clash"])
    if not torch.isfinite(loss):
        raise FloatingPointError(f"non-finite loss at step {step}: {parts}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(params, RECIPE["grad_clip"]))
    for group in optimizer.param_groups:
        group["lr"] = ft.lr_at(step, total_steps, group["base"], RECIPE["warmup_fraction"], RECIPE["final_fraction"])
    optimizer.step()
    return float(loss.detach()), parts, norm


def save_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def epoch_indices(n: int, epoch: int, epoch_chains: int, seed: int, fixed: tuple[int, ...] = ()) -> list[int]:
    """The training chains of one epoch: all of them, or (pseudo-epochs) the next `epoch_chains` of one fixed seeded
    permutation, wrapping around, so that consecutive epochs cover the pool without repeating until it is exhausted.
    `fixed` (indices) are in EVERY pseudo-epoch and only the rest rotates, so the share of those chains is the same in all
    epochs (used to keep the share of PDB chains when the AFDB pool is large)."""
    if epoch_chains <= 0 or epoch_chains >= n:
        return list(range(n))
    if fixed:
        rest = np.array(sorted(set(range(n)) - set(fixed)), dtype=np.int64)
        quota = epoch_chains - len(fixed)
        if quota <= 0 or quota >= len(rest):
            return list(range(n))
        perm = rest[np.random.default_rng([seed, 5]).permutation(len(rest))]
        start = ((epoch - 1) * quota) % len(rest)
        take = np.concatenate([perm, perm])[start : start + quota]
        return sorted(int(i) for i in fixed) + [int(i) for i in take]
    perm = np.random.default_rng([seed, 5]).permutation(n)
    start = ((epoch - 1) * epoch_chains) % n
    take = np.concatenate([perm, perm])[start : start + epoch_chains]
    return [int(i) for i in take]


def run_core(trunk: torch.nn.Module, train: list[dict], val: list[dict], src_train: Any, src_val: Any, out: Path,
             epochs: int, seed: int, lr_new: float, device: str, summary: dict[str, Any], epoch_chains: int = 0,
             fixed: tuple[int, ...] = ()) -> dict[str, Any]:
    """The training loop (resumable): `trunk` has forward(feats, real) -> {R, t, bb, h}, trainable_state,
    load_trainable_state and parameter_groups."""
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    groups = trunk.parameter_groups(RECIPE["lr_llm"], lr_new, RECIPE["weight_decay_new"])
    params = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups)
    lengths = [len(c["seq"]) for c in train]
    from foldrecall import fold3_model as fm

    steps_per_epoch = len(fm.length_batches([lengths[i] for i in epoch_indices(len(train), 1, epoch_chains, seed, fixed)],
                                            RECIPE["batch_chains"], seed, 0))
    total_steps = steps_per_epoch * epochs
    summary = {**summary, "status": "running", "epochs": epochs, "seed": seed, "recipe": {**RECIPE, "lr_new": lr_new},
               "n_train_chains": len(train), "n_val_chains": len(val), "steps_per_epoch": steps_per_epoch,
               "epoch_chains": epoch_chains, "n_fixed_every_epoch": len(fixed),
               "total_steps": total_steps, "trainable_parameters": int(sum(p.numel() for p in params)),
               "code_sha256": fl.code_sha256(CODE_FILES)}
    save_json(out / "training_summary.json", summary)

    done = [e for e in range(1, epochs + 1) if (out / f"epoch_{e:02d}" / "DONE").exists()]
    history: list[dict] = []
    if done:
        last = max(done)
        state = torch.load(out / "state.pt", map_location="cpu", weights_only=False)
        if state["epoch"] != last:
            raise RuntimeError(f"state.pt is at epoch {state['epoch']} but epoch {last} is complete: remove the folder")
        trunk.load_trainable_state(torch.load(out / f"epoch_{last:02d}" / "trainable.pt", map_location="cpu",
                                              weights_only=False))
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        print(f"resuming after epoch {last}", flush=True)
    start_epoch = (max(done) + 1) if done else 1
    step = (start_epoch - 1) * steps_per_epoch
    log = (out / "train_log.jsonl").open("a", encoding="utf-8")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        torch.manual_seed(seed + 7919 * epoch)
        trunk.train()
        residues = 0
        members = epoch_indices(len(train), epoch, epoch_chains, seed, fixed)
        for local in fm.length_batches([lengths[i] for i in members], RECIPE["batch_chains"], seed, epoch):
            idx = [members[k] for k in local]
            s0 = time.time()
            loss, parts, norm = train_step(trunk, optimizer, params, src_train, train, idx, device, step, total_steps)
            step += 1
            n_res = sum(len(train[i]["seq"]) for i in idx)
            residues += n_res
            dt = time.time() - s0
            log.write(json.dumps({"step": step, "epoch": epoch, "loss": loss, **parts, "grad_norm": round(norm, 4),
                                  "lr": optimizer.param_groups[-1]["lr"], "chains": len(idx), "residues": n_res,
                                  "seconds": round(dt, 4), "residues_per_s": round(n_res / max(dt, 1e-9), 1)}) + "\n")
            log.flush()
            if step % 20 == 0 or step == 1:
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss:.4f} frame {parts['frame']:.3f} "
                      f"bond {parts['bond']:.3f} clash {parts['clash']:.3f} {n_res / max(dt, 1e-9):.0f} res/s", flush=True)
        train_seconds = time.time() - t0
        t1 = time.time()
        metrics = validate(trunk, src_val, val, device, RECIPE["val_batch"])
        peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() and device.startswith("cuda") else 0
        epoch_dir = out / f"epoch_{epoch:02d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        torch.save(trunk.trainable_state(), epoch_dir / "trainable.pt")
        entry = {"epoch": epoch, **metrics, "train_seconds": round(train_seconds, 1), "val_seconds": round(time.time() - t1, 1),
                 "residues": residues, "peak_gpu_bytes": peak}
        history.append(entry)
        torch.save({"epoch": epoch, "optimizer": optimizer.state_dict(), "history": history}, out / "state.tmp.pt")
        (out / "state.tmp.pt").replace(out / "state.pt")
        (epoch_dir / "DONE").write_text(json.dumps(entry), encoding="utf-8")
        print(f"epoch {epoch} validation TM-full {metrics['tm_full']:.4f} lDDT {metrics['lddt']:.4f} "
              f"({metrics['n_chains']} chains)", flush=True)
    log.close()
    best = max(history, key=lambda e: e["tm_full"] if np.isfinite(e["tm_full"]) else -1.0)
    summary.update({"status": "done", "curve": history, "best_epoch": best["epoch"], "best_val_tm_full": best["tm_full"],
                    "wall_seconds_this_invocation": round(time.time() - started, 1)})
    save_json(out / "training_summary.json", summary)
    print(json.dumps({"best_epoch": best["epoch"], "curve": [round(e["tm_full"], 4) for e in history]}), flush=True)
    return summary


# ------------------------------------------------------------------------------------------------ main
def run(args: argparse.Namespace) -> int:
    trunk_kind, init = ARMS[args.arm]
    data = Path(args.data_dir)
    bb_dir = Path(args.bb_dir) if args.bb_dir else data / "bb"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train = attach_backbone(fl.load_chains(data, "train"), load_bb(bb_dir / "coords_bb_train.npz"))
    if args.pool == "pdb+afdb":
        train += attach_backbone(fl.load_afdb(data), load_bb(bb_dir / "coords_bb_afdb.npz"))
    elif args.pool == "pdb+afdb-big":
        train += attach_backbone(fl.load_afdb(data, "afdb_big"), load_bb(bb_dir / "coords_bb_afdb_big.npz"))
    val = attach_backbone(fl.load_chains(data, "val"), load_bb(bb_dir / "coords_bb_val.npz"))
    if args.chain_list:
        keep = set(Path(args.chain_list).read_text(encoding="utf-8").split())
        train = [c for c in train if c["chain_id"] in keep]
        print(f"chain list: {len(train)} of the pool kept", flush=True)
    if args.max_train_chains:
        pick = np.sort(np.random.default_rng(args.seed).choice(len(train), args.max_train_chains, replace=False))
        train = [train[i] for i in pick]
    if args.max_val_chains:
        val = val[: args.max_val_chains]

    cache = Path(args.feature_cache) / "esm2_t33_650M"
    source = prepare_features(train + val, args.esm_id, cache, args.device)
    d_plm = int(np.load(source.paths[train[0]["chain_id"]]).shape[1])

    base_fp = None
    if trunk_kind == "llm":
        trunk, base_fp = ll.build_trunk(args.olmo_id, d_plm, init=init, device=args.device, seed=args.seed)
    else:
        torch.manual_seed(args.seed)
        trunk = ll.ScratchTrunk(d_plm).to(args.device)
    if trunk_kind == "llm":
        print(f"bidirectional guard: change of the first residue's state {ll.assert_bidirectional(trunk, d_plm, args.device):.4g}",
              flush=True)
    warm = None
    if args.init_from:
        prior = json.loads((Path(args.init_from) / "training_summary.json").read_text(encoding="utf-8"))
        if prior.get("status") != "done" or prior.get("arm") != "P4-LLM":
            raise SystemExit("--init-from must be a finished P4-LLM run")
        warm = Path(args.init_from) / f"epoch_{int(prior['best_epoch']):02d}" / "trainable.pt"
        trunk.load_trainable_state(torch.load(warm, map_location="cpu", weights_only=False))
        print(f"warm start from {warm}", flush=True)
    n_param = sum(p.numel() for p in trunk.parameters() if p.requires_grad)
    print(f"{args.arm}: {n_param / 1e6:.1f} M trainable parameters", flush=True)

    hashes = {p.name: fl.sha256_file(p) for p in [data / "chains_train.csv", data / "chains_val.csv",
                                                   bb_dir / "coords_bb_train.npz", bb_dir / "coords_bb_val.npz"] if p.exists()}
    if args.pool == "pdb+afdb":
        hashes["chains_afdb.csv"] = fl.sha256_file(data / "afdb" / "chains_afdb.csv")
        hashes["coords_bb_afdb.npz"] = fl.sha256_file(bb_dir / "coords_bb_afdb.npz")
    elif args.pool == "pdb+afdb-big":
        hashes["chains_afdb_big.csv"] = fl.sha256_file(data / "afdb_big" / "chains_afdb.csv")
        hashes["coords_bb_afdb_big.npz"] = fl.sha256_file(bb_dir / "coords_bb_afdb_big.npz")
    summary = {"arm": args.arm, "trunk": trunk_kind, "init": init, "pool": args.pool, "olmo_id": args.olmo_id
               if trunk_kind == "llm" else None, "esm_id": args.esm_id, "d_plm": d_plm, "base_fingerprint": base_fp,
               "lora": ll.LORA_P4 if trunk_kind == "llm" else None, "input_hashes": hashes, "warm_start": str(warm) if warm else None, "chain_list": args.chain_list,
               "smoke": bool(args.max_train_chains or args.max_val_chains), "torch": torch.__version__}
    fixed = tuple(i for i, c in enumerate(train) if not c["chain_id"].startswith("afdb")) if args.pdb_every_epoch else ()
    if args.pdb_every_epoch and not (0 < args.epoch_chains and len(fixed) < args.epoch_chains):
        raise SystemExit("--pdb-every-epoch needs --epoch-chains larger than the number of PDB chains")
    run_core(trunk, train, val, source, source, Path(args.out_dir), args.epochs, args.seed, args.lr_new, args.device, summary,
             args.epoch_chains, fixed)
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse(argv))


if __name__ == "__main__":
    sys.exit(main())
