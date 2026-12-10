"""Part 4 (LMFold): predict backbones with a trained arm and score them against the experimental structures.

Writes, per split and mode: pred_<arm>_<mode>_<split>.npz (CA per chain, the keys of the part-3 files),
predbb_<arm>_<mode>_<split>.npz (N, CA, C per chain: the start structures of the dynamics stage), and
pred_<arm>_<mode>_<split>.csv (chain_id, length, tm_full, tm_resolved, lddt, stratum, c30, seconds). TM-score: fold3.tm_score
with norm "full" (primary) and "resolved"; the same functions and the same CSV columns as part 3, so that the registered
analysis reads both.

--mode real     the chain as it is
--mode shufseq  each chain's residues shuffled once (seeded by [seed, index], composition kept), scored against the TRUE
                structure and against the structure the model predicts for the unshuffled chain (causal control)
The epoch is the best on validation (training_summary.json) unless --epoch is given; the test split is read here, once.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from foldrecall import fold3
from foldrecall import fold3_llm as fl
from foldrecall import lmfold_llm as ll

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p4_train import predict_ca, prepare_features  # noqa: E402


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-dir", required=True, help="the --out-dir of p4_train.py")
    p.add_argument("--epoch", type=int, default=0, help="default: the best epoch of training_summary.json")
    p.add_argument("--split", required=True, choices=["val", "test"])
    p.add_argument("--mode", default="real", choices=["real", "shufseq"])
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--feature-cache", default="/tmp/foldrecall-feats")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-chains", type=int, default=0, help="smoke tests only: the first n chains of the split")
    return p.parse_args(argv)


def shuffled_copy(chain: dict, index: int, seed: int) -> dict:
    order = np.random.default_rng([seed, index]).permutation(len(chain["seq"]))
    return {**chain, "seq": "".join(chain["seq"][k] for k in order)}


def load_trained(summary: dict, epoch_dir: Path, device: str):
    d_plm = int(summary["d_plm"])
    if summary["trunk"] == "llm":
        trunk, fp = ll.build_trunk(summary["olmo_id"], d_plm, init=summary["init"], device=device, seed=summary["seed"])
        if summary.get("base_fingerprint") and fp != summary["base_fingerprint"]:
            raise RuntimeError("the base weights do not match the run's fingerprint")
    else:
        trunk = ll.ScratchTrunk(d_plm).to(device)
    trunk.load_trainable_state(torch.load(epoch_dir / "trainable.pt", map_location="cpu", weights_only=False))
    return trunk.eval()


def run(args: argparse.Namespace) -> int:
    run_dir, out = Path(args.run_dir), Path(args.out_dir)
    summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "done":
        raise SystemExit("the training run is not finished (training_summary.json status is not 'done')")
    epoch = args.epoch or int(summary["best_epoch"])
    epoch_dir = run_dir / f"epoch_{epoch:02d}"
    if not (epoch_dir / "DONE").exists():
        raise SystemExit(f"{epoch_dir} is not a complete epoch")
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data_dir)
    arm = summary["arm"]
    chains = fl.load_chains(data, args.split)
    if args.max_chains:
        chains = chains[: args.max_chains]
    fed = [shuffled_copy(c, i, args.seed) for i, c in enumerate(chains)] if args.mode == "shufseq" else chains

    source = prepare_features(fed, summary["esm_id"], Path(args.feature_cache) / "esm2_t33_650M", args.device)
    trunk = load_trained(summary, epoch_dir, args.device)
    t0 = time.time()
    pred = predict_ca(trunk, source, fed, args.device, args.batch)
    seconds = time.time() - t0
    peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() and args.device.startswith("cuda") else 0

    strata = {}
    with open(data / f"strata_{args.split}.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            strata[row["chain_id"]] = row["stratum"]
    own = {}
    if args.mode == "shufseq":
        own_path = out / f"pred_{arm}_real_{args.split}.npz"
        if own_path.exists():
            with np.load(own_path) as archive:
                own = {k: archive[k] for k in archive.files}
        else:
            print(f"note: {own_path.name} is absent: tm_full_vs_own is left empty", flush=True)
    rows, ca_out, bb_out = [], {}, {}
    for chain in chains:
        cid = chain["chain_id"]
        bb = pred[cid]
        ca = bb[:, 1]
        true = chain["coords"]
        ca_out[cid], bb_out[cid] = ca.astype(np.float32), bb.astype(np.float32)
        row = {"chain_id": cid, "length": len(chain["seq"]), "tm_full": fold3.tm_score(ca, true, norm="full"),
               "tm_resolved": fold3.tm_score(ca, true, norm="resolved"), "lddt": fold3.lddt_ca(ca, true),
               "stratum": strata.get(cid, ""), "c30": chain.get("c30", ""), "seconds": round(seconds / len(chains), 4)}
        if args.mode == "shufseq":
            row["tm_full_vs_own"] = (fold3.tm_score(ca, own[cid], norm="full")
                                     if cid in own and np.isfinite(own[cid][:, 0]).all() else "")
        rows.append(row)
    tag = f"{arm}_{args.mode}_{args.split}"
    np.savez_compressed(out / f"pred_{tag}.npz", **ca_out)
    np.savez_compressed(out / f"predbb_{tag}.npz", **bb_out)
    with open(out / f"pred_{tag}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    meta = {"run_dir": str(run_dir), "epoch": epoch, "arm": arm, "mode": args.mode, "split": args.split,
            "n_chains": len(rows), "seconds_total": round(seconds, 2), "peak_gpu_bytes": peak, "seed": args.seed}
    (out / f"pred_{tag}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({**meta, "tm_full_mean": float(np.mean([r["tm_full"] for r in rows]))}), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse(argv))


if __name__ == "__main__":
    raise SystemExit(main())
