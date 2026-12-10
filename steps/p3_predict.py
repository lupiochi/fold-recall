"""Predict the distogram and torsions of a trained arm and reconstruct C-alpha traces.

--template real reads the split's hit table; off feeds all -1 and zeros; shuffled keeps the real hit's mask
but takes content from a seeded, structurally unrelated donor (another 30% cluster, similar length). Writes
pred_<arm>_<mode>_<split>.npz (C-alpha per chain) and .csv (chain_id, tm_full, tm_resolved, lddt,
contact_precision, stratum, c30, length); TM-score is fold3.tm_score, norm "full" (primary)."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from foldrecall import fold3
from foldrecall import fold3_llm as fl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_train import ChainEncoder, template_arrays  # noqa: E402


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-dir", required=True, help="the --out-dir of p3_train.py")
    p.add_argument("--epoch", type=int, default=0, help="default: the best epoch of training_summary.json")
    p.add_argument("--split", required=True, choices=["val", "test"])
    p.add_argument("--template", default="real", choices=["real", "off", "shuffled"])
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument(
        "--seed", type=int, default=0, help="donor draws for --template shuffled and the reconstruction"
    )
    p.add_argument("--feature-cache", default="/tmp/foldrecall-feats")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--max-chains", type=int, default=0, help="smoke tests only: the first n chains of the split"
    )
    p.add_argument(
        "--shuffle-sequence",
        action="store_true",
        help="causal test: each chain's residues shuffled once (seeded by [seed, chain index], composition kept), "
        "predicted with the template off; tag 'shufseq'",
    )
    return p.parse_args(argv)


def load_base(summary: dict, args: argparse.Namespace) -> fl.OlmoEncoder:
    """OLMo base (no LoRA) with the run's init, the weights checked against the run's fingerprint, then the adapter."""
    enc = fl.OlmoEncoder.load(
        summary["olmo_id"],
        init=summary["init"],
        read_twice=summary["read_twice"],
        device=args.device,
        lora=False,
        seed=summary["seed"],
    )
    if summary.get("base_fingerprint") and fl.weights_fingerprint(enc.model) != summary["base_fingerprint"]:
        raise RuntimeError("the base weights do not match the run's fingerprint")
    return enc


def reconstruct_one(job: tuple[np.ndarray, np.ndarray | None, int]) -> np.ndarray:
    prob, tprob, seed = job
    ca, _ = fold3.reconstruct(prob, tprob, seed=seed)
    return ca


def shuffled_copy(chain: dict, index: int, seed: int) -> dict:
    """The chain with its residues permuted once, the permutation seeded by [seed, index] (the index in the split file),
    so every arm sees the same shuffle. Composition is kept; the id and the TRUE coordinates are kept."""
    order = np.random.default_rng([seed, index]).permutation(len(chain["seq"]))
    return {**chain, "seq": "".join(chain["seq"][k] for k in order)}


def run(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "done":
        raise SystemExit("the training run is not finished (training_summary.json status is not 'done')")
    epoch = args.epoch or int(summary["best_epoch"])
    epoch_dir = run_dir / f"epoch_{epoch:02d}"
    if not (epoch_dir / "DONE").exists():
        raise SystemExit(f"{epoch_dir} is not a complete epoch")
    if summary["template"] == "none" and args.template != "off":
        raise SystemExit("this run was trained without a template channel: use --template off")
    data = Path(args.data_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arm = summary["arm"]
    chains = fl.load_chains(data, args.split)
    if args.shuffle_sequence:
        if args.template != "real":
            print(
                "note: --shuffle-sequence runs with the template off (the template is from the original sequence)",
                flush=True,
            )
        args.template = "off"
    if args.max_chains:
        chains = chains[: args.max_chains]
    if args.shuffle_sequence:
        chains = [shuffled_copy(c, i, args.seed) for i, c in enumerate(chains)]
    train_pool = fl.load_chains(data, "train")
    pool = fl.pool_arrays(train_pool)

    kind = summary["encoder"]
    bridge = None
    if kind == "bridge":
        esm = fl.ESM2Encoder.load(summary["esm_id"], args.device, Path(args.feature_cache) / "esm2_t33_650M")
        feats = esm.features([(c["chain_id"], c["seq"]) for c in chains])
        frozen_feats = fl.FrozenFeatures(feats, {c["chain_id"]: c["seq"] for c in chains})
        d_plm = next(iter(feats.values())).shape[1]
        del esm
        enc = load_base(summary, args)
        from peft import PeftModel

        enc.model = PeftModel.from_pretrained(enc.model, str(epoch_dir / "adapter"))
        enc.model.eval()
        projector = fl.BridgeProjector(d_plm, enc.model.get_base_model().config.hidden_size).to(args.device)
        projector.load_state_dict(torch.load(epoch_dir / "projector.pt", map_location=args.device))
        projector.eval()
        bridge = ChainEncoder("bridge", frozen_feats, enc, projector)
        frozen = None
        encoder = None
        d_in = enc.model.get_base_model().config.hidden_size
    elif kind == "esm":
        esm = fl.ESM2Encoder.load(summary["esm_id"], args.device, Path(args.feature_cache) / "esm2_t33_650M")
        feats = esm.features([(c["chain_id"], c["seq"]) for c in chains])
        frozen = fl.FrozenFeatures(feats, {c["chain_id"]: c["seq"] for c in chains})
        encoder = None
        d_in = next(iter(feats.values())).shape[1]
    else:
        enc = load_base(summary, args)
        from peft import PeftModel

        enc.model = PeftModel.from_pretrained(enc.model, str(epoch_dir / "adapter"))
        enc.model.eval()
        encoder = enc
        frozen = None
        d_in = enc.model.get_base_model().config.hidden_size
    head = fl.build_head(d_in).to(args.device)
    head.load_state_dict(torch.load(epoch_dir / "head.pt", map_location=args.device))
    head.eval()

    tsrc = None
    if args.template != "off" and summary["template"] == "dropout":
        templates_dir = data / "templates"
        coords = fl.CoordLookup(
            data / "coords_train.npz", templates_dir / "coords_train_unreduced_nodate.npz"
        )
        hits = data / ("hits_val.csv" if args.split == "val" else "hits_test.csv")
        tsrc = fl.TemplateSource(hits, coords)
    rng = np.random.default_rng([args.seed, 17])

    def template_pair(chain: dict) -> tuple[np.ndarray, np.ndarray]:
        if tsrc is None:
            n = len(chain["seq"])
            return np.full((n, n), -1, dtype=np.int16), np.zeros(2, dtype=np.float32)
        bins, scal = tsrc.inputs(chain["chain_id"], chain["seq"], chain.get("pdb_id"))
        if args.template == "shuffled":
            bins = tsrc.shuffled(
                chain["chain_id"],
                bins,
                len(chain["seq"]),
                str(chain.get("c30", "")),
                {"ids": pool["ids"], "length": pool["length"], "c30": pool["c30"]},
                rng,
            )
        return bins, scal

    order = sorted(range(len(chains)), key=lambda i: len(chains[i]["seq"]))
    probs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with torch.no_grad():
        for start in range(0, len(order), args.batch):
            batch = [chains[i] for i in order[start : start + args.batch]]
            if bridge is not None:
                h, real = bridge.batch(batch, args.device)
            elif frozen is not None:
                h, real = frozen.batch([c["chain_id"] for c in batch], args.device)
            else:
                h, real = encoder.forward([c["seq"] for c in batch])
            pairs = [template_pair(c) for c in batch]
            tb = ts = None
            if summary["template"] == "dropout":  # a template-trained head always gets the channel
                off = args.template == "off"
                tb, ts = template_arrays(
                    [p[0] for p in pairs],
                    [p[1] for p in pairs],
                    np.full(len(batch), off),
                    h.shape[1],
                    args.device,
                )
            logits, tors = head(h, real, tb, ts)
            for row, chain in enumerate(batch):
                n = len(chain["seq"])
                probs[chain["chain_id"]] = fl.predict_chain_maps(
                    logits[row, :, :n, :n], tors[row, : n - 3], n
                )
    if tsrc is not None:
        print("template counts:", tsrc.counts, flush=True)

    ids = [c["chain_id"] for c in chains]
    jobs = [(probs[c][0], probs[c][1], args.seed) for c in ids]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as ex:
        cas = list(ex.map(reconstruct_one, jobs, chunksize=1))

    strata = {}
    with open(data / f"strata_{args.split}.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            strata[row["chain_id"]] = row["stratum"]
    own = {}
    if args.shuffle_sequence:
        own_path = out / f"pred_{arm}_off_{args.split}.npz"
        if own_path.exists():
            with np.load(own_path) as archive:
                own = {k: archive[k] for k in archive.files}
        else:
            print(f"note: {own_path.name} is absent: tm_full_vs_own is left empty", flush=True)
    rows = []
    ca_out = {}
    for chain, ca in zip(chains, cas, strict=True):
        cid = chain["chain_id"]
        true = chain["coords"]
        prob = probs[cid][0]
        ca_out[cid] = ca.astype(np.float32)
        row = {
            "chain_id": cid,
            "length": len(chain["seq"]),
            "tm_full": fold3.tm_score(ca, true, norm="full"),
            "tm_resolved": fold3.tm_score(ca, true, norm="resolved"),
            "lddt": fold3.lddt_ca(ca, true),
            "contact_precision": fold3.contact_precision(prob, true),
            "stratum": strata.get(cid, ""),
            "c30": chain.get("c30", ""),
        }
        if args.shuffle_sequence:
            row["tm_full_vs_true"] = row["tm_full"]
            row["tm_resolved_vs_true"] = row["tm_resolved"]
            row["tm_full_vs_own"] = (
                fold3.tm_score(ca, own[cid], norm="full")
                if cid in own and np.isfinite(own[cid][:, 0]).all()
                else ""
            )
        rows.append(row)
    tag = f"{arm}_shufseq_{args.split}" if args.shuffle_sequence else f"{arm}_{args.template}_{args.split}"
    np.savez_compressed(out / f"pred_{tag}.npz", **ca_out)
    with open(out / f"pred_{tag}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "run_dir": str(run_dir),
        "epoch": epoch,
        "arm": arm,
        "template_mode": args.template,
        "split": args.split,
        "n_chains": len(rows),
        "reconstruction_seed": args.seed,
        "workers": args.workers,
        "shuffle_sequence": bool(args.shuffle_sequence),
    }
    (out / f"pred_{tag}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    finite = [r["tm_full"] for r in rows]
    print(
        json.dumps(
            {
                **meta,
                "tm_full_mean": float(np.mean(finite)),
                "contact_precision_mean": float(np.nanmean([r["contact_precision"] for r in rows])),
            }
        ),
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse(argv))


if __name__ == "__main__":
    raise SystemExit(main())
