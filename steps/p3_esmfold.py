"""Part 3: run ESMFold v1 on the chains of a split and keep the C-alpha trace and the per-residue pLDDT.

    python scripts/p3_esmfold.py --chains <p3>/chains_val.csv --out <p3>/esmfold_val.npz
        [--limit N] [--cache-dir <hub>]

One sequence per forward pass, no padding, released checkpoint (`baselines.load_esmfold`); only validation and
test chains. A chain whose consecutive C-alpha distances are not about 3.8 A is refused. Resumable.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_CACHE = str(Path.home() / ".cache" / "huggingface" / "hub")


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chains", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-every", type=int, default=100)
    args = ap.parse_args(argv)

    import torch

    from foldrecall import baselines as bl

    with open(args.chains, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda r: (int(r["length"]), r["chain_id"]))
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.out)
    done: dict[str, np.ndarray] = {}
    if out.exists():
        done = {k: v for k, v in np.load(out).items()}
    print(f"{now()} loading ESMFold; {len(rows)} chains, {len(done) // 2} already done", flush=True)
    model, tokenizer, meta = bl.load_esmfold(args.device, args.cache_dir)
    (out.parent / f"{out.stem}_model.json").write_text(
        json.dumps(meta, indent=1, default=str) + "\n", encoding="utf-8"
    )
    started = time.time()
    n_new = 0
    for row in rows:
        cid = row["chain_id"]
        if f"ca_{cid}" in done:
            continue
        seq = row["seq"]
        enc = tokenizer([seq], return_tensors="pt", add_special_tokens=False)["input_ids"].to(args.device)
        if enc.shape != (1, len(seq)):
            raise RuntimeError(f"{cid}: tokenised to {tuple(enc.shape)} for {len(seq)} residues")
        with torch.inference_mode():
            res = model(enc)
        ca = res.positions[-1, 0, :, 1, :].float().cpu().numpy()  # atom14 slot 1 is CA
        plddt = res.plddt[0].float().cpu().numpy()
        exists = res.atom37_atom_exists[0].float().cpu().numpy()
        per = (plddt * exists).sum(1) / np.maximum(exists.sum(1), 1)
        if per.max() <= 1.0 + 1e-6:
            per = per * 100.0  # the scale is measured, not assumed
        step = np.linalg.norm(np.diff(ca, axis=0), axis=1)
        if not np.isfinite(ca).all() or not 3.5 < float(np.median(step)) < 4.1:
            raise RuntimeError(f"{cid}: consecutive C-alpha distances have median {np.median(step):.2f} A")
        done[f"ca_{cid}"], done[f"plddt_{cid}"] = ca.astype(np.float32), per.astype(np.float32)
        n_new += 1
        if n_new % args.save_every == 0:
            np.savez(out, **done)
            print(
                f"{now()} {n_new} new, {len(done) // 2} of {len(rows)} done, "
                f"{(time.time() - started) / n_new:.2f} s per chain",
                flush=True,
            )
    np.savez(out, **done)
    print(f"{now()} finished: {len(done) // 2} chains in {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
