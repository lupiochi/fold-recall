"""Arm S: fold the structure-engine inputs with one engine and one setting.

    python scripts/run_struct_engines.py --engine esmfold --items <struct_public.csv> --out <dir>/pred_esmfold_default.npz
    python scripts/run_struct_engines.py --engine esmfold --config fp16_esm --ids <ids.txt> --items ... --out ...
    python scripts/run_struct_engines.py --engine cfef2 --cf-bin <.../cf-ef2> --weights-dir <.../weights> --items ... --out ...

Output: an npz with ca_<item_id> (L x 3 C-alpha) and plddt_<item_id> (L, 0-100; NaN for a residue with no
atoms). Resumable: items already in the output are skipped."""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from foldrecall import struct_engines as se

CONFIGS = ("default", "fp16_esm", "repeat", "padded")
CF_MODEL = "ef2-fast-600m"


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def read_items(
    path: str, ids: set[str] | None, controls: set[str] | None, limit: int | None
) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if ids is not None:
        rows = [r for r in rows if r["item_id"] in ids]
    if controls is not None:
        rows = [r for r in rows if r["control"] in controls]
    rows.sort(key=lambda r: (len(r["seq"]), r["item_id"]))
    return rows[:limit] if limit else rows


def load_done(out: Path) -> dict[str, np.ndarray]:
    return {k: v for k, v in np.load(out).items()} if out.exists() else {}


def save(out: Path, done: dict[str, np.ndarray]) -> None:
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, **done)
    tmp.replace(out)


class ESMFoldEngine:
    """ESMFold v1 with the same forward pass as scripts/p3_esmfold.py. Only the CA slot and the per-residue pLDDT are kept."""

    def __init__(self, device: str, cache_dir: str, config: str, mask_token: str) -> None:
        import torch

        from foldrecall import baselines as bl

        self.torch = torch
        self.device = device
        self.config = config
        self.mask_token = mask_token
        self.model, self.tok, self.meta = bl.load_esmfold(device, cache_dir)
        if config == "fp16_esm":
            self.model.esm.half()  # the ESM-2 branch cast to fp16 as the released code does; recorded below
        self.meta.update(
            config=config,
            mask_token=mask_token,
            esm_dtype=sorted({str(p.dtype) for p in self.model.esm.parameters()}),
        )
        self.x_id = int(self.tok.convert_tokens_to_ids("X"))  # 20 for this tokenizer (unk is 26)
        self.mask_id = int(self.tok.mask_token_id)  # 22 for this tokenizer

    def encode(self, seqs: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Token ids and attention mask. Residues written as X are either the X token (id self.x_id) or the masked-LM
        token (self.mask_id), as registered with --mask-token; every other letter must be one of the 20 standard residues."""
        enc = self.tok(seqs, return_tensors="pt", add_special_tokens=False, padding=True)
        ids, mask = enc["input_ids"].clone(), enc["attention_mask"]
        for i, seq in enumerate(seqs):
            if int(mask[i].sum()) != len(seq):
                raise se.StructError(f"tokenised to {int(mask[i].sum())} tokens for {len(seq)} residues")
            x_pos = [j for j, c in enumerate(seq) if c == "X"]
            if x_pos and not bool((ids[i, x_pos] == self.x_id).all()):
                raise se.StructError("an X residue did not tokenise to the X token")
            if self.mask_token == "<mask>" and x_pos:
                ids[i, x_pos] = self.mask_id
        return ids.to(self.device), mask.to(self.device)

    def fold(self, items: list[tuple[str, str]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        torch = self.torch
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if self.config == "padded":
            ids, mask = self.encode([s for _, s in items])
            with torch.inference_mode():
                res = self.model(ids, attention_mask=mask)
            for i, (cid, seq) in enumerate(items):
                out[cid] = self._unpack(res, i, len(seq))
            return out
        for cid, seq in items:
            ids, mask = self.encode([seq])
            with torch.inference_mode():
                res = self.model(ids)
            out[cid] = self._unpack(res, 0, len(seq))
        return out

    def _unpack(self, res, i: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        ca = res.positions[-1, i, :length, 1, :].float().cpu().numpy()
        plddt = res.plddt[i, :length].float().cpu().numpy()
        exists = res.atom37_atom_exists[i, :length].float().cpu().numpy()
        has_atoms = exists.sum(1) > 0
        per = np.full(length, np.nan)
        per[has_atoms] = (plddt * exists).sum(1)[has_atoms] / exists.sum(1)[has_atoms]
        if np.nanmax(per) <= 1.0 + 1e-6:
            per = per * 100.0
        se.check_consecutive_ca(ca)
        return ca.astype(np.float32), per.astype(np.float32)


class CfEf2Engine:
    """colabfold-cuda `cf-ef2` in batch mode: one process per chunk, the weights uploaded once per process."""

    def __init__(self, cf_bin: str, weights_dir: str, workdir: str, chunk: int) -> None:
        self.cf_bin = cf_bin
        self.weights_dir = weights_dir
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.chunk = chunk
        self.meta = {"engine": "cf-ef2", "model": CF_MODEL, "binary": cf_bin, "weights_dir": weights_dir}

    def fold(self, items: list[tuple[str, str]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for start in range(0, len(items), self.chunk):
            part = items[start : start + self.chunk]
            batch = self.workdir / f"batch_{part[0][0]}.txt"
            lines = []
            for cid, seq in part:
                lines.append(f"{self.workdir / (cid + '.pdb')} --sequence={seq}")
            batch.write_text("\n".join(lines) + "\n", encoding="utf-8")
            cmd = [
                self.cf_bin,
                f"--batch={batch}",
                f"--model={CF_MODEL}",
                f"--weights-dir={self.weights_dir}",
            ]
            subprocess.run(
                cmd, check=True, timeout=3600, stdin=subprocess.DEVNULL, capture_output=True, text=True
            )
            for cid, seq in part:
                pdb = (self.workdir / (cid + ".pdb")).read_text(encoding="utf-8")
                ca, plddt = se.parse_pdb_ca(pdb, len(seq))
                se.check_consecutive_ca(ca)
                out[cid] = (ca, plddt)
        return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", required=True, choices=("esmfold", "cfef2"))
    ap.add_argument("--items", required=True, help="struct_public.csv: item_id, control, seq")
    ap.add_argument("--out", required=True, help="output npz (resumable)")
    ap.add_argument("--config", default="default", choices=CONFIGS)
    ap.add_argument(
        "--mask-token",
        default="X",
        choices=se.MASK_TOKEN_CHOICES,
        help='"X" (token 20) or "<mask>" (token 22); the choice is registered before the run',
    )
    ap.add_argument("--controls", default="", help="comma list of control types to run (default: all)")
    ap.add_argument("--ids", default="", help="file with item ids to run (one per line)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=8, help="padded config only")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-dir", default=str(Path.home() / ".cache" / "huggingface" / "hub"))
    ap.add_argument("--cf-bin", default="")
    ap.add_argument("--weights-dir", default="")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--chunk", type=int, default=50)
    args = ap.parse_args(argv)

    if args.engine == "cfef2" and args.config != "default":
        print("ERROR: cfef2 runs the default configuration only", file=sys.stderr)
        return 2
    ids = None
    if args.ids:
        with open(args.ids, encoding="utf-8") as handle:
            ids = {line.strip() for line in handle if line.strip()}
    controls = set(args.controls.split(",")) if args.controls else None
    rows = read_items(args.items, ids, controls, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)
    todo = [(r["item_id"], r["seq"]) for r in rows if f"ca_{r['item_id']}" not in done]
    print(
        f"{now()} {args.engine}/{args.config}: {len(rows)} items, {len(rows) - len(todo)} done, {len(todo)} to fold",
        flush=True,
    )
    if not todo:
        return 0
    if args.engine == "esmfold":
        engine: ESMFoldEngine | CfEf2Engine = ESMFoldEngine(
            args.device, args.cache_dir, args.config, args.mask_token
        )
        meta = engine.meta
    else:
        if not (args.cf_bin and args.weights_dir and args.workdir):
            print("ERROR: cfef2 needs --cf-bin, --weights-dir and --workdir", file=sys.stderr)
            return 2
        engine = CfEf2Engine(args.cf_bin, args.weights_dir, args.workdir, args.chunk)
        meta = engine.meta
    out.with_name(out.stem + "_meta.json").write_text(
        json.dumps(meta, indent=1, default=str) + "\n", encoding="utf-8"
    )
    if args.engine == "cfef2":
        step = args.chunk
    elif args.config == "padded":
        step = args.batch_size
    else:
        step = 1
    started, n_new, since_save = time.time(), 0, 0
    for start in range(0, len(todo), step):
        chunk = todo[start : start + step]
        for cid, (ca, plddt) in engine.fold(chunk).items():
            done[f"ca_{cid}"], done[f"plddt_{cid}"] = ca, plddt
            n_new += len(chunk)
            since_save += len(chunk)
        if since_save >= args.save_every:
            save(out, done)
            since_save = 0
            print(
                f"{now()} {n_new} new, {len(done) // 2} done, {(time.time() - started) / n_new:.2f} s per item",
                flush=True,
            )
    save(out, done)
    print(
        f"{now()} finished: {len(done) // 2} items in {out}, {(time.time() - started) / max(n_new, 1):.2f} s per item",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
