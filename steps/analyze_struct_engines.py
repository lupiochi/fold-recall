"""Arm S: the registered tests of the structure-engine study, from the prediction files.

    python scripts/analyze_struct_engines.py --private <p3>/struct/items_struct_private.csv
        --pred-dir <p3>/struct/pred --out-dir results/tables

Reads pred_esmfold_default.npz, pred_cfef2_default.npz when present, and the noise-floor files; writes the
struct_* CSV tables. The tests are in foldrecall.struct_engines.analyse; this script only reads and writes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from foldrecall import struct_engines as se

ENGINE_FILES = {"esmfold": "pred_esmfold_default.npz", "cfef2": "pred_cfef2_default.npz"}
FLOOR_FILES = {setting: f"pred_esmfold_{setting}.npz" for setting in se.FLOOR_SETTINGS}


def load_preds(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """item_id -> (C-alpha, pLDDT) from a runner's npz (keys ca_<id> and plddt_<id>)."""
    with np.load(path) as data:
        keys = list(data.keys())
        out = {}
        for key in keys:
            if key.startswith("ca_"):
                cid = key[3:]
                out[cid] = (data[key], data[f"plddt_{cid}"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--private", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-dir", default="results/tables")
    ap.add_argument("--n-boot", type=int, default=se.N_BOOT)
    ap.add_argument("--n-mc", type=int, default=se.N_MC)
    args = ap.parse_args(argv)
    private = pd.read_csv(args.private)
    pred_dir = Path(args.pred_dir)
    engines = {name: load_preds(pred_dir / f) for name, f in ENGINE_FILES.items() if (pred_dir / f).exists()}
    if not engines:
        print(f"ERROR: no engine prediction file in {pred_dir}", file=sys.stderr)
        return 1
    floor = {name: load_preds(pred_dir / f) for name, f in FLOOR_FILES.items() if (pred_dir / f).exists()}
    try:
        tables = se.analyse(private, engines, floor=floor, n_boot=args.n_boot, n_mc=args.n_mc)
    except se.StructError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    verdicts = tables["struct_verdict"]
    print(f"engines: {sorted(engines)}; noise-floor settings: {sorted(floor)}")
    print(verdicts.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
