"""Build the inputs of the composition control: three residue shuffles of each TEST variant.

    python scripts/build_p2_shuffle_items.py --items <items_private.csv> --out-dir <dir> [--split dev]

Shuffles ("-s1" to "-s3") keep composition and length and destroy order. Writes items_shuf_public.csv (the
only file a model run reads) and items_shuf_private.csv (analysis only); --split dev uses the development
variants."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from foldrecall import finetune as ft
from foldrecall import openmodels as om


def build(items_path: str, out_dir: str, split: str = "test") -> tuple[pd.DataFrame, pd.DataFrame]:
    if split not in ("test", "dev"):
        raise ft.FinetuneError(f"split must be 'test' or 'dev', got {split!r}")
    items = pd.read_csv(items_path)
    variants = items[(items["split"] == split) & items["kind"].isin(["broken", "tolerated"])]
    if variants.empty:
        raise ft.FinetuneError(f"no broken or tolerated variant in split {split!r} of {items_path}")
    public, private = [], []
    for row in variants.itertuples():
        for which, seq in ft.shuffled_variants(row.item_id, row.seq).items():
            if Counter(seq) != Counter(row.seq) or set(seq) - om.AA20:
                raise ft.FinetuneError(f"{row.item_id}-{which}: not a permutation of the variant's residues")
            shuf_id = f"{row.item_id}-{which}"
            public.append({"item_id": shuf_id, "seq": seq, "length": len(seq)})
            private.append(
                {
                    "shuf_id": shuf_id,
                    "base_item_id": row.item_id,
                    "which": which,
                    "domain": row.domain,
                    "unit": row.unit,
                    "kind": row.kind,
                    "pair": row.pair,
                }
            )
    public_df, private_df = pd.DataFrame(public), pd.DataFrame(private)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    public_df.to_csv(out / "items_shuf_public.csv", index=False)
    private_df.to_csv(out / "items_shuf_private.csv", index=False)
    return public_df, private_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--items", required=True, help="items_private.csv")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--split",
        default="test",
        choices=("test", "dev"),
        help="dev: the development variants, for smoke tests of the code only",
    )
    args = parser.parse_args(argv)
    try:
        public, private = build(args.items, args.out_dir, args.split)
    except ft.FinetuneError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        f"wrote {len(public)} shuffled items for {private['base_item_id'].nunique()} {args.split} variants "
        f"({private.groupby('which').size().to_dict()}) in {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
