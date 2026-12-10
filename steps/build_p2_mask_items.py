"""Part 2: the inputs of the masking test.

    python scripts/build_p2_mask_items.py --items <items_private.csv> --out-dir <dir> [--split dev]

For each of the 400 TEST variants: the sequence with the substituted residue replaced by X ("-p") and with
each of three other residues, at least 3 positions away and drawn by a generator keyed on the item id,
replaced by X ("-q1" to "-q3"). Writes items_mask_public.csv (item_id, seq, length: the only file a model run
reads) and items_mask_private.csv (1-based positions, for the analysis, never for a prompt). The private item
file is read because the position comes from the mutation name.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from foldrecall import data
from foldrecall import finetune as ft


def build(items_path: str, out_dir: str, split: str = "test") -> tuple[pd.DataFrame, pd.DataFrame]:
    if split not in ("test", "dev"):
        raise ft.FinetuneError(f"split must be 'test' or 'dev', got {split!r}")
    items = pd.read_csv(items_path)
    variants = items[(items["split"] == split) & items["kind"].isin(["broken", "tolerated"])]
    public, private = [], []
    for row in variants.itertuples():
        match = data.SUB.match(str(row.mutation))
        if match is None:
            raise ft.FinetuneError(f"{row.item_id}: mutation {row.mutation!r} is not a single substitution")
        wt_aa, pos, new_aa = match.group(1), int(match.group(2)), match.group(3)
        if not 0 < pos <= len(row.seq) or row.seq[pos - 1] != new_aa:
            raise ft.FinetuneError(f"{row.item_id}: position {pos} does not hold {new_aa} in the variant")
        for which, seq in ft.masked_variants(row.item_id, row.seq, pos - 1).items():
            mask_id = f"{row.item_id}-{which}"
            public.append({"item_id": mask_id, "seq": seq, "length": len(seq)})
            private.append(
                {
                    "mask_id": mask_id,
                    "base_item_id": row.item_id,
                    "which": which,
                    "domain": row.domain,
                    "unit": row.unit,
                    "kind": row.kind,
                    "pair": row.pair,
                    "position": pos,
                    "wt_aa": wt_aa,
                    "new_aa": new_aa,
                }
            )
    public_df, private_df = pd.DataFrame(public), pd.DataFrame(private)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    public_df.to_csv(out / "items_mask_public.csv", index=False)
    private_df.to_csv(out / "items_mask_private.csv", index=False)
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
        f"wrote {len(public)} masked items for {private['base_item_id'].nunique()} {args.split} variants "
        f"({private.groupby('which').size().to_dict()}) in {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
