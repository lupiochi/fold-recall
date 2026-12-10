"""Claude masking test: choose the pairs and write the masked items that are sent (PROTOCOL.md).

    python scripts/build_claude_mask_items.py --items-private <items_private.csv>
        --clusters <Single_DMS_list.csv> --mask-public <items_mask_public.csv>
        --mask-private <items_mask_private.csv> --out-dir <dir>

One test pair per corrected unit (`part2.claude_mask_pairs`), both variants, each in four masked forms. Writes
claude_mask_pairs.csv, items_cmask_public.csv (item_id, seq, length: the only file a request is built from)
and items_cmask_private.csv (matching rows of items_mask_private.csv, for the analysis only) in <dir>.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from foldrecall import finetune as ft
from foldrecall import openarm, part2


def build(
    items_private: str, clusters: str, mask_public: str, mask_private: str, out_dir: str
) -> dict[str, pd.DataFrame]:
    items = pd.read_csv(items_private)
    cl = pd.read_csv(clusters, usecols=["name", "WT_cluster"], dtype=str)
    pairs = openarm.test_pairs(items, cl.set_index("name")["WT_cluster"])
    chosen = part2.claude_mask_pairs(pairs)
    variants = set(chosen["id_tol"]) | set(chosen["id_brk"])
    public, private = pd.read_csv(mask_public), pd.read_csv(mask_private)
    if set(private["base_item_id"]) != set(
        items.loc[(items["split"] == "test") & items["kind"].isin(["broken", "tolerated"]), "item_id"]
    ):
        raise ft.FinetuneError("the masked-item table is not the one of the 400 test variants")
    private = private[private["base_item_id"].isin(variants)].reset_index(drop=True)
    public = public[public["item_id"].isin(set(private["mask_id"]))].reset_index(drop=True)
    if len(public) != 4 * len(variants) or len(variants) != 2 * len(chosen):
        raise ft.FinetuneError(
            f"{len(public)} masked items for {len(variants)} variants of {len(chosen)} pairs"
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chosen[["pair_id", "domain", "unit", "unit_corrected", "id_tol", "id_brk", "provenance"]].to_csv(
        out / "claude_mask_pairs.csv", index=False
    )
    public.to_csv(out / "items_cmask_public.csv", index=False)
    private.to_csv(out / "items_cmask_private.csv", index=False)
    return {"pairs": chosen, "public": public, "private": private}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("items-private", "clusters", "mask-public", "mask-private", "out-dir"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args(argv)
    try:
        out = build(args.items_private, args.clusters, args.mask_public, args.mask_private, args.out_dir)
    except ft.FinetuneError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        f"{len(out['pairs'])} pairs (one per corrected unit), {len(out['pairs']) * 2} variants, "
        f"{len(out['public'])} masked items in {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
