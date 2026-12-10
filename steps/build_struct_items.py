"""Arm S: the structure-engine inputs for the 200 test pairs.

    FOLDRECALL_RUNS=<runs> FOLDRECALL_DATA=<data> python scripts/build_struct_items.py \
        --items <runs>/items_v3/items_private.csv --public <runs>/items_v3/items_public.csv \
        --out-dir <p3>/struct

Reads the PRIVATE item file (only this builder and the analysis read it; no engine does) and writes
items_struct_public.csv (the only file an engine reads) and items_struct_private.csv (the key). Refuses to
write if public and private sequences differ, if a variant is not the wild type plus its mutation, or if the
no-effect null does not tie at 0.5 on every pair. """

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

from foldrecall import openarm
from foldrecall import struct_engines as se


def build(items_private: str, items_public: str, out_dir: str) -> dict[str, int]:
    items = pd.read_csv(items_private)
    public_seq = pd.read_csv(items_public).set_index("item_id")["seq"]
    test = items[items["split"] == "test"]
    clusters = pd.read_csv(_data_path("Single_DMS_list.csv"), usecols=["name", "WT_cluster"], dtype=str)
    pairs = openarm.test_pairs(items, clusters.set_index("name")["WT_cluster"])
    if len(pairs) != 200 or pairs["unit_corrected"].nunique() != 96:
        raise se.StructError(
            f"expected 200 pairs in 96 corrected units, got {len(pairs)} in "
            f"{pairs['unit_corrected'].nunique()}"
        )
    dom = pairs[["domain", "unit_corrected", "provenance"]].drop_duplicates("domain").set_index("domain")
    base = test[test["kind"].isin(["broken", "tolerated", "wt"])].copy()
    if base["domain"].map(dom["unit_corrected"]).isna().any():
        raise se.StructError("a test row has no corrected unit")
    base["unit_corrected"] = base["domain"].map(dom["unit_corrected"])
    base["provenance"] = base["domain"].map(dom["provenance"])
    base["pair_id"] = base["domain"] + "#" + base["pair"].astype(str)
    base.loc[base["kind"] == "wt", "pair_id"] = None
    base.loc[base["kind"] == "wt", "pair"] = -1
    private_seq = base.set_index("item_id")["seq"]
    mismatch = [i for i in private_seq.index if public_seq.get(i) != private_seq[i]]
    if mismatch:
        raise se.StructError(f"{len(mismatch)} sequences differ between the public and private item files")
    wild = dict(
        zip(base.loc[base["kind"] == "wt", "domain"], base.loc[base["kind"] == "wt", "seq"], strict=True)
    )
    public, private = se.build_items(base, wild)
    # no-effect null on the variant pairs (needs the mutation of both members of every pair)
    pair_tab = se.pair_table(private)
    se.null_outcomes(pair_tab)
    counts = se.control_counts(public)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    public.to_csv(out / "items_struct_public.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    private.to_csv(out / "items_struct_private.csv", index=False)
    return counts


def _data_path(name: str) -> str:
    import os

    data = os.environ.get("FOLDRECALL_DATA")
    if not data:
        raise se.StructError("FOLDRECALL_DATA is not set")
    return str(Path(data) / name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True, help="items_private.csv (read here and by the analysis only)")
    ap.add_argument("--public", required=True, help="items_public.csv, to check the sequences")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    try:
        counts = build(args.items, args.public, args.out_dir)
    except (se.StructError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"wrote {sum(counts.values())} engine inputs to {args.out_dir}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
