"""Write a PUBLIC item file (item_id, seq, length only) for a subset of items.

Usage: make_subset.py <split> <n_domains_per_stratum> <out_csv> [--wt-only]
The choice is by domain name order, never by anything a model said.
"""

import csv
import os
import pathlib
import sys

import pandas as pd

R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
split, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
wt_only = "--wt-only" in sys.argv
it = pd.read_csv(R / "items_v3" / "items_private.csv")
it = it[it["split"] == split]
chosen = []
for stratum in ("natural", "designed"):
    doms = sorted(it[it["stratum"] == stratum]["domain"].unique())
    chosen += doms[:n]
sub = it[it["domain"].isin(chosen)]
if wt_only:
    sub = sub[sub["kind"] == "wt"]
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["item_id", "seq", "length"])
    for _, r in sub.iterrows():
        w.writerow([r["item_id"], r["seq"], int(r["length"])])
print("domains:", chosen, "| items:", len(sub))
