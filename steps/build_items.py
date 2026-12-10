"""Build and print the benchmark items. Run once; the outputs are frozen (see PROTOCOL.md).

Usage: build_items.py <n_dev> <n_test_per_stratum> <seed> [out_dir_name]
"""

import json
import os
import pathlib
import sys

import pandas as pd

from foldrecall import data

D = pathlib.Path(os.environ["FOLDRECALL_DATA"])
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
out = R / (sys.argv[4] if len(sys.argv) > 4 else "items")
out.mkdir(parents=True, exist_ok=True)
n_dev, n_test, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])

df = data.read_table(str(D / "Tsuboyama2023_Dataset2_Dataset3_20230416.csv"))
dom = data.domain_table(df)
elig = dom["eligible"]
print(
    "true wild types:",
    len(dom),
    "| eligible:",
    int(elig.sum()),
    "| natural",
    int((elig & (dom["stratum"] == "natural")).sum()),
    "designed",
    int((elig & (dom["stratum"] == "designed")).sum()),
)
print(
    "ambiguous sequences:",
    int((dom["n_seq_variants"] > 1).sum()),
    "| wild-type dG:",
    dom["dg_wt"].describe().round(2).to_dict(),
)
s = data.singles(df, dom)
print("labelled single substitutions:", len(s), s["cls"].value_counts().to_dict())
sel = data.select(dom, s, n_dev=n_dev, n_test_per_stratum=n_test, seed=seed, salt=f"fr{seed}")
it = sel.items
print(it.groupby(["split", "stratum", "kind"]).size().unstack().to_string())
print(
    "domains:",
    it.groupby("split")["domain"].nunique().to_dict(),
    "| units:",
    it.groupby("split")["unit"].nunique().to_dict(),
)
wt = it[it["kind"] == "wt"]
print("length quartiles:", wt["length"].quantile([0, 0.25, 0.5, 0.75, 1]).to_dict())
pr = it[it["kind"].isin(["broken", "tolerated"])]
print("dg by class:\n", pr.groupby("kind")["dg"].describe().round(2).to_string())
print("new amino acid by class:\n", pd.crosstab(pr["mutation"].str[-1], pr["kind"]).T.to_string())
hyd = set("AVILMFWC")
wt_hyd = pd.Series([m[0] in hyd for m in pr["mutation"]], index=pr.index)
print(
    "wild-type residue hydrophobic fraction by class:", wt_hyd.groupby(pr["kind"]).mean().round(3).to_dict()
)
it.to_csv(out / "items_private.csv", index=False)  # with ground truth
it[["item_id", "seq", "length"]].to_csv(out / "items_public.csv", index=False)  # what models may see
json.dump({"seed": seed, "n_dev": n_dev, "n_test_per_stratum": n_test}, open(out / "selection.json", "w"))
print("wrote", out)
