"""Accuracy of the reference methods with unit-level intervals (no model outputs involved).

Usage: report_baselines.py <items_folder> <baselines_folder>   (env FOLDRECALL_RUNS)
Reads items_private.csv and baselines.csv; prints the table and writes
<baselines_folder>/baseline_accuracy.json.
"""

import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from foldrecall import analysis, stats

R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
ITEMS, BASE = sys.argv[1], sys.argv[2]  # e.g. items_v3 baselines_v3
items = pd.read_csv(R / ITEMS / "items_private.csv")
base = pd.read_csv(R / BASE / "baselines.csv").set_index("item_id")
pairs = analysis.pair_table(items)
test = pairs[pairs["split"] == "test"].reset_index(drop=True)
methods = [
    "esm2_pll",
    "esmfold_plddt",
    "hydrophobic_moment",
    "esm2_llr_wt",
    "blosum62",
    "kd_delta",
    "mut_identity",
]
rows = []
for m in methods:
    for label, sub in (
        ("all", test),
        ("natural", test[test["stratum"] == "natural"]),
        ("designed", test[test["stratum"] == "designed"]),
    ):
        sub = sub.reset_index(drop=True)
        sc = analysis.score_pairs(sub, base[m])
        rows.append({"method": m, "subset": label, **analysis.accuracy_row(sub, sc)})
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(
    df[
        [
            "method",
            "subset",
            "n_pairs",
            "n_units",
            "mean",
            "ci_low",
            "ci_high",
            "unit_q1",
            "unit_median",
            "unit_q3",
            "ties",
            "p_vs_chance",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
# paired comparison on the same pairs: wild-type-informed likelihood ratio vs variant-only pseudo-likelihood
a = analysis.score_pairs(test, base["esm2_llr_wt"])
b = analysis.score_pairs(test, base["esm2_pll"])
d = stats.paired_difference(a, b, test["unit"].to_numpy(), ids_a=test["pair_id"], ids_b=test["pair_id"])
print(
    "esm2_llr_wt minus esm2_pll:",
    round(d.diff, 3),
    "CI",
    round(d.ci_low, 3),
    round(d.ci_high, 3),
    "p",
    round(d.p, 4),
)
# how many test pairs does each variant-only reference get wrong, and do they err on the same pairs
wrong = {m: analysis.score_pairs(test, base[m]) < 1 for m in ["esm2_pll", "esmfold_plddt"]}
print(
    "pairs not solved: pll",
    int(wrong["esm2_pll"].sum()),
    "plddt",
    int(wrong["esmfold_plddt"].sum()),
    "both",
    int((wrong["esm2_pll"] & wrong["esmfold_plddt"]).sum()),
)
out = R / BASE / "baseline_accuracy.json"
json.dump(json.loads(df.to_json(orient="records")), open(out, "w"), indent=1)
print("wrote", out)
np.seterr(all="warn")
