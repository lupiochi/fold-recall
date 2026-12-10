"""Exploratory analyses of the main arm (not registered; never reported as confirmatory).

Usage: analyze_explore.py <pair_scores.csv> <items_folder> <out_prefix>

Reads the pair scores of `analyze_arm.py` (arm M, replicate 1): accuracy on decided pairs and ties, dependence on the
introduced amino acid, and agreement with ESM-2 on which pairs are right. Intervals resample units.
"""

import os
import pathlib
import sys

import numpy as np
import pandas as pd

from foldrecall import stats

ps_path, items_dir, out_prefix = sys.argv[1:4]
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
items = pd.read_csv(R / items_dir / "items_private.csv").set_index("item_id")
ps = pd.read_csv(ps_path)
models = [c[len("score_") :] for c in ps.columns if c.startswith("score_claude")]
mut = items["mutation"]
ps["new_aa"] = ps["id_brk"].map(mut).str[-1]
assert (ps["new_aa"] == ps["id_tol"].map(mut).str[-1]).all(), (
    "both variants of a pair must introduce the same residue"
)
CLASS = {
    **dict.fromkeys("AVILMFWC", "hydrophobic"),
    **dict.fromkeys("STNQYH", "polar"),
    **dict.fromkeys("DEKR", "charged"),
    "G": "glycine",
    "P": "proline",
}
ps["aa_class"] = ps["new_aa"].map(CLASS)
pd.set_option("display.width", 250)


def mean_ci(sc, units):
    row = stats.summary_row(np.asarray(sc, float), np.asarray(units))
    return row["mean"], row["ci_low"], row["ci_high"], row["n_pairs"], row["n_units"]


# ties and decided pairs
rows = []
for m in models + ["esm2_pll"]:
    s = ps[f"score_{m}"].to_numpy()
    decided = s != 0.5
    mean, lo, hi, n, nu = mean_ci(s[decided], ps["unit"].to_numpy()[decided])
    rows.append(
        {
            "model": m,
            "share_tied": float(1 - decided.mean()),
            "n_decided": int(decided.sum()),
            "accuracy_decided": mean,
            "ci_low": lo,
            "ci_high": hi,
            "n_units": nu,
        }
    )
ties = pd.DataFrame(rows)
print("1. DECIDED PAIRS ONLY (pairs the model separated; ties excluded)")
print(ties.round(3).to_string(index=False))

# by introduced amino-acid class
rows = []
for cls, g in ps.groupby("aa_class"):
    for m in models + ["esm2_pll"]:
        mean, lo, hi, n, nu = mean_ci(g[f"score_{m}"], g["unit"])
        rows.append(
            {
                "aa_class": cls,
                "model": m,
                "n_pairs": n,
                "n_units": nu,
                "mean": mean,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
by_aa = pd.DataFrame(rows)
print("\n2. ACCURACY BY THE AMINO ACID INTRODUCED (class sizes are small; descriptive)")
print(by_aa.pivot(index="aa_class", columns="model", values="mean").round(3).to_string())
print(ps["aa_class"].value_counts().rename("pairs").to_frame().T.to_string())

# complementarity with ESM-2 (pair level, exact 1 vs not-1)
rows = []
esm_ok = ps["score_esm2_pll"].to_numpy() == 1.0
for m in models:
    ok = ps[f"score_{m}"].to_numpy() == 1.0
    rows.append(
        {
            "model": m,
            "p_correct_given_esm_correct": float(ok[esm_ok].mean()),
            "p_correct_given_esm_wrong": float(ok[~esm_ok].mean()) if (~esm_ok).any() else float("nan"),
            "n_esm_correct": int(esm_ok.sum()),
            "n_esm_wrong": int((~esm_ok).sum()),
            "llm_correct_esm_wrong": int((ok & ~esm_ok).sum()),
            "both_correct": int((ok & esm_ok).sum()),
            "both_wrong": int((~ok & ~esm_ok).sum()),
        }
    )
comp = pd.DataFrame(rows)
print("\n3. LLM CORRECT (score 1) versus ESM-2 pseudo-likelihood correct, pair level")
print(comp.round(3).to_string(index=False))

out = pathlib.Path(out_prefix)
out.parent.mkdir(parents=True, exist_ok=True)
ties.to_csv(f"{out}_decided.csv", index=False)
by_aa.to_csv(f"{out}_by_aa_class.csv", index=False)
comp.to_csv(f"{out}_complementarity.csv", index=False)
print("\nwrote", f"{out}_*.csv", "(EXPLORATORY)")
