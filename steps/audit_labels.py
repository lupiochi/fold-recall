"""Audit the labels of the selected pairs: do the two protease readouts (trypsin, chymotrypsin) agree?

Usage: python scripts/audit_labels.py   (needs $FOLDRECALL_DATA and $FOLDRECALL_RUNS; prints tables to stdout)
A substitution can add or remove a cleavage site (trypsin K/R; chymotrypsin F/Y/W/L/M) and mimic a stability change
in one readout, so each selected label is checked in BOTH. Reads measurements only, never a model output.
"""

import os
import pathlib

import pandas as pd

D = pathlib.Path(os.environ["FOLDRECALL_DATA"])
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
cols = ["name", "deltaG_t", "deltaG_c", "deltaG_t_95CI", "deltaG_c_95CI", "dG_ML"]
raw = pd.read_csv(D / "Tsuboyama2023_Dataset2_Dataset3_20230416.csv", usecols=cols, low_memory=False)
it = pd.read_csv(R / "items_v3" / "items_private.csv")
pr = it[it["kind"].isin(["broken", "tolerated"])].copy()
pr["name"] = pr["domain"] + "_" + pr["mutation"]
m = pr.merge(raw, on="name", how="left")
print("pairs items", len(pr), "| matched to raw rows", int(m["deltaG_t"].notna().sum()))
m["gap"] = (m["deltaG_t"] - m["deltaG_c"]).abs()
print("|dG_trypsin - dG_chymotrypsin| by class:\n", m.groupby("kind")["gap"].describe().round(2).to_string())
brk, tol = m["kind"] == "broken", m["kind"] == "tolerated"
both_unfolded = (m["deltaG_t"] <= 1.0) & (m["deltaG_c"] <= 1.0)
both_fine = (m["deltaG_t"] >= m["dg_wt"] - 1.0) & (m["deltaG_c"] >= m["dg_wt"] - 1.0)
print(
    "broken with BOTH proteases <= 1:",
    round(float(both_unfolded[brk].mean()), 3),
    "| tolerated with BOTH within 1 of wild type:",
    round(float(both_fine[tol].mean()), 3),
)
site_t, site_c = set("KR"), set("FYWLM")
new = m["mutation"].str[-1]
old = m["mutation"].str[0]
m["site_change"] = new.isin(site_t | site_c) | old.isin(site_t | site_c)
print(
    "touches a cleavage-site residue (old or new), by class:",
    m.groupby("kind")["site_change"].mean().round(3).to_dict(),
)
bad = m[(brk & ~both_unfolded) | (tol & ~both_fine)]
print("items failing the two-protease check:", len(bad), "of", len(m))
print(
    bad[["domain", "mutation", "kind", "deltaG_t", "deltaG_c", "dg", "dg_wt"]].round(2).head(30).to_string()
)
print(
    "pairs losing at least one member:",
    int(bad.groupby(["domain", "pair"]).ngroups),
    "of",
    int(m.groupby(["domain", "pair"]).ngroups),
)
