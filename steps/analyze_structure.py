"""Secondary structure outcomes of one main arm (PROTOCOL.md section 5, 'Secondary').

Usage: analyze_structure.py <responses.jsonl> <items_folder> <out_prefix> [--replicate 1] [--suffix _corrected]

Wild types: Q3 and long-range contact precision at L/5; structure change: per pair, how far the variant's
predicted secondary structure departs from the wild type's. An answer without a valid string is a missing
value, never a zero; replicate 1 only, 10,000 bootstrap resamples, seed 0."""

import argparse
import os
import pathlib

import numpy as np
import pandas as pd

from foldrecall import analysis, stats, structure

ap = argparse.ArgumentParser()
ap.add_argument("responses")
ap.add_argument("items")
ap.add_argument("out_prefix")
ap.add_argument("--replicate", type=int, default=1)
ap.add_argument("--suffix", default="")
args = ap.parse_args()
resp_path, items_dir, out_prefix, sfx = args.responses, args.items, args.out_prefix, args.suffix

R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
ROOT = pathlib.Path(os.environ["FOLDRECALL_DATA"]) / "AlphaFold_model_PDBs"
items = pd.read_csv(R / items_dir / "items_private.csv")
pub = pd.read_csv(R / items_dir / "items_public.csv")
resp = analysis.load_responses(resp_path, dict(zip(pub["item_id"], pub["length"], strict=True)))
n_other_rep = int(((resp["kind"] == "main") & (resp["replicate"] != args.replicate)).sum())
resp = resp[(resp["kind"] == "main") & (resp["replicate"] == args.replicate)]
print(
    f"replicate {args.replicate}: {len(resp)} main responses kept, {n_other_rep} of other replicates left out"
)
test = items[items["split"] == "test"]
pd.set_option("display.width", 250)

# reference structure per test wild type
ref = {}
for _, r in test[test["kind"] == "wt"].iterrows():
    bb = structure.load_backbone(structure.find_structure(r["domain"], ROOT), r["seq"])
    ref[r["domain"]] = {
        "ss": structure.secondary_structure(bb),
        "contacts": structure.contact_map(bb),
        "length": len(bb),
        "item_id": r["item_id"],
        "unit": r["unit"],
        "stratum": r["stratum"],
    }

rows_wt, rows_chg = [], []
for model, g in resp.groupby("model"):
    g = g.set_index("item_id")
    recs = []
    for dom, rf in ref.items():
        if rf["item_id"] not in g.index:
            continue
        row = g.loc[rf["item_id"]]
        rb = structure.random_baselines(rf["ss"], rf["contacts"], rf["length"])
        rec = {
            "model": model,
            "domain": dom,
            "unit": rf["unit"],
            "stratum": rf["stratum"],
            "answered": bool(row["answered"]),
            "ss_valid": bool(row["ss_ok"]),
            "n_valid_contacts": 0,
            "q3": np.nan,
            "q3_random": rb["q3_random"],
            "p_l5": np.nan,
            "p_l5_random": rb["p_l5_random"],
        }
        if row["ss_ok"]:
            rec["q3"] = structure.q3(row["ss"], rf["ss"])
        if row["answered"]:
            rec["n_valid_contacts"] = len(row["contacts"])
            # an empty list scores 0: the denominator is L/5 whatever was predicted
            rec["p_l5"] = structure.precision_at_l5(row["contacts"], rf["contacts"], rf["length"], min_sep=12)
        recs.append(rec)
    wt = pd.DataFrame(recs)
    wt["q3_invalid_random"] = wt["q3"].fillna(wt["q3_random"])
    rows_wt.append(wt)

    # structure change on pairs
    pairs = analysis.pair_table(test)
    pred = g["ss"].to_dict()
    wt_id = test[test["kind"] == "wt"].set_index("domain")["item_id"]
    chg = []
    for _, p in pairs.iterrows():
        s_w, s_t, s_b = pred.get(wt_id[p["domain"]]), pred.get(p["id_tol"]), pred.get(p["id_brk"])
        if all(isinstance(s, str) for s in (s_w, s_t, s_b)):
            chg.append(
                {
                    "model": model,
                    "pair_id": p["pair_id"],
                    "unit": p["unit"],
                    "stratum": p["stratum"],
                    "change_broken": 1 - structure.q3(s_b, s_w),
                    "change_tolerated": 1 - structure.q3(s_t, s_w),
                }
            )
    rows_chg.append(pd.DataFrame(chg))

wt_all = pd.concat(rows_wt)
out_rows = []
for model, g in wt_all.groupby("model"):
    for label, sub in (
        ("all", g),
        ("natural", g[g["stratum"] == "natural"]),
        ("designed", g[g["stratum"] == "designed"]),
    ):
        row = {
            "model": model,
            "subset": label,
            "n_wt": len(sub),
            "n_answered": int(sub["answered"].sum()),
            "q3_valid_rate": float(sub["ss_valid"].mean()),
            "p_l5_zero_contacts": int((sub["answered"] & (sub["n_valid_contacts"] == 0)).sum()),
        }
        for col, rnd in (("q3", "q3_random"), ("p_l5", "p_l5_random"), ("q3_invalid_random", "q3_random")):
            ok = sub[sub[col].notna()]
            if len(ok):
                s = stats.summary_row(ok[col].to_numpy(), ok["unit"].to_numpy())
                row.update(
                    {
                        f"{col}_n": len(ok),
                        f"{col}_mean": s["mean"],
                        f"{col}_ci_low": s["ci_low"],
                        f"{col}_ci_high": s["ci_high"],
                        f"{col}_q1": s["unit_q1"],
                        f"{col}_q3": s["unit_q3"],
                        f"{col}_random": float(ok[rnd].mean()),
                    }
                )
        out_rows.append(row)
res = pd.DataFrame(out_rows)
print(
    "WILD-TYPE STRUCTURE (reference: AlphaFold models of the wild types; Q3 vs DSSP; contacts at L/5, sep>=12)"
)
print(res.round(3).to_string(index=False))
print("\nn per metric (wild types with a value / wild types answered by the model):")
for _, r in res[res["subset"] == "all"].iterrows():
    print(
        f"  {r['model']}: Q3 on {int(r['q3_n'])}/{int(r['n_wt'])} valid-length strings "
        f"(valid rate {r['q3_valid_rate']:.2f}); P@L/5 on {int(r['p_l5_n'])}/{int(r['n_wt'])} "
        f"({int(r['p_l5_zero_contacts'])} answers with no valid contact scored 0)"
    )

chg_all = pd.concat(rows_chg)
crow = []
for model, g in chg_all.groupby("model"):
    d = stats.paired_difference(
        g["change_broken"],
        g["change_tolerated"],
        g["unit"].to_numpy(),
        ids_a=g["pair_id"],
        ids_b=g["pair_id"],
    )
    crow.append(
        {
            "model": model,
            "n_pairs_valid": d.n_pairs,
            "n_units": d.n_units,
            "change_broken": d.mean_a,
            "change_tolerated": d.mean_b,
            "diff": d.diff,
            "ci_low": d.ci_low,
            "ci_high": d.ci_high,
            "p": d.p,
        }
    )
crow = pd.DataFrame(crow)
if len(crow):
    crow["p_holm"] = stats.holm(crow["p"].to_numpy())
print("\nSTRUCTURE CHANGE (predicted SS of variant vs wild type; broken minus tolerated)")
print(crow.round(4).to_string(index=False))
res.to_csv(f"{out_prefix}_structure_wt{sfx}.csv", index=False)
crow.to_csv(f"{out_prefix}_structure_change{sfx}.csv", index=False)
wt_all.to_csv(f"{out_prefix}_structure_wt_rows{sfx}.csv", index=False)
print("\nwrote", f"{out_prefix}_structure_*{sfx}.csv")
