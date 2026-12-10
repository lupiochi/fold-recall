"""Registered primary analysis of one main-prompt arm (PROTOCOL.md sections 5 and 6).

    python scripts/analyze_arm.py <responses.jsonl> <items_folder> <baselines_folder> <out_prefix>
        [--split test|dev]

Per model: pair accuracy with unit-level bootstrap interval and exact randomisation test against chance,
paired difference to ESM-2 pseudo-likelihood (Holm over the models), strata, failure counts, wild-type /
shuffle control. A pair with a missing answer scores 0.5 and is counted.
"""

import argparse
import json
import os
import pathlib

import numpy as np
import pandas as pd

from foldrecall import analysis, stats

ap = argparse.ArgumentParser()
ap.add_argument("responses")
ap.add_argument("items")
ap.add_argument("baselines")
ap.add_argument("out_prefix")
ap.add_argument("--split", default="test")
ap.add_argument("--replicate", type=int, default=1)
args = ap.parse_args()

R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
items = pd.read_csv(R / args.items / "items_private.csv")
pub = pd.read_csv(R / args.items / "items_public.csv")
base = pd.read_csv(R / args.baselines / "baselines.csv").set_index("item_id")
resp = analysis.load_responses(args.responses, dict(zip(pub["item_id"], pub["length"], strict=True)))
resp = resp[(resp["kind"] == "main") & (resp["replicate"] == args.replicate)]
pairs = analysis.pair_table(items[items["split"] == args.split]).reset_index(drop=True)
models = sorted(resp["model"].unique())
pd.set_option("display.width", 250)

# failures per model (counted, never dropped)
fail = []
for m, g in resp.groupby("model"):
    fail.append(
        {
            "model": m,
            "requests": len(g),
            "succeeded": int((g["result_type"] == "succeeded").sum()),
            "refused": int(g["refused"].sum()),
            "truncated": int(g["truncated"].sum()),
            "no_p_fold": int((~g["p_ok"]).sum()),
            "cost_usd": float(g["cost_usd"].sum()),
        }
    )
fail = pd.DataFrame(fail)
print(fail.round(3).to_string(index=False))

# primary: accuracy per model, by subset
rows, pair_scores_by_model = [], {}
for m in models:
    p_by_item = resp[resp["model"] == m].set_index("item_id")["p_fold"]
    sc = analysis.score_pairs(pairs, p_by_item)
    pair_scores_by_model[m] = sc
    for label, mask in (
        ("all", np.ones(len(pairs), bool)),
        ("natural", (pairs["stratum"] == "natural").to_numpy()),
        ("designed", (pairs["stratum"] == "designed").to_numpy()),
    ):
        sub = pairs[mask].reset_index(drop=True)
        row = analysis.accuracy_row(sub, sc[mask])
        row.update({"model": m, "subset": label, "n_missing": analysis.n_missing(sub, p_by_item)})
        rows.append(row)
acc = pd.DataFrame(rows)
allm = acc["subset"] == "all"
acc.loc[allm, "p_holm"] = stats.holm(acc.loc[allm, "p_vs_chance"].to_numpy())
cols = [
    "model",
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
    "n_missing",
    "p_vs_chance",
    "p_holm",
]
print("\nPRIMARY: pair accuracy (chance 0.5)")
print(acc[cols].round(3).to_string(index=False))

# references on the same pairs
ref_rows = []
for r in ["esm2_pll", "esmfold_plddt", "esm2_llr_wt", "kd_delta", "mut_identity"]:
    sc = analysis.score_pairs(pairs, base[r])
    row = analysis.accuracy_row(pairs, sc)
    row.update({"model": r, "subset": "all", "n_missing": 0})
    ref_rows.append(row)
print("\nreferences (same pairs)")
print(pd.DataFrame(ref_rows)[cols[:-2] + ["p_vs_chance"]].round(3).to_string(index=False))

# confirmatory (b): model minus the pre-specified comparator, paired on the same pairs
comp = analysis.score_pairs(pairs, base["esm2_pll"])
diff_rows = []
for m in models:
    d = stats.paired_difference(
        pair_scores_by_model[m],
        comp,
        pairs["unit"].to_numpy(),
        ids_a=pairs["pair_id"],
        ids_b=pairs["pair_id"],
    )
    diff_rows.append(
        {"model": m, "diff_vs_esm2_pll": d.diff, "ci_low": d.ci_low, "ci_high": d.ci_high, "p": d.p}
    )
diff = pd.DataFrame(diff_rows)
diff["p_holm"] = stats.holm(diff["p"].to_numpy())
print("\nCONFIRMATORY (b): accuracy minus ESM-2 pseudo-likelihood accuracy (paired, same pairs)")
print(diff.round(4).to_string(index=False))

# controls: wild type vs shuffled sequence, paired by domain
wt = items[(items["split"] == args.split) & (items["kind"] == "wt")].set_index("domain")["item_id"]
sh = items[(items["split"] == args.split) & (items["kind"] == "shuffled")].set_index("domain")["item_id"]
ctrl = []
for m in models:
    p = resp[resp["model"] == m].set_index("item_id")["p_fold"]
    w, s = p.reindex(wt.values).to_numpy(), p.reindex(sh.reindex(wt.index).values).to_numpy()
    ok = np.isfinite(w) & np.isfinite(s)
    ctrl.append(
        {
            "model": m,
            "n_domains": int(ok.sum()),
            "median_wt": float(np.median(w[ok])),
            "median_shuffled": float(np.median(s[ok])),
            "wt_above_shuffle": float(np.mean(w[ok] > s[ok]) + 0.5 * np.mean(w[ok] == s[ok])),
            "sequence_aware": bool(np.median(s[ok]) < np.median(w[ok])),
        }
    )
ctrl = pd.DataFrame(ctrl)
print("\nCONTROLS (p_fold on wild types vs composition-shuffled sequences)")
print(ctrl.round(3).to_string(index=False))

# save
out = pathlib.Path(args.out_prefix)
out.parent.mkdir(parents=True, exist_ok=True)
acc.to_csv(f"{out}_accuracy.csv", index=False)
diff.to_csv(f"{out}_vs_esm2.csv", index=False)
ctrl.to_csv(f"{out}_controls.csv", index=False)
fail.to_csv(f"{out}_failures.csv", index=False)
pt = pairs.copy()
for m in models:
    pt[f"score_{m}"] = pair_scores_by_model[m]
pt["score_esm2_pll"] = comp
pt.to_csv(f"{out}_pair_scores.csv", index=False)
json.dump(
    {"split": args.split, "replicate": args.replicate, "n_pairs": len(pairs)}, open(f"{out}_meta.json", "w")
)
print("\nwrote", f"{out}_*.csv")
