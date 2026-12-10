"""Registered sensitivity analysis: within-model variability and replicate averaging (PROTOCOL.md arm R).

    python scripts/analyze_retest.py <responses_M.jsonl> <responses_R.jsonl> <items_folder> \\
        <baselines_folder> <out_prefix>

Per model, on the domains with a second replicate: repeat-answer disagreement, accuracy of replicate 1, of
replicate 2 and of their averaged p_fold, and averaged minus replicate 1. A missing score counts as 0.5, as in
the primary analysis (replicate 1 only).
"""

import argparse
import os
import pathlib

import numpy as np
import pandas as pd

from foldrecall import analysis, stats

ap = argparse.ArgumentParser()
ap.add_argument("responses_m")
ap.add_argument("responses_r")
ap.add_argument("items")
ap.add_argument("baselines")
ap.add_argument("out_prefix")
ap.add_argument("--split", default="test")
args = ap.parse_args()

R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
items = pd.read_csv(R / args.items / "items_private.csv")
pub = pd.read_csv(R / args.items / "items_public.csv")
base = pd.read_csv(R / args.baselines / "baselines.csv").set_index("item_id")
lengths = dict(zip(pub["item_id"], pub["length"], strict=True))
r1 = analysis.load_responses(args.responses_m, lengths)
r2 = analysis.load_responses(args.responses_r, lengths)
r1 = r1[(r1["kind"] == "main") & (r1["replicate"] == 1)]
r2 = r2[(r2["kind"] == "main") & (r2["replicate"] == 2)]
pd.set_option("display.width", 250)

retest_items = set(r2["item_id"])
sub = items[(items["split"] == args.split)]
pairs_all = analysis.pair_table(sub).reset_index(drop=True)
keep = pairs_all["id_tol"].isin(retest_items) & pairs_all["id_brk"].isin(retest_items)
pairs = pairs_all[keep].reset_index(drop=True)
print(
    f"retest pairs: {len(pairs)} in {pairs['unit'].nunique()} units "
    f"({int((pairs['stratum'] == 'natural').sum())} natural, {int((pairs['stratum'] == 'designed').sum())} designed)"
)

rows, agree_rows = [], []
for m in sorted(r2["model"].unique()):
    p1 = r1[r1["model"] == m].set_index("item_id")["p_fold"]
    p2 = r2[r2["model"] == m].set_index("item_id")["p_fold"]
    # replicate-averaged score: mean of the replicates that parsed; missing only if neither did
    avg = pd.concat([p1.reindex(sorted(retest_items)), p2.reindex(sorted(retest_items))], axis=1)
    avg_p = avg.mean(axis=1, skipna=True)
    s1, s2, sa = (analysis.score_pairs(pairs, x) for x in (p1, p2, avg_p))
    for label, sc in (("rep1", s1), ("rep2", s2), ("avg", sa)):
        row = analysis.accuracy_row(pairs, sc)
        row.update(
            {
                "model": m,
                "which": label,
                "n_missing": analysis.n_missing(pairs, {"rep1": p1, "rep2": p2, "avg": avg_p}[label]),
            }
        )
        rows.append(row)
    d = stats.paired_difference(
        sa, s1, pairs["unit"].to_numpy(), ids_a=pairs["pair_id"], ids_b=pairs["pair_id"]
    )
    d2 = stats.paired_difference(
        s2, s1, pairs["unit"].to_numpy(), ids_a=pairs["pair_id"], ids_b=pairs["pair_id"]
    )
    # item-level test-retest on every variant item answered in both replicates
    both = pd.concat(
        [p1.reindex(sorted(retest_items)).rename("a"), p2.reindex(sorted(retest_items)).rename("b")], axis=1
    ).dropna()
    same = float((both["a"] == both["b"]).mean())
    rho = float(both["a"].rank().corr(both["b"].rank()))
    mad = float((both["a"] - both["b"]).abs().mean())
    # pair-level: the pair outcome (1 / 0.5 / 0) is the same in both replicates
    pair_same = float((s1 == s2).mean())
    pair_lo, pair_hi = stats.unit_bootstrap_ci((s1 == s2).astype(float), pairs["unit"].to_numpy())
    agree_rows.append(
        {
            "model": m,
            "n_items": len(both),
            "same_p_fold": same,
            "spearman": rho,
            "mean_abs_diff": mad,
            "pair_outcome_same": pair_same,
            "pair_same_ci_low": pair_lo,
            "pair_same_ci_high": pair_hi,
            "diff_avg_minus_rep1": d.diff,
            "avg_ci_low": d.ci_low,
            "avg_ci_high": d.ci_high,
            "avg_p": d.p,
            "diff_rep2_minus_rep1": d2.diff,
            "rep2_ci_low": d2.ci_low,
            "rep2_ci_high": d2.ci_high,
            "rep2_p": d2.p,
        }
    )

acc = pd.DataFrame(rows)
ag = pd.DataFrame(agree_rows)
ag["avg_p_holm"] = stats.holm(ag["avg_p"].to_numpy())
ag["rep2_p_holm"] = stats.holm(ag["rep2_p"].to_numpy())
comp = analysis.score_pairs(pairs, base["esm2_pll"])
esm = analysis.accuracy_row(pairs, comp)
print("\nACCURACY on the retest domains (chance 0.5)")
print(
    acc[["model", "which", "n_pairs", "n_units", "mean", "ci_low", "ci_high", "ties", "n_missing"]]
    .round(3)
    .to_string(index=False)
)
print(
    f"\nESM-2 pseudo-likelihood on the same pairs: {esm['mean']:.3f} [{esm['ci_low']:.3f}, {esm['ci_high']:.3f}]"
)
print("\nTEST-RETEST (same prompt, model and effort)")
print(ag.round(3).to_string(index=False))
out = pathlib.Path(args.out_prefix)
out.parent.mkdir(parents=True, exist_ok=True)
acc.to_csv(f"{out}_accuracy.csv", index=False)
ag.to_csv(f"{out}_agreement.csv", index=False)
print("\nwrote", f"{out}_*.csv")
np.seterr(all="warn")
