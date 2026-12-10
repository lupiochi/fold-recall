"""Check: are any pair outcomes of the arm R replicate averaging decided by floating-point error?

    python scripts/analyze_check_retest_ties.py <responses_M.jsonl> <responses_R.jsonl> <items_folder> <out_csv>

Two means equal in decimal arithmetic can differ in the last bit, so a tied pair would score as decided; this
recomputes the arm R accuracy with and without rounding the means to 10 decimals and counts the pairs that change.
"""

import os
import pathlib
import sys

import pandas as pd

from foldrecall import analysis, stats

m_path, r_path, items_dir, out_csv = sys.argv[1:5]
runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
items = pd.read_csv(runs / items_dir / "items_private.csv")
pub = pd.read_csv(runs / items_dir / "items_public.csv")
lengths = dict(zip(pub["item_id"], pub["length"], strict=True))
r1 = analysis.load_responses(m_path, lengths)
r2 = analysis.load_responses(r_path, lengths)
r1 = r1[(r1["kind"] == "main") & (r1["replicate"] == 1)]
r2 = r2[(r2["kind"] == "main") & (r2["replicate"] == 2)]
retest = set(r2["item_id"])
pairs = analysis.pair_table(items[items["split"] == "test"]).reset_index(drop=True)
pairs = pairs[pairs["id_tol"].isin(retest) & pairs["id_brk"].isin(retest)].reset_index(drop=True)
units, ids = pairs["unit"].to_numpy(), pairs["pair_id"]
rows = []
for m in sorted(r2["model"].unique()):
    p1 = r1[r1["model"] == m].set_index("item_id")["p_fold"].reindex(sorted(retest))
    p2 = r2[r2["model"] == m].set_index("item_id")["p_fold"].reindex(sorted(retest))
    avg = pd.concat([p1, p2], axis=1).mean(axis=1, skipna=True)
    s_raw = analysis.score_pairs(pairs, avg)
    s_rnd = analysis.score_pairs(pairs, avg.round(10))
    s1 = analysis.score_pairs(pairs, p1)
    d_raw = stats.paired_difference(s_raw, s1, units, ids_a=ids, ids_b=ids)
    d_rnd = stats.paired_difference(s_rnd, s1, units, ids_a=ids, ids_b=ids)
    rows.append(
        {
            "model": m,
            "n_pairs": len(pairs),
            "pairs_changed": int((s_raw != s_rnd).sum()),
            "acc_avg_registered": d_raw.mean_a,
            "ties_registered": int((s_raw == 0.5).sum()),
            "acc_avg_rounded": d_rnd.mean_a,
            "ties_rounded": int((s_rnd == 0.5).sum()),
            "diff_vs_rep1_registered": d_raw.diff,
            "p_registered": d_raw.p,
            "diff_vs_rep1_rounded": d_rnd.diff,
            "ci_low_rounded": d_rnd.ci_low,
            "ci_high_rounded": d_rnd.ci_high,
            "p_rounded": d_rnd.p,
        }
    )
res = pd.DataFrame(rows)
res["p_holm_registered"] = stats.holm(res["p_registered"].to_numpy())
res["p_holm_rounded"] = stats.holm(res["p_rounded"].to_numpy())
pd.set_option("display.width", 250)
print("arm R mean-of-two-replicates, registered computation versus means rounded to 10 decimals")
print(res.round(4).to_string(index=False))
res.to_csv(out_csv, index=False)
print("wrote", out_csv)
