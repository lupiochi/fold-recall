"""Exploratory A1 (not registered): does averaging existing answers beat a single answer on pair accuracy?

Usage: analyze_a1_ensemble.py <responses_M.jsonl> <responses_L.jsonl> <items_folder> <out_prefix>
                              [--check-m armM_high_pair_scores.csv] [--check-l armL_low_pair_scores.csv]

Writes <prefix>_item_pfold.csv (the six answers per test variant item; reused by A2, A3, A5) and four CSVs.
Arms M and L differ in effort, so they are not replicates. Each combination is tested minus the best single
set, picked post hoc (tilts against the combinations); sign-flip on unit deltas, Holm over six, unit bootstrap.
"""

from __future__ import annotations

import argparse
import os
import pathlib

import numpy as np
import pandas as pd

MODELS = {"claude-fable-5-2": "fable", "claude-opus-5-5": "opus", "claude-sonnet-5-5": "sonnet"}
ARMS = ("M", "L")


def answer_col(model: str, arm: str) -> str:
    return f"p_{MODELS[model]}_{arm}"


def configurations() -> dict[str, list[str]]:
    """Name -> the answer columns that are averaged. Order: six singles, three per-model means, three pools."""
    cfg = {f"{MODELS[m]}_{a}": [answer_col(m, a)] for m in MODELS for a in ARMS}
    cfg.update({f"{MODELS[m]}_ML": [answer_col(m, a) for a in ARMS] for m in MODELS})
    cfg["all3_M"] = [answer_col(m, "M") for m in MODELS]
    cfg["all3_L"] = [answer_col(m, "L") for m in MODELS]
    cfg["all6"] = [answer_col(m, a) for m in MODELS for a in ARMS]
    return cfg


ROUND = 10  # decimals kept in a mean, so that an exact tie cannot depend on the order of summation


def combine(frame: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Plain mean of the answers that parsed, rounded to ROUND decimals; NaN only when none of them did."""
    return frame[list(cols)].mean(axis=1, skipna=True).round(ROUND)


def item_table(items: pd.DataFrame, answers: dict[tuple[str, str], pd.Series]) -> pd.DataFrame:
    """The test variant items (broken and tolerated) with one p_fold column per (model, arm)."""
    it = items[(items["split"] == "test") & items["kind"].isin(["broken", "tolerated"])].copy()
    it["pair_id"] = it["domain"] + "#" + it["pair"].astype(int).astype(str)
    out = it[["item_id", "pair_id", "domain", "unit", "stratum", "kind", "mutation", "dg", "length"]].copy()
    for (model, arm), p in answers.items():
        out[answer_col(model, arm)] = out["item_id"].map(p).astype(float)
    return out.reset_index(drop=True)


def main() -> None:
    from foldrecall import analysis, stats

    ap = argparse.ArgumentParser()
    ap.add_argument("responses_m")
    ap.add_argument("responses_l")
    ap.add_argument("items")
    ap.add_argument("out_prefix")
    ap.add_argument("--check-m", default="")
    ap.add_argument("--check-l", default="")
    args = ap.parse_args()

    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    items = pd.read_csv(runs / args.items / "items_private.csv")
    pub = pd.read_csv(runs / args.items / "items_public.csv")
    lengths = dict(zip(pub["item_id"], pub["length"], strict=True))
    answers = {}
    for arm, path in (("M", args.responses_m), ("L", args.responses_l)):
        r = analysis.load_responses(path, lengths)
        r = r[(r["kind"] == "main") & (r["replicate"] == 1)]
        for m in MODELS:
            answers[(m, arm)] = r[r["model"] == m].set_index("item_id")["p_fold"]
    it = item_table(items, answers)
    pairs = analysis.pair_table(items[items["split"] == "test"]).reset_index(drop=True)
    units, ids = pairs["unit"].to_numpy(), pairs["pair_id"]
    pd.set_option("display.width", 250)

    # pair scores of every configuration; singles must reproduce the registered tables
    cfg = configurations()
    p_item = it.set_index("item_id")
    scores, rows = {}, []
    for name, cols in cfg.items():
        p = combine(p_item, cols)
        s = analysis.score_pairs(pairs, p)
        scores[name] = s
        row = analysis.accuracy_row(pairs, s)
        n_partial = int(p_item[cols].isna().any(axis=1).sum()) if len(cols) > 1 else 0
        decided = s != 0.5  # descriptive: how much of a gain is ties turned into decisions
        row.update(
            {
                "config": name,
                "n_answers": len(cols),
                "n_missing_pairs": analysis.n_missing(pairs, p),
                "n_items_partly_missing": n_partial,
                "n_decided": int(decided.sum()),
                "acc_decided": stats.summary_row(s[decided], units[decided])["mean"],
            }
        )
        rows.append(row)
    for arm, path in (("M", args.check_m), ("L", args.check_l)):
        if path:
            ref = pd.read_csv(path)
            assert list(ref["pair_id"]) == list(ids), "registered table is on different pairs"
            for m, short in MODELS.items():
                assert np.array_equal(ref[f"score_{m}"].to_numpy(), scores[f"{short}_{arm}"]), (
                    f"{short}_{arm} does not reproduce {path}"
                )
            print(f"singles of arm {arm} reproduce {path}")
    acc = pd.DataFrame(rows)
    cols = [
        "config",
        "n_answers",
        "n_pairs",
        "n_units",
        "mean",
        "ci_low",
        "ci_high",
        "unit_q1",
        "unit_median",
        "unit_q3",
        "ties",
        "n_decided",
        "acc_decided",
        "n_missing_pairs",
        "n_items_partly_missing",
        "p_vs_chance",
    ]
    print("A1 (EXPLORATORY): pair accuracy of single answers and of their means, 200 test pairs")
    print(acc[cols].round(4).to_string(index=False))

    # test family: each combination minus the best single answer set (chosen post hoc)
    singles = [c for c in cfg if len(cfg[c]) == 1]
    best = max(singles, key=lambda c: float(acc.loc[acc["config"] == c, "mean"].iloc[0]))
    diff_rows = []
    for name in (c for c in cfg if len(cfg[c]) > 1):
        d = stats.paired_difference(scores[name], scores[best], units, ids_a=ids, ids_b=ids)
        diff_rows.append(
            {
                "comparison": f"{name} - {best}",
                "family": "A1 (Holm over 6)",
                "diff": d.diff,
                "ci_low": d.ci_low,
                "ci_high": d.ci_high,
                "p": d.p,
                "n_units": d.n_units,
            }
        )
    fam = pd.DataFrame(diff_rows)
    fam["p_holm"] = stats.holm(fam["p"].to_numpy())
    desc = []
    for short in MODELS.values():
        for arm in ARMS:
            d = stats.paired_difference(
                scores[f"{short}_ML"], scores[f"{short}_{arm}"], units, ids_a=ids, ids_b=ids
            )
            desc.append(
                {
                    "comparison": f"{short}_ML - {short}_{arm}",
                    "family": "descriptive (no test)",
                    "diff": d.diff,
                    "ci_low": d.ci_low,
                    "ci_high": d.ci_high,
                    "p": np.nan,
                    "n_units": d.n_units,
                    "p_holm": np.nan,
                }
            )
    diff = pd.concat([fam, pd.DataFrame(desc)], ignore_index=True)
    print(f"\nbest single answer set (picked after seeing the data): {best}")
    print(diff.round(4).to_string(index=False))

    # agreement of the two draws (different effort) per model
    agr = []
    for m, short in MODELS.items():
        a, b = p_item[answer_col(m, "M")], p_item[answer_col(m, "L")]
        ok = a.notna() & b.notna()
        same_pair = (scores[f"{short}_M"] == scores[f"{short}_L"]).astype(float)
        lo, hi = stats.unit_bootstrap_ci(same_pair, units)
        agr.append(
            {
                "model": short,
                "n_items_both": int(ok.sum()),
                "same_p_fold": float((a[ok] == b[ok]).mean()),
                "spearman_M_L": float(a[ok].rank().corr(b[ok].rank())),
                "mean_abs_diff": float((a[ok] - b[ok]).abs().mean()),
                "pair_outcome_same": float(same_pair.mean()),
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    agr = pd.DataFrame(agr)
    print("\nM versus L answers of the same model (two draws at different effort; descriptive)")
    print(agr.round(3).to_string(index=False))

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    it["p_all6"] = combine(it, cfg["all6"]).to_numpy()
    it.to_csv(f"{out}_item_pfold.csv", index=False)
    ps = pairs[["pair_id", "domain", "unit", "stratum", "id_tol", "id_brk"]].copy()
    for name, s in scores.items():
        ps[f"score_{name}"] = s
    ps.to_csv(f"{out}_pair_scores.csv", index=False)
    acc[cols].to_csv(f"{out}_accuracy.csv", index=False)
    diff.to_csv(f"{out}_differences.csv", index=False)
    agr.to_csv(f"{out}_agreement.csv", index=False)
    print("\nwrote", f"{out}_*.csv (EXPLORATORY)")


if __name__ == "__main__":
    main()
