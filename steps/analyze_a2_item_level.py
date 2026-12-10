"""Exploratory (not registered): does the matched-pair design hide or exaggerate anything that an
item-level view of the same 400 variant items shows?

Usage: analyze_a2_item_level.py <a1_item_pfold.csv> <baselines_folder> <out_prefix>

Per method: matched pair accuracy, unmatched within-domain comparisons, pooled AUROC, Spearman with dG
(censored "<-1" values kept as tied lowest ranks). Ties and missing answers score 0.5. Intervals are
percentile bootstrap over units (10,000 resamples, seed 0); the differences get intervals only, since a pooled
AUROC is not a mean of units."""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pandas as pd

N_BOOT, SEED = 10000, 0


def compare(t, b) -> np.ndarray:
    """1 if t > b, 0.5 on a tie or if either is missing, 0 otherwise (elementwise, broadcasting)."""
    t, b = np.asarray(t, float), np.asarray(b, float)
    out = np.where(t > b, 1.0, np.where(t < b, 0.0, 0.5))
    return np.where(np.isnan(t) | np.isnan(b), 0.5, out)


def weighted_auc(cmat: np.ndarray, w_pos: np.ndarray, w_neg: np.ndarray) -> float:
    """AUROC from a (positives x negatives) comparison matrix with item weights (bootstrap multiplicities)."""
    return float(w_pos @ cmat @ w_neg / (w_pos.sum() * w_neg.sum()))


def spearman(x, y) -> float:
    """Spearman rho with average ranks for ties; nan if either variable is constant."""
    from scipy.stats import rankdata

    rx, ry = rankdata(x), rankdata(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def between_share(score: np.ndarray, groups: np.ndarray) -> float:
    """Share of the total variance of score explained by group means (eta squared)."""
    s = pd.Series(score)
    means = s.groupby(groups).transform("mean")
    total = float(((s - s.mean()) ** 2).sum())
    return float(((means - s.mean()) ** 2).sum() / total) if total > 0 else float("nan")


def unit_layout(df: pd.DataFrame) -> tuple[np.ndarray, list[np.ndarray]]:
    """Sorted unit labels and, per unit, the row positions of its items."""
    labels = np.array(sorted(df["unit"].unique()))
    pos = {u: np.flatnonzero(df["unit"].to_numpy() == u) for u in labels}
    return labels, [pos[u] for u in labels]


def per_unit_comparisons(df: pd.DataFrame, score: str, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per unit: mean over matched comparisons (same pair) and over unmatched ones (tolerated of one pair versus
    broken of another pair of the same domain)."""
    matched, unmatched = [], []
    for u in labels:
        g = df[df["unit"] == u]
        tol, brk = g[g["kind"] == "tolerated"], g[g["kind"] == "broken"]
        m, um = [], []
        for _, t in tol.iterrows():
            for _, b in brk.iterrows():
                if t["domain"] != b["domain"]:
                    continue
                (m if t["pair_id"] == b["pair_id"] else um).append(float(compare(t[score], b[score])))
        matched.append(np.mean(m))
        unmatched.append(np.mean(um) if um else np.nan)
    return np.array(matched), np.array(unmatched)


def per_unit_spearman(df: pd.DataFrame, score: str, labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Per-unit Spearman of score with dg; undefined (constant score) counts as 0. Returns values and #undefined."""
    vals, undefined = [], 0
    for u in labels:
        g = df[df["unit"] == u]
        r = spearman(g[score].to_numpy(), g["dg"].to_numpy())
        if np.isnan(r):
            undefined += 1
            r = 0.0
        vals.append(r)
    return np.array(vals), undefined


def analyse(df: pd.DataFrame, score: str, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """All statistics of one method, point estimates and percentile intervals from one shared unit bootstrap."""
    labels, rows_of = unit_layout(df)
    k = len(labels)
    x = df[score].to_numpy(float)
    n_missing = int(np.isnan(x).sum())
    x_imp = np.where(np.isnan(x), np.nanmedian(x), x)
    df = df.assign(**{score: x})
    is_pos = (df["kind"] == "tolerated").to_numpy()
    cmat = compare(x[is_pos][:, None], x[~is_pos][None, :])
    unit_idx = np.searchsorted(labels, df["unit"].to_numpy())
    matched, unmatched = per_unit_comparisons(df, score, labels)
    within_rho, n_undef = per_unit_spearman(df.assign(**{score: x_imp}), score, labels)
    dg = df["dg"].to_numpy(float)

    def stats_for(counts: np.ndarray, idx: np.ndarray) -> dict:
        w = counts[unit_idx].astype(float)
        rows = np.concatenate([rows_of[i] for i in idx])
        return {
            "matched": float(np.mean(matched[idx])),
            "unmatched": float(np.nanmean(unmatched[idx])),
            "pooled_auc": weighted_auc(cmat, w[is_pos], w[~is_pos]),
            "spearman_pooled": spearman(x_imp[rows], dg[rows]),
            "spearman_within": float(np.mean(within_rho[idx])),
        }

    point = stats_for(np.ones(k, int), np.arange(k))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))
    boots = pd.DataFrame([stats_for(np.bincount(d, minlength=k), d) for d in draws])
    boots["unmatched_minus_matched"] = boots["unmatched"] - boots["matched"]
    boots["pooled_minus_matched"] = boots["pooled_auc"] - boots["matched"]
    point["unmatched_minus_matched"] = point["unmatched"] - point["matched"]
    point["pooled_minus_matched"] = point["pooled_auc"] - point["matched"]
    row = {
        "method": score,
        "n_items": len(df),
        "n_units": k,
        "n_missing_items": n_missing,
        "n_units_constant_score": n_undef,
        "between_domain_share": between_share(x_imp, df["domain"].to_numpy()),
    }
    for key, val in point.items():
        lo, hi = np.nanquantile(boots[key].to_numpy(), [0.025, 0.975])
        row.update({key: val, f"{key}_lo": float(lo), f"{key}_hi": float(hi)})
    return row


def main() -> None:
    pf_path, base_dir, out_prefix = sys.argv[1:4]
    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    df = pd.read_csv(pf_path)
    base = pd.read_csv(runs / base_dir / "baselines.csv").set_index("item_id")
    for c in ("esm2_pll", "esmfold_plddt"):
        df[c] = df["item_id"].map(base[c])
    methods = ["p_fable_M", "p_opus_M", "p_sonnet_M", "p_all6", "esm2_pll", "esmfold_plddt"]
    assert len(df) == 400 and df["dg"].notna().all(), "expected 400 variant items with a measured dG"
    n_floor = int((df["dg"] == -1.0).sum())
    print(
        f'{len(df)} items in {df["unit"].nunique()} units; dG stored at the censoring floor -1.0 ("<-1"): '
        f"{n_floor} items, all broken: {bool((df.loc[df['dg'] == -1.0, 'kind'] == 'broken').all())}; "
        f"dG range broken [{df.loc[df.kind == 'broken', 'dg'].min():.2f}, {df.loc[df.kind == 'broken', 'dg'].max():.2f}],"
        f" tolerated [{df.loc[df.kind == 'tolerated', 'dg'].min():.2f}, {df.loc[df.kind == 'tolerated', 'dg'].max():.2f}]"
    )
    rows = [analyse(df, m) for m in methods]
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    show = [
        "method",
        "n_missing_items",
        "matched",
        "matched_lo",
        "matched_hi",
        "unmatched",
        "unmatched_lo",
        "unmatched_hi",
        "pooled_auc",
        "pooled_auc_lo",
        "pooled_auc_hi",
        "pooled_minus_matched",
        "pooled_minus_matched_lo",
        "pooled_minus_matched_hi",
    ]
    print("A2 (EXPLORATORY): matched pairs versus item-level views, 400 test variant items, 100 units")
    print(res[show].round(3).to_string(index=False))
    show2 = [
        "method",
        "unmatched_minus_matched",
        "unmatched_minus_matched_lo",
        "unmatched_minus_matched_hi",
        "spearman_pooled",
        "spearman_pooled_lo",
        "spearman_pooled_hi",
        "spearman_within",
        "spearman_within_lo",
        "spearman_within_hi",
        "n_units_constant_score",
        "between_domain_share",
    ]
    print(res[show2].round(3).to_string(index=False))
    out = pathlib.Path(out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.insert(1, "n_censored_dg_items", n_floor)
    res.to_csv(f"{out}_item_level.csv", index=False)
    print("wrote", f"{out}_item_level.csv (EXPLORATORY)")


if __name__ == "__main__":
    main()
