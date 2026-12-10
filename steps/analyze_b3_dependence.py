"""B3 (exploratory, not registered): what pair accuracy depends on, and whether models rank domains by stability.

    analyze_b3_dependence.py <items_folder> <a1_pair_scores.csv> <baselines_folder> <responses_M.jsonl>
        <responses_L.jsonl> <out_prefix> [--check-provenance strata_provenance.csv]

Writes <prefix>_bins.csv, _bin_differences.csv, _wt_spearman.csv, _wt_items.csv. A broken variant below the
measurable range is stored at -1.0, so its gap is a lower bound. Intervals resample corrected units, not pairs.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import os
import pathlib
import warnings

import numpy as np
import pandas as pd

N_BOOT, SEED = 10000, 0
MIN_UNITS = 20
MODELS = {"claude-fable-5-2": "fable", "claude-opus-5-5": "opus", "claude-sonnet-5-5": "sonnet"}
LLM_SETS = ("fable_M", "opus_M", "sonnet_M", "fable_L", "opus_L", "sonnet_L")
FACTORS = {
    "gap": "stability gap dG(tolerated) - dG(broken), kcal/mol; tertiles over pairs",
    "dg_wt": "wild-type dG (headroom), kcal/mol; tertiles over domains",
    "length": "domain length, residues; tertiles over domains",
}
BIN_ORDER = ("low", "mid", "high")


@functools.cache
def load_script(name: str):
    """Import a sibling script as a module, once (scripts are not a package; every script guards its main)."""
    path = pathlib.Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tertile(values) -> tuple[np.ndarray, tuple[float, float]]:
    """'low' / 'mid' / 'high' by the tertiles of the values (A5's rule: <= q1, <= q2), and the two cut points."""
    v = np.asarray(values, float)
    q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
    return np.where(v <= q1, "low", np.where(v <= q2, "mid", "high")), (float(q1), float(q2))


def bin_difference(
    scores, units, bins, hi: str = "high", lo: str = "low", n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float, float]:
    """Unit-weighted accuracy of bin `hi` minus bin `lo`, with a joint percentile unit bootstrap.

    Per unit and bin the mean pair score (absent if the unit has no pair in the bin); a bin's accuracy is the mean
    over the units present in it, which equals stats.unit_means on the bin's pairs. Each bootstrap draw resamples
    units once for both bins. Returns (difference, ci_low, ci_high); (nan, nan) interval if a bin has < 2 units."""
    s, u, b = np.asarray(scores, float), np.asarray(units), np.asarray(bins)
    labels, inv = np.unique(u, return_inverse=True)
    k = len(labels)
    per = {}
    for name in (hi, lo):
        m = b == name
        tot = np.bincount(inv[m], weights=s[m], minlength=k)
        cnt = np.bincount(inv[m], minlength=k)
        per[name] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    point = float(np.nanmean(per[hi]) - np.nanmean(per[lo]))
    if min(np.isfinite(per[hi]).sum(), np.isfinite(per[lo]).sum()) < 2:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for start in range(0, n_boot, 2000):
        m = min(2000, n_boot - start)
        idx = rng.integers(0, k, size=(m, k))
        with warnings.catch_warnings():  # a draw without any unit of a bin gives nan, dropped below
            warnings.simplefilter("ignore", category=RuntimeWarning)
            out[start : start + m] = np.nanmean(per[hi][idx], axis=1) - np.nanmean(per[lo][idx], axis=1)
    lo_ci, hi_ci = np.nanquantile(out, [0.025, 0.975])
    return point, float(lo_ci), float(hi_ci)


def unit_bootstrap_spearman(
    x, y, units, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float, float]:
    """Spearman rho of x and y (average ranks), and a percentile interval from resampling UNITS (all rows of a drawn
    unit are kept, with multiplicity). A draw where either variable is constant gives no rho and is dropped."""
    a2 = load_script("analyze_a2_item_level")
    x, y, u = np.asarray(x, float), np.asarray(y, float), np.asarray(units)
    labels, inv = np.unique(u, return_inverse=True)
    rows_of = [np.flatnonzero(inv == i) for i in range(len(labels))]
    point = a2.spearman(x, y)
    if len(labels) < 2:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    boots = np.array(
        [a2.spearman(x[r], y[r]) for r in (np.concatenate([rows_of[i] for i in d]) for d in draws)]
    )
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def impute_median(values) -> tuple[np.ndarray, int]:
    """Missing values set to the median of the others (rank in the middle: no information); returns the count."""
    v = np.asarray(values, float)
    miss = np.isnan(v)
    return np.where(miss, np.nanmedian(v), v), int(miss.sum())


def main() -> None:
    from foldrecall import analysis, provenance, stats

    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("pair_scores")
    ap.add_argument("baselines")
    ap.add_argument("responses_m")
    ap.add_argument("responses_l")
    ap.add_argument("out_prefix")
    ap.add_argument("--check-provenance", default="")
    args = ap.parse_args()
    b1 = load_script("analyze_b1_shortcuts")

    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    data = pathlib.Path(os.environ["FOLDRECALL_DATA"])
    items = pd.read_csv(runs / args.items / "items_private.csv")
    pairs = b1.labelled_pairs(items, b1.read_clusters(data))
    if args.check_provenance:
        ref = pd.read_csv(args.check_provenance).set_index("domain")
        got = pairs.drop_duplicates("domain").set_index("domain")
        assert (got["unit_corrected"] == ref.loc[got.index, "unit_corrected"]).all(), "corrected units differ"
        print(f"corrected units reproduce {args.check_provenance}")
    ids = pairs["pair_id"].to_numpy()
    units = pairs["unit_corrected"].to_numpy()
    by_id = items.set_index("item_id")
    test_wt = items[(items["split"] == "test") & (items["kind"] == "wt")].set_index("domain")
    print(
        f"B3 (EXPLORATORY): {len(pairs)} test pairs, {pairs['domain'].nunique()} domains, "
        f"{len(np.unique(units))} corrected units"
    )

    # (a) pair accuracy by tertile
    pairs["dg_tol"] = pairs["id_tol"].map(by_id["dg"]).to_numpy(float)
    pairs["dg_brk"] = pairs["id_brk"].map(by_id["dg"]).to_numpy(float)
    pairs["gap"] = pairs["dg_tol"] - pairs["dg_brk"]
    pairs["gap_censored"] = pairs["dg_brk"] == -1.0
    pairs["dg_wt"] = pairs["domain"].map(test_wt["dg_wt"]).to_numpy(float)
    pairs["length"] = pairs["domain"].map(test_wt["length"]).to_numpy(int)
    assert pairs[["dg_tol", "dg_brk", "dg_wt"]].notna().all().all()
    dom = test_wt.loc[sorted(pairs["domain"].unique()), ["dg_wt", "length"]]
    cuts = {}
    pairs["bin_gap"], cuts["gap"] = tertile(pairs["gap"])
    for f in ("dg_wt", "length"):
        lab, cuts[f] = tertile(dom[f])
        pairs[f"bin_{f}"] = pairs["domain"].map(pd.Series(lab, index=dom.index))
    rho_gap_wt = float(pairs["gap"].rank().corr(pairs["dg_wt"].rank()))
    print(
        f"broken variants at the censoring floor (gap is a lower bound): {int(pairs['gap_censored'].sum())} pairs; "
        f"Spearman(gap, wild-type dG) over pairs {rho_gap_wt:.3f}; cut points "
        + "; ".join(f"{f} {c[0]:.3f} / {c[1]:.3f}" for f, c in cuts.items())
    )

    ps = pd.read_csv(args.pair_scores).set_index("pair_id")
    assert set(ps.index) == set(ids), "a1_pair_scores.csv is on different pairs"
    scores = {s: ps.loc[ids, f"score_{s}"].to_numpy(float) for s in LLM_SETS}
    base = pd.read_csv(runs / args.baselines / "baselines.csv").set_index("item_id")
    scores["esm2_pll"] = analysis.score_pairs(pairs, base["esm2_pll"])

    bin_rows, diff_rows = [], []
    for f, desc in FACTORS.items():
        bins = pairs[f"bin_{f}"].to_numpy()
        for level in BIN_ORDER:
            m = bins == level
            g = pairs[m]
            info = {
                "factor": f,
                "factor_label": desc,
                "bin": level,
                "cut_low": cuts[f][0],
                "cut_high": cuts[f][1],
                "value_min": float(g[f].min()),
                "value_max": float(g[f].max()),
                "n_domains": int(g["domain"].nunique()),
                "n_gap_censored": int(g["gap_censored"].sum()),
            }
            for name, sc in scores.items():
                row = stats.summary_row(sc[m], units[m])
                small = row["n_units"] < MIN_UNITS
                bin_rows.append(
                    {
                        **info,
                        "scorer": name,
                        **row,
                        "too_small": small,
                        "note": "EXPLORATORY; descriptive"
                        + (f"; fewer than {MIN_UNITS} units, interval not trustworthy" if small else ""),
                    }
                )
        for name, sc in scores.items():
            d, lo, hi = bin_difference(sc, units, bins)
            diff_rows.append(
                {
                    "factor": f,
                    "scorer": name,
                    "comparison": "high minus low tertile",
                    "diff": d,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_units_low": int(len(np.unique(units[bins == "low"]))),
                    "n_units_high": int(len(np.unique(units[bins == "high"]))),
                    "note": "EXPLORATORY; joint unit bootstrap, interval only, no test",
                }
            )
    bins_t = pd.DataFrame(bin_rows)
    diffs = pd.DataFrame(diff_rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print("\n(a) pair accuracy by tertile (corrected units; mean [interval])")
    bins_t["txt"] = [
        f"{a:.2f} [{lo:.2f},{hi:.2f}]"
        for a, lo, hi in zip(bins_t["mean"], bins_t["ci_low"], bins_t["ci_high"], strict=True)
    ]
    for f in FACTORS:
        sub = bins_t[bins_t["factor"] == f]
        print(
            f"-- {f}: "
            + "; ".join(
                f"{r.bin} n_pairs {r.n_pairs} n_units {r.n_units} range "
                f"[{r.value_min:.2f}, {r.value_max:.2f}] censored {r.n_gap_censored}"
                for r in sub.drop_duplicates("bin").itertuples()
            )
        )
        print(sub.pivot(index="scorer", columns="bin", values="txt")[list(BIN_ORDER)].to_string())
    bins_t = bins_t.drop(columns="txt")
    print("\nhigh minus low tertile (joint unit bootstrap; interval only)")
    print(
        diffs[["factor", "scorer", "diff", "ci_low", "ci_high", "n_units_low", "n_units_high"]]
        .round(3)
        .to_string(index=False)
    )

    # (b) wild-type items only: p_fold versus measured wild-type dG across domains
    pub = pd.read_csv(runs / args.items / "items_public.csv")
    lengths = dict(zip(pub["item_id"], pub["length"], strict=True))
    wt = test_wt.reset_index()[["domain", "item_id", "dg_wt", "length", "seq"]].copy()
    wt["unit_corrected"] = wt["domain"].map(
        pairs.drop_duplicates("domain").set_index("domain")["unit_corrected"]
    )
    wt["provenance"] = wt["domain"].map(provenance.provenance)
    assert wt["unit_corrected"].notna().all()
    for arm, path in (("M", args.responses_m), ("L", args.responses_l)):
        r = analysis.load_responses(path, lengths)
        r = r[(r["kind"] == "main") & (r["replicate"] == 1)]
        for model, short in MODELS.items():
            p = r[r["model"] == model].set_index("item_id")["p_fold"]
            wt[f"p_{short}_{arm}"] = wt["item_id"].map(p).astype(float)
    wt["esm2_pll"] = wt["item_id"].map(base["esm2_pll"]).astype(float)
    wt["esmfold_plddt"] = wt["item_id"].map(base["esmfold_plddt"]).astype(float)
    scorers = [f"p_{s}" for s in LLM_SETS] + ["esm2_pll", "esmfold_plddt"]
    sp_rows = []
    for subset, mask in (
        ("all", np.ones(len(wt), bool)),
        ("natural", (wt["provenance"] == "natural").to_numpy()),
        ("design", (wt["provenance"] == "design").to_numpy()),
    ):
        g = wt[mask]
        for sc in scorers:
            x, n_miss = impute_median(g[sc])
            rho, lo, hi = unit_bootstrap_spearman(x, g["dg_wt"], g["unit_corrected"])
            sp_rows.append(
                {
                    "subset": subset,
                    "scorer": sc,
                    "effort": sc[-1] if sc.startswith("p_") else "",
                    "n_domains": len(g),
                    "n_units": int(g["unit_corrected"].nunique()),
                    "n_missing_imputed": n_miss,
                    "n_distinct_values": int(pd.Series(x).nunique()),
                    "spearman_rho": rho,
                    "ci_low": lo,
                    "ci_high": hi,
                    "note": "EXPLORATORY; WILD-TYPE ITEMS ONLY (not the pair test); interval only",
                }
            )
    sp = pd.DataFrame(sp_rows)
    print("\n(b) WILD-TYPE ITEMS ONLY: Spearman of the score on the wild type with the measured wild-type dG")
    print(sp.drop(columns="note").round(3).to_string(index=False))
    print(f"wild-type dG range {wt['dg_wt'].min():.2f} to {wt['dg_wt'].max():.2f} (selection 2.0-4.5)")

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    bins_t.to_csv(f"{out}_bins.csv", index=False)
    diffs.to_csv(f"{out}_bin_differences.csv", index=False)
    sp.to_csv(f"{out}_wt_spearman.csv", index=False)
    wt.drop(columns="seq").to_csv(f"{out}_wt_items.csv", index=False)
    print("\nwrote", f"{out}_*.csv (EXPLORATORY)")


if __name__ == "__main__":
    main()
