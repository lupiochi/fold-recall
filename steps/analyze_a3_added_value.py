"""Exploratory (not registered): do the Claude answers add anything to ESM-2 on the matched pairs?

Usage: analyze_a3_added_value.py <a1_item_pfold.csv> <baselines_folder> <out_prefix>
Compares ESM-2, the LLM and both with an L2 logistic regression WITHOUT intercept on the pair differences (all
labels are 1, so an intercept would only learn the storage order), leave-one-homology-unit-out, by held-out
log-loss and pair accuracy (Holm over 2). ESM-2 is wrong on only 18 of 200 pairs: power is low.
"""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pandas as pd

LAMBDA = 1.0


def fit_logistic_no_intercept(x: np.ndarray, lam: float = LAMBDA, max_iter: int = 100) -> np.ndarray:
    """Weights w minimising sum_i log(1 + exp(-x_i . w)) + lam/2 |w|^2 (every row a positive example), Newton."""
    x = np.atleast_2d(np.asarray(x, float))
    w = np.zeros(x.shape[1])
    for _ in range(max_iter):
        z = x @ w
        s_neg = 1.0 / (1.0 + np.exp(z))  # sigma(-z)
        grad = -(x * s_neg[:, None]).sum(axis=0) + lam * w
        hess = (x * (s_neg * (1.0 - s_neg))[:, None]).T @ x + lam * np.eye(x.shape[1])
        step = np.linalg.solve(hess, grad)
        w = w - step
        if np.max(np.abs(step)) < 1e-12:
            break
    return w


def rms(x: np.ndarray) -> np.ndarray:
    """Root-mean-square per column (orientation-free scale); 1 where a column is all zero."""
    r = np.sqrt(np.mean(np.asarray(x, float) ** 2, axis=0))
    return np.where(r > 0, r, 1.0)


def signed_rank(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """sign(v) times the fraction of |reference| at or below |v| (an orientation-free rank in [0, 1])."""
    ref = np.sort(np.abs(np.asarray(reference, float)))
    v = np.asarray(values, float)
    return np.sign(v) * np.searchsorted(ref, np.abs(v), side="right") / len(ref)


def louo_folds(units: np.ndarray):
    """(unit, train mask, test mask) for every unit; a unit is never on both sides."""
    for u in np.unique(units):
        test = units == u
        yield u, ~test, test


def louo_logistic(x: np.ndarray, units: np.ndarray, lam: float = LAMBDA) -> tuple[np.ndarray, np.ndarray]:
    """Held-out margins x . w (one per row) and the standardised weights of every fold."""
    x = np.atleast_2d(np.asarray(x, float))
    margins, weights = np.full(len(x), np.nan), []
    for _, train, test in louo_folds(units):
        assert not np.any(train & test)
        scale = rms(x[train])
        w = fit_logistic_no_intercept(x[train] / scale, lam)
        margins[test] = (x[test] / scale) @ w
        weights.append(w)
    return margins, np.array(weights)


def louo_nofit(x: np.ndarray, units: np.ndarray, kind: str) -> np.ndarray:
    """Held-out unweighted sum of the scaled ("z") or signed-rank ("rank") features; scales from the training fold."""
    x = np.atleast_2d(np.asarray(x, float))
    out = np.full(len(x), np.nan)
    for _, train, test in louo_folds(units):
        if kind == "z":
            out[test] = (x[test] / rms(x[train])).sum(axis=1)
        else:
            out[test] = sum(signed_rank(x[test, j], x[train, j]) for j in range(x.shape[1]))
    return out


def pair_score_from_margin(m: np.ndarray) -> np.ndarray:
    return np.where(m > 0, 1.0, np.where(m < 0, 0.0, 0.5))


def log_loss_from_margin(m: np.ndarray) -> np.ndarray:
    """-log sigma(m), stable."""
    return np.logaddexp(0.0, -np.asarray(m, float))


def pair_features(pf: pd.DataFrame, esm: pd.Series, llm_col: str = "p_all6") -> pd.DataFrame:
    """One row per pair: unit, stratum, d_esm and d_llm (tolerated minus broken, LLM score from llm_col), and
    whether the LLM score is missing on a variant (then d_llm = 0: no signal)."""
    pf = pf.copy()
    pf["llm"] = pf[llm_col].astype(float)
    pf["esm"] = pf["item_id"].map(esm)
    wide = pf.pivot(index="pair_id", columns="kind", values=["llm", "esm"])
    meta = pf.drop_duplicates("pair_id").set_index("pair_id")[["unit", "stratum"]]
    out = meta.loc[wide.index].copy()
    out["d_esm"] = (wide[("esm", "tolerated")] - wide[("esm", "broken")]).to_numpy()
    d_llm = (wide[("llm", "tolerated")] - wide[("llm", "broken")]).to_numpy()
    out["llm_missing"] = np.isnan(d_llm)
    out["d_llm"] = np.where(np.isnan(d_llm), 0.0, d_llm)
    return out.reset_index()


def main() -> None:
    from foldrecall import stats

    pf_path, base_dir, out_prefix = sys.argv[1:4]
    pathlib.Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    base = pd.read_csv(runs / base_dir / "baselines.csv").set_index("item_id")
    pairs = (
        pair_features(pd.read_csv(pf_path), base["esm2_pll"]).sort_values("pair_id").reset_index(drop=True)
    )
    units, ids = pairs["unit"].to_numpy(), pairs["pair_id"].to_numpy()
    assert pairs["d_esm"].notna().all()
    print(
        f"{len(pairs)} pairs, {len(np.unique(units))} units; pairs without any LLM answer on a variant: "
        f"{int(pairs['llm_missing'].sum())}; ESM-2 wrong on {int((pairs['d_esm'] < 0).sum())}, "
        f"tied on {int((pairs['d_esm'] == 0).sum())}"
    )
    feats = {"esm2": ["d_esm"], "llm": ["d_llm"], "esm2+llm": ["d_esm", "d_llm"]}
    held, fold_w = {}, {}
    for name, cols in feats.items():
        margins, w = louo_logistic(pairs[cols].to_numpy(), units)
        held[name] = margins
        fold_w[name] = w
    held["nofit_z"] = louo_nofit(pairs[["d_esm", "d_llm"]].to_numpy(), units, "z")
    held["nofit_rank"] = louo_nofit(pairs[["d_esm", "d_llm"]].to_numpy(), units, "rank")
    held["esm2_raw"] = pairs["d_esm"].to_numpy()  # the registered reference, no model at all

    rows, per_pair = [], pairs[["pair_id", "unit", "stratum", "d_esm", "d_llm", "llm_missing"]].copy()
    for name, m in held.items():
        sc = pair_score_from_margin(m)
        acc = stats.summary_row(sc, units)
        row = {
            "method": name,
            "n_pairs": acc["n_pairs"],
            "n_units": acc["n_units"],
            "accuracy": acc["mean"],
            "acc_ci_low": acc["ci_low"],
            "acc_ci_high": acc["ci_high"],
            "ties": int((sc == 0.5).sum()),
        }
        per_pair[f"score_{name}"] = sc
        if name in feats:
            ll = log_loss_from_margin(m)
            lrow = stats.summary_row(ll, units)
            row.update({"log_loss": lrow["mean"], "ll_ci_low": lrow["ci_low"], "ll_ci_high": lrow["ci_high"]})
            per_pair[f"logloss_{name}"] = ll
            w = fold_w[name]
            for j, c in enumerate(feats[name]):
                row[f"w_{c}_mean"], row[f"w_{c}_min"], row[f"w_{c}_max"] = (
                    w[:, j].mean(),
                    w[:, j].min(),
                    w[:, j].max(),
                )
        rows.append(row)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(
        "A3 (EXPLORATORY): leave-one-unit-out held-out performance (log-loss: lower is better; ln 2 = 0.693 is "
        "chance)"
    )
    print(res.round(4).to_string(index=False))

    tests = []
    for metric, col in (("log_loss", "logloss"), ("accuracy", "score")):
        d = stats.paired_difference(
            per_pair[f"{col}_esm2+llm"], per_pair[f"{col}_esm2"], units, ids_a=ids, ids_b=ids
        )
        tests.append(
            {
                "comparison": f"esm2+llm - esm2 ({metric})",
                "family": "A3 (Holm over 2)",
                "diff": d.diff,
                "ci_low": d.ci_low,
                "ci_high": d.ci_high,
                "p": d.p,
                "n_units": d.n_units,
            }
        )
    for name in ("llm", "nofit_z", "nofit_rank"):
        d = stats.paired_difference(
            per_pair[f"score_{name}"], per_pair["score_esm2"], units, ids_a=ids, ids_b=ids
        )
        tests.append(
            {
                "comparison": f"{name} - esm2 (accuracy)",
                "family": "descriptive (no test)",
                "diff": d.diff,
                "ci_low": d.ci_low,
                "ci_high": d.ci_high,
                "p": np.nan,
                "n_units": d.n_units,
            }
        )
    tests = pd.DataFrame(tests)
    fam = tests["family"].str.startswith("A3")
    tests.loc[fam, "p_holm"] = stats.holm(tests.loc[fam, "p"].to_numpy())
    print(tests.round(4).to_string(index=False))

    esm_ok = per_pair["score_esm2"] == 1.0
    flips = []
    for name in ("esm2+llm", "nofit_z", "nofit_rank"):
        ok = per_pair[f"score_{name}"] == 1.0
        flips.append(
            {
                "method": name,
                "esm2_wrong_or_tied": int((~esm_ok).sum()),
                "fixed": int((ok & ~esm_ok).sum()),
                "broken": int((~ok & esm_ok).sum()),
            }
        )
    flips = pd.DataFrame(flips)
    print("\npairs that change against ESM-2 alone (held out)")
    print(flips.to_string(index=False))

    # sensitivity (descriptive, no test): the LLM feature from ONE registered answer set instead of six answers
    pf = pd.read_csv(pf_path)
    sens = []
    for col in ("p_fable_M", "p_opus_M", "p_sonnet_M"):
        alt = pair_features(pf, base["esm2_pll"], col).sort_values("pair_id").reset_index(drop=True)
        assert list(alt["pair_id"]) == list(ids)
        m, _ = louo_logistic(alt[["d_esm", "d_llm"]].to_numpy(), units)
        sc, ll = pair_score_from_margin(m), log_loss_from_margin(m)
        da = stats.paired_difference(sc, per_pair["score_esm2"], units, ids_a=ids, ids_b=ids)
        dl = stats.paired_difference(ll, per_pair["logloss_esm2"], units, ids_a=ids, ids_b=ids)
        sens.append(
            {
                "llm_feature": col,
                "n_missing_pairs": int(alt["llm_missing"].sum()),
                "accuracy": da.mean_a,
                "acc_diff_vs_esm2": da.diff,
                "acc_ci_low": da.ci_low,
                "acc_ci_high": da.ci_high,
                "log_loss": dl.mean_a,
                "ll_diff_vs_esm2": dl.diff,
                "ll_ci_low": dl.ci_low,
                "ll_ci_high": dl.ci_high,
                "corr_d_esm_d_llm": float(np.corrcoef(alt["d_esm"], alt["d_llm"])[0, 1]),
            }
        )
    sens = pd.DataFrame(sens)
    print("\nsensitivity: ESM-2 + ONE answer set (arm M of one model), held out; descriptive")
    print(sens.round(4).to_string(index=False))
    sens.to_csv(f"{out_prefix}_single_answer.csv", index=False)

    # by stratum (descriptive, no test): does the added value also hold on designed domains, which cannot be
    # recalled by name? Same held-out predictions, split after the fact.
    strat = []
    for stratum, g in per_pair.groupby("stratum"):
        u, gid = g["unit"].to_numpy(), g["pair_id"].to_numpy()
        row = {"stratum": stratum, "n_pairs": len(g), "n_units": len(np.unique(u))}
        for name in ("esm2", "llm", "esm2+llm", "nofit_z"):
            row[f"acc_{name}"] = stats.unit_means(g[f"score_{name}"].to_numpy(), u)[1]
        d = stats.paired_difference(g["score_esm2+llm"], g["score_esm2"], u, ids_a=gid, ids_b=gid)
        dl = stats.paired_difference(g["logloss_esm2+llm"], g["logloss_esm2"], u, ids_a=gid, ids_b=gid)
        row.update(
            {
                "acc_diff": d.diff,
                "acc_ci_low": d.ci_low,
                "acc_ci_high": d.ci_high,
                "ll_diff": dl.diff,
                "ll_ci_low": dl.ci_low,
                "ll_ci_high": dl.ci_high,
            }
        )
        strat.append(row)
    strat = pd.DataFrame(strat)
    print("\nby stratum (held-out predictions of the 100-fold run, split afterwards; descriptive)")
    print(strat.round(4).to_string(index=False))
    strat.to_csv(f"{out_prefix}_by_stratum.csv", index=False)

    w_all = fit_logistic_no_intercept(
        pairs[["d_esm", "d_llm"]].to_numpy() / rms(pairs[["d_esm", "d_llm"]].to_numpy())
    )
    print(
        f"\nall-data fit (description only, not validated): standardised w_esm {w_all[0]:.3f}, w_llm {w_all[1]:.3f}"
    )
    corr = float(np.corrcoef(pairs["d_esm"], pairs["d_llm"])[0, 1])
    print(f"correlation of d_esm and d_llm over pairs: {corr:.3f}")

    out = pathlib.Path(out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    res["lambda"] = LAMBDA
    res["corr_d_esm_d_llm"] = corr
    res.to_csv(f"{out}_cv.csv", index=False)
    tests.to_csv(f"{out}_tests.csv", index=False)
    flips.to_csv(f"{out}_changes.csv", index=False)
    per_pair.to_csv(f"{out}_heldout.csv", index=False)
    print("wrote", f"{out}_*.csv (EXPLORATORY)")


if __name__ == "__main__":
    main()
