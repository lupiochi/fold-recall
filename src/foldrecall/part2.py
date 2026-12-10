"""Part 2 (arm F): the pure functions behind the registered tests (PROTOCOL.md, 9 Dec 01:10 and its 01:45 clarification).

scripts/analyze_part2.py reads the files and prints; everything that decides a number lives here so that it can be
tested on small tables. Conventions are arm O's (foldrecall.openarm): a pair scores 1 / 0.5 / 0, accuracies are
unit-weighted on the corrected units with the registered units beside, intervals are a unit bootstrap of 10,000 draws
with seed 0, and every test is a sign-flip test over units.

What is specific to part 2:

* the "related" test domains (a P_wide-only training domain has E <= 1e-3 to them), which define registered test 3;
* the masking test (4): D = score with the substituted residue masked minus the mean score with three other residues
  masked, compared between broken and tolerated variants over units;
* the contrast of the F3-minus-F1 gain on related pairs and on the other pairs (an interval, no p-value);
* the composition control (PROTOCOL.md 9 Dec 09:42): the score of a variant on its residue shuffles and the rule that
  reads F1's accuracy on them as "composition suffices", "order is needed", "part of it" or "not decided";
* the reading rules, written once here so that the verdicts are computed and not re-argued after the numbers.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from foldrecall import baselines, stats
from foldrecall import finetune as ft

EVALUE_RELATED = 1e-3            # the pool's rule: a domain at or below this to a benchmark domain is related to it
EVALUE_LISTED = 0.1              # the related-pairs file lists every pair up to this
LEARNED_FLOOR = 0.55             # F1's validation accuracy must exceed this at some epoch, else "not learned"
ALPHA = 0.05
REGISTERED_SHA256 = {
    "p2_pool_domains.csv": "1e2bcc9c7e449c35a6624d1cebe371db35342c7e9724719cb347c5f518df680e",
    "p2_pool_related_pairs.csv": "fc83989a4cbaaf51bf105dbc15a81beb910568ecd4f9d6ef0d19d5e13e548e34",
}
MASK_COLUMNS = ("mask_id", "base_item_id", "which", "domain", "unit", "kind", "pair")
SHUFFLE_COLUMNS = ("shuf_id", "base_item_id", "which", "domain", "unit", "kind", "pair")
COMPOSITION_MARGIN = 0.10        # registered 9 Dec 09:42: "composition suffices" tolerates a fall of up to this much
VERDICTS = ("composition suffices", "order is needed", "part of it", "not decided")
EVALUE_BINS = (f"E <= {EVALUE_RELATED:g}", f"{EVALUE_RELATED:g} < E <= {EVALUE_LISTED:g}", f"E > {EVALUE_LISTED:g}")


# ------------------------------------------------------------------------------------------------ inputs
def check_registered(path: str | Path, name: str) -> str:
    """sha256 of a pool file, refused if it is not the file the registration names."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != REGISTERED_SHA256[name]:
        raise ft.FinetuneError(f"{path} is not the registered {name}: sha256 {digest}, "
                               f"registered {REGISTERED_SHA256[name]}")
    return digest


def related_test_domains(pool: pd.DataFrame, related_pairs: pd.DataFrame,
                         evalue_max: float = EVALUE_RELATED) -> set[str]:
    """Benchmark domains with E <= `evalue_max` to a P_wide-only domain (eligible, and related to some benchmark
    domain: the domains P_clean drops). Registered test 3 is restricted to the pairs of these domains."""
    wide_only = set(pool.loc[pool["eligible"].astype(bool) & (pool["min_evalue"] <= evalue_max), "domain"])
    hits = related_pairs[(related_pairs["evalue"] <= evalue_max) & related_pairs["pool_domain"].isin(wide_only)]
    return set(hits["benchmark_domain"])


def nearest_evalue(related_pairs: pd.DataFrame, train_domains: Sequence[str],
                   test_domains: Sequence[str]) -> pd.Series:
    """For each test domain, the smallest E to a domain the arm trained on, from the listed pairs (E <= 0.1).
    A domain with no listed pair gets +inf (nothing within the listing)."""
    listed = related_pairs[related_pairs["pool_domain"].isin(set(train_domains))]
    best = listed.groupby("benchmark_domain")["evalue"].min()
    return pd.Series({d: float(best.get(d, math.inf)) for d in test_domains}, name="nearest_evalue")


def evalue_bin(evalue: float) -> str:
    if evalue <= EVALUE_RELATED:
        return EVALUE_BINS[0]
    return EVALUE_BINS[1] if evalue <= EVALUE_LISTED else EVALUE_BINS[2]


# ------------------------------------------------------------------------------------------------ training curve
def learned(curve: Sequence[Mapping[str, Any]], floor: float = LEARNED_FLOOR) -> bool:
    """True iff the validation accuracy exceeded `floor` at some trained epoch (epoch 0 is the untrained model)."""
    trained = [row["val_accuracy"] for row in curve if row["epoch"] >= 1]
    return bool(trained) and max(trained) > floor


# ------------------------------------------------------------------------------------------------ masking test
def masking_table(mask_private: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    """One row per test variant with the scores s_p, s_q1..s_q3 and D = s_p - mean(s_q). D is missing unless all four
    scores are finite."""
    missing = [c for c in MASK_COLUMNS if c not in mask_private]
    if missing:
        raise ft.FinetuneError(f"the masked-item table lacks {missing}")
    frame = mask_private.assign(score=mask_private["mask_id"].map(scores).astype(float))
    wide = frame.pivot(index="base_item_id", columns="which", values="score")
    for name in ("p", "q1", "q2", "q3"):
        if name not in wide:
            raise ft.FinetuneError(f"no masked item of kind {name!r}")
    meta = frame.drop_duplicates("base_item_id").set_index("base_item_id")[["domain", "unit", "kind", "pair"]]
    table = meta.join(wide[["p", "q1", "q2", "q3"]])
    controls = table[["q1", "q2", "q3"]].to_numpy(dtype=float)
    s_p = table["p"].to_numpy(dtype=float)
    ok = np.isfinite(s_p) & np.isfinite(controls).all(axis=1)
    d = np.full(len(table), np.nan)
    for i in np.flatnonzero(ok):
        d[i] = ft.masking_effect(s_p[i], controls[i])
    table["D"] = d
    return table.reset_index()


def masking_test(table: pd.DataFrame, unit_of: Mapping[str, str] | None, label: Mapping[str, Any],
                 tested: bool) -> dict[str, Any]:
    """Mean over units of [mean D of broken variants - mean D of tolerated variants], with its unit-bootstrap interval
    and (when `tested`) the sign-flip p against 0. A positive value means that masking the substituted residue
    raises the score of harmful substitutions more than it does for harmless ones, which is what reading the
    substitution predicts. A unit with no usable variant of one class is left out and counted."""
    units = table["domain"].map(unit_of) if unit_of is not None else table["unit"]
    usable = table.assign(unit_used=units).dropna(subset=["D"])
    per = usable.groupby(["unit_used", "kind"])["D"].mean().unstack()
    for kind in ("broken", "tolerated"):
        if kind not in per:
            per[kind] = np.nan
    both = per.dropna(subset=["broken", "tolerated"])
    row = dict(label)
    row.update(n_variants=int(len(table)), n_missing=int(table["D"].isna().sum()),
               n_units_total=int(pd.Series(units).nunique()), n_units=int(len(both)))
    if not len(both):
        row.update(mean_D_broken=math.nan, mean_D_tolerated=math.nan, diff=math.nan, ci_low=math.nan, ci_high=math.nan,
                   p=math.nan, p_method="", units_positive=0, units_negative=0, tested=tested)
        return row
    delta = (both["broken"] - both["tolerated"]).to_numpy(dtype=float)
    lo, hi = stats.unit_bootstrap_ci(delta, both.index.to_numpy())
    result = stats.sign_flip_test(delta) if tested else None
    row.update(mean_D_broken=float(both["broken"].mean()), mean_D_tolerated=float(both["tolerated"].mean()),
               diff=float(delta.mean()), ci_low=lo, ci_high=hi, p=result.p if result else math.nan,
               p_method=result.method if result else "", units_positive=int((delta > 0).sum()),
               units_negative=int((delta < 0).sum()), tested=tested)
    return row


# ------------------------------------------------------------------------------------------------ composition control
def hydropathy_sum(seq: str) -> float:
    """Sum of the Kyte-Doolittle hydropathy of the residues of `seq`, added in tenths as integers so that two sequences
    with the same composition give exactly the same number whatever the order (a float sum does not, and a pair whose
    variants carry the same composition would then be decided by rounding noise instead of being a tie)."""
    return sum(round(baselines.KYTE_DOOLITTLE[r] * 10) for r in seq) / 10


def shuffle_scores(shuf_private: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    """One row per test variant (index: its item id) with the scores of its shuffles `s1`..`sn` and `s_mean`, their
    mean. `s_mean` is missing unless every shuffle has a finite score, and it is the score used for the pair outcome."""
    missing = [c for c in SHUFFLE_COLUMNS if c not in shuf_private]
    if missing:
        raise ft.FinetuneError(f"the shuffled-item table lacks {missing}")
    frame = shuf_private.assign(score=shuf_private["shuf_id"].map(scores).astype(float))
    wide = frame.pivot(index="base_item_id", columns="which", values="score")
    names = [f"s{k}" for k in range(1, ft.N_SHUFFLES + 1)]
    for name in names:
        if name not in wide:
            raise ft.FinetuneError(f"no shuffled item of kind {name!r}")
    wide = wide[names]
    values = wide.to_numpy(dtype=float)
    mean = np.full(len(wide), np.nan)
    ok = np.isfinite(values).all(axis=1)
    mean[ok] = values[ok].mean(axis=1)
    wide["s_mean"] = mean
    return wide


def composition_reading(a_shuf: Mapping[str, Any], delta: Mapping[str, Any],
                        margin: float = COMPOSITION_MARGIN) -> dict[str, Any]:
    """The registered reading of a model's accuracy on residue shuffles (PROTOCOL.md 9 Dec 09:42), from two rows with
    `ci_low` and `ci_high`: the accuracy on the shuffles, and delta = accuracy on the shuffles minus accuracy on the
    real variants. The four verdicts are mutually exclusive.

    composition suffices  above chance on shuffles (lower end of the accuracy interval above 0.5) and the lower end of
                          delta's interval at or above -margin;
    order is needed       the accuracy interval's lower end at or below 0.5 and delta's upper end below 0;
    part of it            above chance on shuffles, delta's upper end below 0, and not "composition suffices";
    not decided           anything else."""
    ends = [a_shuf["ci_low"], a_shuf["ci_high"], delta["ci_low"], delta["ci_high"]]
    if not all(math.isfinite(float(x)) for x in ends):
        raise ft.FinetuneError("the composition reading needs finite intervals for the accuracy and its change")
    above = bool(a_shuf["ci_low"] > 0.5)
    drops = bool(delta["ci_high"] < 0)
    suffices = above and bool(delta["ci_low"] >= -margin)
    verdict = ("composition suffices" if suffices else "order is needed" if (not above and drops)
               else "part of it" if (above and drops) else "not decided")
    return {"verdict": verdict, "above_chance_on_shuffles": above, "delta_upper_below_zero": drops,
            "delta_lower_at_or_above_minus_margin": bool(delta["ci_low"] >= -margin), "margin": margin}


# ------------------------------------------------------------------------------------------------ Claude masking test
def claude_mask_pairs(pairs: pd.DataFrame, seed: int = ft.SEED) -> pd.DataFrame:
    """One test pair from each corrected unit (PROTOCOL.md, Claude masking test): the pair is drawn by a generator keyed on
    the unit, so the draw of a unit does not depend on the other units, and both variants of the pair are kept, so
    every unit has a broken and a tolerated variant in the masking contrast."""
    for column in ("pair_id", "unit_corrected", "id_tol", "id_brk"):
        if column not in pairs:
            raise ft.FinetuneError(f"the pair table lacks {column!r}")
    rows = []
    for unit, group in pairs.sort_values("pair_id").groupby("unit_corrected"):
        digest = hashlib.sha256(f"{seed}|claude-mask|{unit}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        rows.append(group.iloc[int(rng.integers(len(group)))])
    return pd.DataFrame(rows).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ related versus other
def gain_contrast(gain: Sequence[float], related: Sequence[bool], units: Sequence[Any], n_boot: int = 10000,
                  seed: int = 0, alpha: float = ALPHA) -> dict[str, Any]:
    """The gain (per-pair score of one arm minus the other) on related pairs minus the gain on the other pairs.

    Each side is the mean over units of the unit's mean gain on its pairs of that side; the interval resamples UNITS
    with replacement, as everywhere in this project, and the difference is recomputed in each draw. A draw in which
    one side has no unit is discarded and counted. This is an interval only, as registered (01:45): no p-value."""
    g = np.asarray(gain, dtype=float)
    r = np.asarray(related, dtype=bool)
    if g.shape != r.shape or len(np.asarray(units)) != len(g):
        raise ValueError("gain, related and units must have one entry per pair")
    labels, inverse = np.unique(np.asarray(units), return_inverse=True)
    n = len(labels)

    def per_unit(mask: np.ndarray) -> np.ndarray:
        total = np.bincount(inverse, weights=np.where(mask, g, 0.0), minlength=n)
        count = np.bincount(inverse, weights=mask.astype(float), minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count > 0, total / count, np.nan)

    mean_r, mean_o = per_unit(r), per_unit(~r)
    out: dict[str, Any] = {"n_pairs_related": int(r.sum()), "n_pairs_other": int((~r).sum()),
                           "n_units_related": int(np.isfinite(mean_r).sum()),
                           "n_units_other": int(np.isfinite(mean_o).sum())}
    if not out["n_units_related"] or not out["n_units_other"]:
        out.update(gain_related=math.nan, gain_other=math.nan, difference=math.nan, ci_low=math.nan,
                   ci_high=math.nan, n_draws_discarded=0, excludes_zero=False)
        return out
    gain_r, gain_o = float(np.nanmean(mean_r)), float(np.nanmean(mean_o))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(n_boot, n))
    sample_r, sample_o = mean_r[draws], mean_o[draws]
    has_r, has_o = np.isfinite(sample_r), np.isfinite(sample_o)
    count_r, count_o = has_r.sum(axis=1), has_o.sum(axis=1)
    ok = (count_r > 0) & (count_o > 0)
    diff = np.full(n_boot, np.nan)
    diff[ok] = (np.where(has_r, sample_r, 0.0).sum(axis=1)[ok] / count_r[ok]
                - np.where(has_o, sample_o, 0.0).sum(axis=1)[ok] / count_o[ok])
    lo, hi = (float(x) for x in np.percentile(diff[ok], [100 * alpha / 2, 100 * (1 - alpha / 2)]))
    out.update(gain_related=gain_r, gain_other=gain_o, difference=gain_r - gain_o, ci_low=lo, ci_high=hi,
               n_draws_discarded=int((~ok).sum()), excludes_zero=bool(lo > 0 or hi < 0))
    return out


# ------------------------------------------------------------------------------------------------ reading rules
def _row(table: pd.DataFrame, comparison: str, units: str) -> pd.Series:
    part = table[(table["comparison"] == comparison) & (table["units"] == units)]
    if len(part) != 1:
        raise ft.FinetuneError(f"expected one row for {comparison!r} on {units!r} units, found {len(part)}")
    return part.iloc[0]


def reading_rules(tests: pd.DataFrame, masking_f1: Mapping[str, Any], contrast: Mapping[str, Any],
                  f1_learned: bool, units: str = "corrected", alpha: float = ALPHA) -> dict[str, Any]:
    """The registered reading rules (PROTOCOL.md 9 Dec 01:10, tightened at 01:45), evaluated on one unit definition
    (the corrected units decide). `tests` holds the Holm-adjusted rows of tests 1 to 3 as written by
    openarm.add_holm, with the comparison names `T1`, `T2`, `T3`; `masking_f1` is the tested masking row of F1."""
    t1, t2, t3 = (_row(tests, name, units) for name in ("T1", "T2", "T3"))

    def holds(row: pd.Series) -> bool:
        return bool(row["p_holm"] < alpha and row["diff"] > 0)

    masking_ok = bool(masking_f1["p"] < alpha and masking_f1["diff"] > 0)
    teaches = holds(t1) and holds(t2) and masking_ok
    f3_helps_related = holds(t3)
    relatives_help = bool(f3_helps_related and contrast["difference"] > 0 and contrast["excludes_zero"])
    return {
        "units": units,
        "T1_F1_minus_untrained": {"diff": float(t1["diff"]), "p_holm": float(t1["p_holm"]), "holds": holds(t1)},
        "T2_F1_minus_F0": {"diff": float(t2["diff"]), "p_holm": float(t2["p_holm"]), "holds": holds(t2)},
        "T3_F3_minus_F1_related": {"diff": float(t3["diff"]), "p_holm": float(t3["p_holm"]), "holds": holds(t3)},
        "T4_masking_F1": {"diff": float(masking_f1["diff"]), "p": float(masking_f1["p"]), "holds": masking_ok},
        "F1_validation_exceeded_floor": bool(f1_learned),
        "training_teaches_reading_the_substitution": bool(teaches),
        "what_was_learned_is_not_the_substitution": bool(holds(t1) and not holds(t2)),
        "F3_helps_on_the_related_pairs": bool(f3_helps_related),
        "trained_model_is_helped_by_relatives_of_the_test_proteins": relatives_help,
        "F1_reported_as_not_learned": not f1_learned,
    }
