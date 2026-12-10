"""Measurement C: is a domain's wild-type sequence in a public text corpus, and are answers better?

Pure functions over the tables written by steps/run_corpus_search.py. Statistic: unit-weighted accuracy of
the found domains minus that of the not-found domains (found = a wild-type window has a count above 0).
Interval: units resampled with replacement. Test: found flags permuted between units with the same number of
domains (related domains stay together), two-sided Monte Carlo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from foldrecall import stats

FORM = "ids"
W_PRIMARY, W_STRICT = 16, 24
MAX_SHUFFLES_FOUND = 5  # shuffled items found at a window length; above this the length is not specific
MIN_UNITS = 10  # units per group needed for an interval or a test
N_BOOT, N_PERM, SEED = 10_000, 100_000, 0
ALPHA = 0.05
KINDS = ("wt", "shuffled")
TESTED = ("score_fable_L", "score_opus_L", "score_sonnet_L")  # arm L: the three registered tests
DESCRIBED = (
    "score_fable_M",
    "score_opus_M",
    "score_sonnet_M",
    "score_burial_rule",
    "score_esm2_pll",
    "score_esmfold_plddt",
)
BURIAL = "score_burial_rule"
SUBSETS = ("all", "natural", "design")  # the small provenance groups: not split
_CHUNK = 5_000


def sequence_table(
    summary: pd.DataFrame, ids: pd.DataFrame, lengths: tuple[int, ...] = (W_PRIMARY, W_STRICT)
) -> pd.DataFrame:
    """One row per listed item and window length: was it asked completely, and was it found.

    complete  every window got an answer and at least one window could be asked;
    found     at least one window has a count above 0;      covered  all of them have.
    An item that is absent from the summary, or has a failed query, is incomplete and its found / covered are
    missing (<NA>): a query that failed is never read as "not in the corpus".
    """
    summary = summary[summary["form"] == FORM]
    if summary.duplicated(["id", "w"]).any():
        raise ValueError("the summary has two rows for one item and window length")
    if ids["item_id"].duplicated().any():
        raise ValueError("an item is listed twice")
    unknown = set(ids["kind"]) - set(KINDS)
    if unknown:
        raise ValueError(f"unknown kinds {sorted(unknown)}")
    keyed = summary.set_index(["id", "w"])
    rows = []
    for item_id, kind in zip(ids["item_id"], ids["kind"], strict=True):
        for w in lengths:
            row = {
                "item_id": item_id,
                "kind": kind,
                "w": w,
                "complete": False,
                "found": pd.NA,
                "covered": pd.NA,
                "n_windows": 0,
                "n_counted": 0,
                "n_error": 0,
                "n_nonzero": 0,
                "frac_nonzero": np.nan,
                "max_count": np.nan,
            }
            if (item_id, w) in keyed.index:
                s = keyed.loc[(item_id, w)]
                counted, errors, nonzero = int(s["n_counted"]), int(s["n_error"]), int(s["n_nonzero"])
                if nonzero > counted:
                    raise ValueError(f"{item_id}: more windows found than counted")
                complete = errors == 0 and counted > 0
                row.update(
                    {
                        "complete": complete,
                        "n_windows": int(s["n_windows"]),
                        "n_counted": counted,
                        "n_error": errors,
                        "n_nonzero": nonzero,
                    }
                )
                if complete:
                    row.update(
                        {
                            "found": nonzero > 0,
                            "covered": nonzero == counted,
                            "frac_nonzero": nonzero / counted,
                            "max_count": float(s["max_count"]),
                        }
                    )
            rows.append(row)
    table = pd.DataFrame(rows)
    for column in ("found", "covered"):
        table[column] = table[column].astype("boolean")
    return table


def domain_table(seqs: pd.DataFrame, items: pd.DataFrame, strata: pd.DataFrame) -> pd.DataFrame:
    """One row per domain: its wild type and its shuffle at each window length, with split, units, provenance.

    items: item_id, domain, kind, split for the wild-type and shuffled items (one of each per domain).
    strata: domain, provenance, unit_corrected, registered_unit.
    """
    items = items[items["kind"].isin(KINDS)]
    if items.duplicated(["domain", "kind"]).any():
        raise ValueError("a domain has two items of one kind")
    merged = seqs.merge(
        items[["item_id", "domain", "split"]], on="item_id", how="left", validate="many_to_one"
    )
    if merged["domain"].isna().any():
        raise ValueError("a searched item is not a wild-type or shuffled item of the item table")
    out = items[["domain", "split"]].drop_duplicates().sort_values("domain").reset_index(drop=True)
    if out["domain"].duplicated().any():
        raise ValueError("a domain is in two splits")
    for kind in KINDS:
        for w in sorted(merged["w"].unique()):
            part = merged[(merged["kind"] == kind) & (merged["w"] == w)].set_index("domain")
            for source, name, absent in (
                ("complete", "complete", False),
                ("found", "found", pd.NA),
                ("covered", "covered", pd.NA),
                ("frac_nonzero", "frac", np.nan),
                ("max_count", "max", np.nan),
            ):
                lookup = part[source].to_dict()  # a domain that was not searched: absent
                out[f"{kind}_{name}_{w}"] = [lookup.get(d, absent) for d in out["domain"]]
            out[f"{kind}_complete_{w}"] = out[f"{kind}_complete_{w}"].astype(bool)
            for name in ("found", "covered"):
                out[f"{kind}_{name}_{w}"] = out[f"{kind}_{name}_{w}"].astype("boolean")
    keyed = strata.set_index("domain")
    missing = set(out["domain"]) - set(keyed.index)
    if missing:
        raise ValueError(f"{len(missing)} domains have no provenance row")
    out["provenance"] = out["domain"].map(keyed["provenance"])
    out["unit_corrected"] = out["domain"].map(keyed["unit_corrected"])
    out["unit_registered"] = out["domain"].map(keyed["registered_unit"])
    return out


def specificity_gate(domains: pd.DataFrame) -> dict:
    """The primary window length, decided by the shuffled items alone (never by a wild type or an answer).

    16 if at most MAX_SHUFFLES_FOUND shuffles are found at 16; otherwise 24 under the same rule; otherwise
    none. Undecided (None, with the reason) while a shuffle is incomplete at a length that has to be read.
    """
    out = {"primary_w": None, "n_shuffles": len(domains), "max_allowed": MAX_SHUFFLES_FOUND, "reason": ""}
    for w in (W_PRIMARY, W_STRICT):
        complete = domains[f"shuffled_complete_{w}"]
        out[f"shuffles_complete_{w}"] = int(complete.sum())
        out[f"shuffles_found_{w}"] = int(domains.loc[complete, f"shuffled_found_{w}"].sum())
    for w in (W_PRIMARY, W_STRICT):
        if out[f"shuffles_complete_{w}"] < len(domains):
            out["reason"] = (
                f"undecided: {len(domains) - out[f'shuffles_complete_{w}']} shuffles incomplete at {w}"
            )
            return out
        if out[f"shuffles_found_{w}"] <= MAX_SHUFFLES_FOUND:
            out["primary_w"] = w
            out["reason"] = f"{out[f'shuffles_found_{w}']} of {len(domains)} shuffles found at {w}"
            return out
    out["reason"] = "neither length is specific: no comparison of accuracies"
    return out


def _five(values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"min": np.nan, "q1": np.nan, "median": np.nan, "q3": np.nan, "max": np.nan}
    q = np.percentile(values, [0, 25, 50, 75, 100])
    return dict(zip(("min", "q1", "median", "q3", "max"), map(float, q), strict=True))


def description(domains: pd.DataFrame, lengths: tuple[int, ...] = (W_PRIMARY, W_STRICT)) -> pd.DataFrame:
    """Counts of found and covered sequences, and the distributions behind them, per scope, kind and length."""
    test = domains["split"] == "test"
    scopes = [("all domains", np.ones(len(domains), bool)), ("test", test.to_numpy())]
    scopes += [
        (f"test: {name}", (test & (domains["provenance"] == name)).to_numpy())
        for name in ("natural", "natural_construct", "design_pdb", "design")
    ]
    rows = []
    for scope, mask in scopes:
        part = domains[mask]
        for kind in KINDS:
            for w in lengths:
                done = part[part[f"{kind}_complete_{w}"]]
                found = int(done[f"{kind}_found_{w}"].sum())
                row = {
                    "scope": scope,
                    "kind": kind,
                    "w": w,
                    "n": len(part),
                    "n_complete": len(done),
                    "n_found": found,
                    "n_covered": int(done[f"{kind}_covered_{w}"].sum()),
                    "share_found": found / len(done) if len(done) else np.nan,
                }
                row.update({f"frac_{k}": v for k, v in _five(done[f"{kind}_frac_{w}"]).items()})
                row.update({f"count_{k}": v for k, v in _five(done[f"{kind}_max_{w}"]).items()})
                rows.append(row)
    return pd.DataFrame(rows)


def _layout(scores, domain, unit, found) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Per-domain totals, the unit index of each domain and the domain-by-unit membership matrix."""
    frame = pd.DataFrame(
        {
            "domain": np.asarray(domain),
            "unit": np.asarray(unit),
            "found": np.asarray(found, dtype=bool),
            "score": np.asarray(scores, dtype=float),
        }
    )
    if not np.isfinite(frame["score"]).all():
        raise ValueError("a pair score is missing or not finite")
    per = frame.groupby("domain", sort=True).agg(
        unit=("unit", "first"),
        n_unit=("unit", "nunique"),
        found=("found", "first"),
        n_found=("found", "nunique"),
        total=("score", "sum"),
        n=("score", "size"),
    )
    if (per["n_unit"] != 1).any():
        raise ValueError("a domain is in two units")
    if (per["n_found"] != 1).any():
        raise ValueError("the found flag differs between the pairs of one domain")
    _, unit_idx = np.unique(per["unit"].to_numpy(), return_inverse=True)
    member = np.zeros((len(per), unit_idx.max() + 1))
    member[np.arange(len(per)), unit_idx] = 1.0
    return per, unit_idx, member


def _unit_means(
    flags: np.ndarray, total: np.ndarray, count: np.ndarray, member: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For 0/1 domain flags of shape (B, D): each unit's mean score over its flagged pairs, and whether it has any."""
    sums = (flags * total) @ member
    counts = (flags * count) @ member
    has = counts > 0
    return np.divide(sums, counts, out=np.zeros_like(sums), where=has), has


def _difference(labels: np.ndarray, total: np.ndarray, count: np.ndarray, member: np.ndarray) -> np.ndarray:
    """Found minus not found, unit-weighted, for each row of 0/1 found flags (B, D)."""
    means = []
    for flags in (labels, 1.0 - labels):
        unit_mean, has = _unit_means(flags, total, count, member)
        n = has.sum(axis=1)
        means.append(np.divide(unit_mean.sum(axis=1), n, out=np.full(len(n), np.nan), where=n > 0))
    return means[0] - means[1]


def permuted_labels(rng: np.random.Generator, found: np.ndarray, unit_idx: np.ndarray, n: int) -> np.ndarray:
    """n random relabellings, shape (n, D), as 0/1 floats.

    The found flags move between units with the same number of domains: a unit receives the whole pattern of
    another unit of its size, in random order within the unit. Related domains therefore stay together, and
    the number of found domains is the same in every relabelling.
    """
    found = np.asarray(found, dtype=float)
    out = np.empty((n, len(found)))
    sizes = np.bincount(unit_idx)
    for size in np.unique(sizes):
        units = np.flatnonzero(sizes == size)
        cols = np.stack([np.flatnonzero(unit_idx == u) for u in units])  # (units of this size, size)
        patterns = found[cols]
        order = np.argsort(rng.random((n, len(units))), axis=1)  # whose pattern each unit receives
        moved = patterns[order]  # (n, units, size)
        if size > 1:
            moved = rng.permuted(moved, axis=2)
        out[:, cols.ravel()] = moved.reshape(n, -1)
    return out


def group_difference(
    scores,
    domain,
    unit,
    found,
    *,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    seed: int = SEED,
    alpha: float = ALPHA,
    min_units: int = MIN_UNITS,
    test: bool = True,
) -> dict:
    """Accuracy on the found domains minus on the others, with its unit-bootstrap interval and permutation p.

    With fewer than min_units units in either group the means are returned and nothing else (enough = False):
    an interval or a test on a handful of units would be decoration. With test=False the interval only.
    """
    per, unit_idx, member = _layout(scores, domain, unit, found)
    flag = per["found"].to_numpy(dtype=float)
    total, count = per["total"].to_numpy(dtype=float), per["n"].to_numpy(dtype=float)
    mean_f, has_f = (x[0] for x in _unit_means(flag[None], total, count, member))
    mean_n, has_n = (x[0] for x in _unit_means(1.0 - flag[None], total, count, member))
    out = {
        "n_pairs_found": int(count[flag == 1].sum()),
        "n_pairs_not": int(count[flag == 0].sum()),
        "n_domains_found": int(flag.sum()),
        "n_domains_not": int(len(flag) - flag.sum()),
        "n_units_found": int(has_f.sum()),
        "n_units_not": int(has_n.sum()),
        "acc_found": float(mean_f[has_f].mean()) if has_f.any() else np.nan,
        "acc_not": float(mean_n[has_n].mean()) if has_n.any() else np.nan,
        "diff": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
        "boot_dropped": 0,
        "p": np.nan,
        "n_perm": 0,
    }
    out["enough"] = bool(min(out["n_units_found"], out["n_units_not"]) >= min_units)
    if has_f.any() and has_n.any():
        out["diff"] = out["acc_found"] - out["acc_not"]
    if not out["enough"]:
        return out

    rng = np.random.default_rng(seed)
    n_units = member.shape[1]
    boots = []
    for start in range(0, n_boot, _CHUNK):
        idx = rng.integers(0, n_units, size=(min(_CHUNK, n_boot - start), n_units))
        parts = []
        for mean, has in ((mean_f, has_f), (mean_n, has_n)):
            n = has[idx].sum(axis=1)
            parts.append(
                np.divide((mean * has)[idx].sum(axis=1), n, out=np.full(len(n), np.nan), where=n > 0)
            )
        boots.append(parts[0] - parts[1])
    boots = np.concatenate(boots)
    kept = boots[np.isfinite(boots)]
    out["boot_dropped"] = int(len(boots) - len(kept))  # resamples in which a group had no unit
    out["ci_low"], out["ci_high"] = (float(q) for q in np.quantile(kept, [alpha / 2, 1 - alpha / 2]))
    if not test:
        return out

    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, n_perm, _CHUNK):
        labels = permuted_labels(rng, flag, unit_idx, min(_CHUNK, n_perm - start))
        extreme += int((np.abs(_difference(labels, total, count, member)) >= abs(out["diff"]) - 1e-12).sum())
    out["p"], out["n_perm"] = (1 + extreme) / (1 + n_perm), n_perm
    return out


def accuracy_by_exposure(
    pairs: pd.DataFrame,
    domains: pd.DataFrame,
    primary_w: int,
    *,
    n_boot: int = N_BOOT,
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> pd.DataFrame:
    """Every row of analyses (2) to (5): score column x subset x definition of "in the corpus".

    pairs: pair_id, domain and score columns for the pairs of the test split (one row per pair).
    The three tested rows are arm L, all test domains, found at the primary length; their p-values are
    Holm-corrected together. Every other row is a description: an interval where both groups have enough
    units, and no p.
    """
    if primary_w not in (W_PRIMARY, W_STRICT):
        raise ValueError("the primary window length is 16 or 24")
    other_w = W_STRICT if primary_w == W_PRIMARY else W_PRIMARY
    keyed = domains.set_index("domain")
    missing = set(pairs["domain"]) - set(keyed.index)
    if missing:
        raise ValueError(f"{len(missing)} domains of the pair table were not searched")
    if not (keyed.loc[pairs["domain"], "split"] == "test").all():
        raise ValueError("a pair is not of the test split")
    provenance = pairs["domain"].map(keyed["provenance"]).to_numpy()
    unit = pairs["domain"].map(keyed["unit_corrected"]).to_numpy()
    definitions = [("found", primary_w), ("covered", primary_w), ("found", other_w)]
    rows = []
    for what, w in definitions:
        if not keyed.loc[pairs["domain"].unique(), f"wt_complete_{w}"].all():
            raise ValueError(f"a test wild type is incomplete at {w}: the search has to finish first")
        flag = pairs["domain"].map(keyed[f"wt_{what}_{w}"]).to_numpy(dtype=bool)
        for column in (*TESTED, *DESCRIBED):
            if column not in pairs.columns:
                continue
            for subset in SUBSETS:
                mask = np.ones(len(pairs), bool) if subset == "all" else provenance == subset
                tested = column in TESTED and subset == "all" and (what, w) == definitions[0]
                row = {"score": column, "subset": subset, "definition": f"{what}_{w}", "tested": tested}
                if mask.any():
                    row.update(
                        group_difference(
                            pairs.loc[mask, column],
                            pairs.loc[mask, "domain"],
                            unit[mask],
                            flag[mask],
                            n_boot=n_boot,
                            n_perm=n_perm,
                            seed=seed,
                            test=tested,
                        )
                    )
                rows.append(row)
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    family = table["tested"] & table["p"].notna()
    if family.any():
        table.loc[family, "p_holm"] = stats.holm(table.loc[family, "p"].to_numpy())
    return table


def _enough(row: pd.Series | None) -> bool:
    """A row that exists and had enough units in both groups for an interval (a missing value is a no)."""
    return row is not None and pd.notna(row["enough"]) and bool(row["enough"])


def reading(table: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    """The reading fixed in the protocol, per model. "Accuracy is higher where the wild type is in the corpus,
    beyond provenance" needs all three: (a) the tested difference is positive with Holm p below alpha, (b) the
    interval of the same difference inside the natural domains lies above 0, (c) the burial rule, which has no
    training data, shows no such difference (its interval does not lie above 0). Anything less: not shown."""
    primary = table.loc[table["tested"], "definition"]
    if primary.empty:
        return pd.DataFrame()
    primary = primary.iloc[0]

    def pick(score: str, subset: str) -> pd.Series | None:
        hit = table[
            (table["score"] == score) & (table["subset"] == subset) & (table["definition"] == primary)
        ]
        return hit.iloc[0] if len(hit) else None

    burial = pick(BURIAL, "all")
    rows = []
    for column in TESTED:
        everything, natural = pick(column, "all"), pick(column, "natural")
        if everything is None:
            continue
        a = bool(pd.notna(everything["p_holm"]) and everything["p_holm"] < alpha and everything["diff"] > 0)
        b = bool(_enough(natural) and natural["ci_low"] > 0)
        c = bool(_enough(burial) and not burial["ci_low"] > 0)
        rows.append(
            {
                "score": column,
                "definition": primary,
                "diff": everything["diff"],
                "p_holm": everything["p_holm"],
                "a_tested_difference": a,
                "b_inside_natural": b,
                "c_burial_rule_shows_none": c,
                "reading": "shown" if a and b and c else "not shown",
            }
        )
    return pd.DataFrame(rows)


def recognition_table(arm_p: pd.DataFrame, domains: pd.DataFrame, w: int) -> pd.DataFrame:
    """Per model, the test domains found / not found against recognised / not recognised in arm P (counts)."""
    keyed = domains[domains["split"] == "test"].set_index("domain")
    rows = []
    for model, part in arm_p.groupby("model", sort=True):
        part = part[part["domain"].isin(keyed.index)]
        if part["domain"].duplicated().any():
            raise ValueError(f"{model}: a domain has two arm P rows")
        found = part["domain"].map(keyed[f"wt_found_{w}"]).to_numpy(dtype=bool)
        known = part["recognised_corrected"].to_numpy(dtype=bool)
        row = {
            "model": model,
            "w": w,
            "n_domains": len(part),
            "found_recognised": int((found & known).sum()),
            "found_not_recognised": int((found & ~known).sum()),
            "not_found_recognised": int((~found & known).sum()),
            "not_found_not_recognised": int((~found & ~known).sum()),
        }
        row["share_recognised_found"] = known[found].mean() if found.any() else np.nan
        row["share_recognised_not_found"] = known[~found].mean() if (~found).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
