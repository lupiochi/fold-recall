"""Analysis of the open-weight arm (O) and the retrieval ladder (G), as registered in PROTOCOL.md.

Pure functions on tables; steps/analyze_open_arm.py and steps/analyze_ladder_arm.py read the files and print.
Accuracies are unit-weighted on the corrected units (foldrecall.provenance.merged_units); intervals come from
a unit bootstrap (10,000 draws, seed 0). Corpus-test labels are permuted only among units of the same provenance.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from foldrecall import analysis, exposure, prompts, retrieval, stats
from foldrecall import openmodels as om

PROVENANCE = ("natural", "natural_construct", "design_pdb", "design")
UNITS = ("corrected", "registered")  # the first one decides
ALPHA = 0.05
LOW_MASS_WARNING = 0.5  # share of items with low Yes+No mass above which a row is flagged


class RecordError(ValueError):
    """An output file that is not one run of one model, one read-out (and one condition)."""


def load_records(path: str, readout: str, condition: str | None = None) -> pd.DataFrame:
    """The records of one output file as a table. The file must hold one model, one revision, the expected
    read-out, at most one form and (for the ladder) one condition, and no item twice."""
    records = om.read_records(path)
    if not records:
        raise RecordError(f"{path} holds no record")
    frame = pd.DataFrame(records)
    for column, expected in (("readout", readout), ("condition", condition)):
        if expected is None:
            continue
        found = set(frame[column]) if column in frame else {None}
        if found != {expected}:
            raise RecordError(f"{path}: {column} is {sorted(map(str, found))}, expected {expected!r}")
    for column in ("model", "revision", "form"):
        if column in frame and frame[column].nunique(dropna=False) != 1:
            raise RecordError(f"{path} mixes {column}s: {sorted(map(str, set(frame[column])))}")
    key = "custom_id" if readout == "V" else "item_id"
    if frame[key].duplicated().any():
        raise RecordError(f"{path} holds an item twice")
    frame["n_problems"] = frame["problems"].map(len)
    return frame


def verbal_table(frame: pd.DataFrame, lengths: Mapping[str, int]) -> pd.DataFrame:
    """V records parsed with the registered parser. A truncated or empty answer is not parsed (missing)."""
    rows = []
    for record in frame.to_dict("records"):
        text = record.get("text") or ""
        answered = record.get("result_type") == "succeeded" and not record.get("truncated") and text.strip()
        parsed = prompts.parse(text, lengths[record["item_id"]]) if answered else None
        rows.append(
            {
                "item_id": record["item_id"],
                "answered": bool(answered),
                "truncated": bool(record.get("truncated")),
                "ok": bool(parsed and parsed.ok),
                "p_ok": bool(parsed and parsed.p_ok),
                "p_fold": parsed.p_fold if parsed and parsed.p_ok else math.nan,
                "output_tokens": (record.get("usage") or {}).get("output_tokens"),
                "n_problems": record["n_problems"],
            }
        )
    return pd.DataFrame(rows)


def score_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """item_id -> score; a score that is not a finite number is missing."""
    values = pd.to_numeric(frame[column], errors="coerce").astype(float)
    return pd.Series(values.to_numpy(), index=frame["item_id"].to_numpy(), name=column)


def test_pairs(items_private: pd.DataFrame, clusters: Mapping[str, str]) -> pd.DataFrame:
    """The 200 pairs of the test split with registered and corrected units and provenance."""
    from foldrecall import provenance

    pairs = analysis.pair_table(items_private[items_private["split"] == "test"]).reset_index(drop=True)
    domains = sorted(pairs["domain"].unique())
    corrected = provenance.merged_units(domains, [clusters[d] for d in domains])
    pairs["unit_corrected"] = pairs["domain"].map(corrected)
    pairs["provenance"] = pairs["domain"].map(provenance.provenance)
    return pairs


def wt_shuffle_table(items_private: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per test domain: its wild-type and shuffled item ids, units and provenance."""
    test = items_private[items_private["split"] == "test"]
    wide = test[test["kind"].isin(["wt", "shuffled"])].pivot(index="domain", columns="kind", values="item_id")
    meta = pairs.drop_duplicates("domain").set_index("domain")[
        ["unit", "unit_corrected", "provenance", "stratum"]
    ]
    out = wide.join(meta, how="inner").reset_index().rename(columns={"wt": "id_wt", "shuffled": "id_shuf"})
    if len(out) != pairs["domain"].nunique() or out[["id_wt", "id_shuf"]].isna().any().any():
        raise ValueError("every test domain needs one wild type and one shuffle")
    return out.sort_values("domain").reset_index(drop=True)


def unit_columns(pairs: pd.DataFrame) -> dict[str, np.ndarray]:
    return {"corrected": pairs["unit_corrected"].to_numpy(), "registered": pairs["unit"].to_numpy()}


def pair_scores_and_missing(
    pairs: pd.DataFrame, scores: pd.Series, a: str = "id_tol", b: str = "id_brk"
) -> tuple[np.ndarray, np.ndarray]:
    """1 / 0.5 / 0 per row (a higher = 1) and which rows had a missing score."""
    sa = pairs[a].map(scores).to_numpy(dtype=float)
    sb = pairs[b].map(scores).to_numpy(dtype=float)
    missing = ~(np.isfinite(sa) & np.isfinite(sb))
    out = np.full(len(pairs), 0.5)
    out[~missing] = stats.pair_scores(sa[~missing], sb[~missing])
    return out, missing


def accuracy_rows(
    pairs: pd.DataFrame, scores: np.ndarray, missing: np.ndarray, label: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Unit-weighted accuracy with its unit-bootstrap interval, on both unit definitions, for all pairs and
    by provenance (corrected units) or by registered stratum. Intervals only: no test against chance."""
    rows = []
    for unit_name, unit in unit_columns(pairs).items():
        strata, column = (
            (PROVENANCE, "provenance") if unit_name == "corrected" else (("natural", "designed"), "stratum")
        )
        subsets = [("all", np.ones(len(pairs), bool))]
        subsets += [(name, (pairs[column] == name).to_numpy()) for name in strata]
        for subset, mask in subsets:
            if not mask.any():
                continue
            row = dict(label)
            row.update(
                units=unit_name,
                subset=subset,
                **stats.summary_row(scores[mask], unit[mask], seed=0),
                ties=int((scores[mask] == 0.5).sum() - missing[mask].sum()),
                n_missing=int(missing[mask].sum()),
            )
            rows.append(row)
    return rows


def paired_rows(
    pairs: pd.DataFrame,
    a: np.ndarray,
    b: np.ndarray,
    label: Mapping[str, Any],
    tested: bool,
    mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """a minus b on the same pairs, per unit definition (paired per pair, averaged within units)."""
    mask = np.ones(len(pairs), bool) if mask is None else np.asarray(mask, bool)
    ids = pairs["pair_id"].to_numpy()[mask]
    rows = []
    for unit_name, unit in unit_columns(pairs).items():
        if not mask.any():
            continue
        d = stats.paired_difference(a[mask], b[mask], unit[mask], ids_a=ids, ids_b=ids)
        row = dict(label)
        row.update(
            units=unit_name,
            tested=tested,
            acc_a=d.mean_a,
            acc_b=d.mean_b,
            diff=d.diff,
            ci_low=d.ci_low,
            ci_high=d.ci_high,
            p=d.p if tested else math.nan,
            p_method=d.p_method if tested else "",
            n_pairs=d.n_pairs,
            n_units=d.n_units,
            units_a_higher=int((d.unit_deltas > 0).sum()),
            units_a_lower=int((d.unit_deltas < 0).sum()),
        )
        rows.append(row)
    return rows


def add_holm(table: pd.DataFrame, family: Sequence[str] = ("units",)) -> pd.DataFrame:
    """Holm over the tested rows, one family per value of the `family` columns (default: per unit definition)."""
    table = table.copy()
    table["p_holm"] = math.nan
    if table.empty:
        return table
    for _, part in table[table["tested"]].groupby(list(family)):
        table.loc[part.index, "p_holm"] = stats.holm(part["p"].to_numpy())
    return table


def composition_scores(sequences: Iterable[str], items: Iterable[tuple[str, str]]) -> pd.Series:
    """The composition rule, a reference for the sequence log-likelihood: the log-likelihood of a sequence
    under independent residues with the frequencies of all public sequences. For the two variants of a pair
    (same new residue) it only asks which original residue is rarer."""
    counts: dict[str, int] = {}
    for seq in sequences:
        for residue in seq:
            counts[residue] = counts.get(residue, 0) + 1
    total = sum(counts.values())
    log_freq = {residue: math.log(n / total) for residue, n in counts.items()}
    return pd.Series({item_id: sum(log_freq[r] for r in seq) for item_id, seq in items}, dtype=float)


def sequence_awareness(table: pd.DataFrame, scores: pd.Series, label: Mapping[str, Any]) -> dict[str, Any]:
    """Wild type against its own shuffle, per test domain, scored like a pair (wild type higher = 1). The
    read-out is called sequence-aware when the interval of this share lies above 0.5 (corrected units)."""
    values, missing = pair_scores_and_missing(table, scores, "id_wt", "id_shuf")
    row = dict(label)
    row.update(
        **stats.summary_row(values, table["unit_corrected"].to_numpy(), seed=0),
        n_missing=int(missing.sum()),
        median_wt=float(np.nanmedian(table["id_wt"].map(scores).to_numpy(dtype=float))),
        median_shuf=float(np.nanmedian(table["id_shuf"].map(scores).to_numpy(dtype=float))),
    )
    row["n_domains"] = row.pop("n_pairs")
    row["sequence_aware"] = bool(row["ci_low"] > 0.5)
    return row


def low_mass_row(frame: pd.DataFrame, ids: Iterable[str], label: Mapping[str, Any]) -> dict[str, Any]:
    """How many of the given items had Yes and No together below the registered mass."""
    part = frame[frame["item_id"].isin(set(ids))]
    n_low = int(part["low_joint_mass"].astype(bool).sum())
    row = dict(label)
    row.update(
        n_items=len(part),
        n_low_mass=n_low,
        share_low_mass=n_low / len(part) if len(part) else math.nan,
        joint_mass_median=float(part["joint_mass"].median()) if len(part) else math.nan,
        flagged=bool(len(part) and n_low / len(part) > LOW_MASS_WARNING),
    )
    return row


def _unit_strata(per: pd.DataFrame, unit_idx: np.ndarray, stratum: Mapping[str, str]) -> np.ndarray:
    """The stratum of each unit: the provenance of its domains (joined when a unit mixes provenances)."""
    labels = per.index.map(lambda d: stratum[d]).to_numpy()
    out = np.empty(unit_idx.max() + 1, dtype=object)
    for u in range(len(out)):
        out[u] = "|".join(sorted(set(labels[unit_idx == u])))
    return out


def stratified_labels(
    rng: np.random.Generator, found: np.ndarray, unit_idx: np.ndarray, unit_stratum: np.ndarray, n: int
) -> np.ndarray:
    """exposure.permuted_labels inside each stratum: flags move only between units of the same stratum and
    the same number of domains, so every relabelling keeps how many domains of each stratum are found."""
    out = np.empty((n, len(found)))
    for value in sorted(set(unit_stratum)):
        units = np.flatnonzero(unit_stratum == value)
        domains = np.flatnonzero(np.isin(unit_idx, units))
        _, local = np.unique(unit_idx[domains], return_inverse=True)
        out[:, domains] = exposure.permuted_labels(rng, np.asarray(found, float)[domains], local, n)
    return out


def stratified_difference(
    scores,
    domain,
    unit,
    found,
    stratum: Mapping[str, str],
    *,
    test: bool = True,
    n_boot: int = exposure.N_BOOT,
    n_perm: int = exposure.N_PERM,
    seed: int = exposure.SEED,
    min_units: int = exposure.MIN_UNITS,
) -> dict[str, Any]:
    """Found minus not found (unit-weighted, as in measurement C) with its unit-bootstrap interval, and a
    two-sided p from permutations inside provenance strata (stratified_labels). Fewer than min_units units in
    either group: the means only."""
    out = exposure.group_difference(
        scores, domain, unit, found, n_boot=n_boot, n_perm=0, seed=seed, min_units=min_units, test=False
    )
    out.update(p=math.nan, n_perm=0)
    if not (test and out["enough"]):
        return out
    per, unit_idx, member = exposure._layout(scores, domain, unit, found)
    flag = per["found"].to_numpy(dtype=float)
    total, count = per["total"].to_numpy(dtype=float), per["n"].to_numpy(dtype=float)
    strata = _unit_strata(per, unit_idx, stratum)
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, n_perm, exposure._CHUNK):
        labels = stratified_labels(rng, flag, unit_idx, strata, min(exposure._CHUNK, n_perm - start))
        extreme += int(
            (np.abs(exposure._difference(labels, total, count, member)) >= abs(out["diff"]) - 1e-12).sum()
        )
    out.update(p=(1 + extreme) / (1 + n_perm), n_perm=n_perm)
    return out


def memory_gaps(table: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Per test domain, from M records: log-likelihood of the wild type minus its shuffle (both surface forms)
    and the continuation identity and common-prefix length of the wild type minus the shuffle's."""
    by_id = frame.set_index("item_id")
    out = table[["domain", "unit", "unit_corrected", "provenance"]].copy()
    for column in ("ll_contiguous", "ll_spaced", "identity", "lcp"):
        if column not in by_id:
            continue
        wt = table["id_wt"].map(by_id[column]).to_numpy(dtype=float)
        shuf = table["id_shuf"].map(by_id[column]).to_numpy(dtype=float)
        out[f"gap_{column}"] = wt - shuf
        out[f"wt_{column}"] = wt
    return out


def reading_exposure(
    row: Mapping[str, Any], control: Mapping[str, Any] | None = None, alpha: float = ALPHA
) -> str:
    """'shown' when the tested difference is positive with Holm p below alpha and, where a control is given
    (the burial rule, which has no training data), the control's stratified p is not below alpha."""
    shown = bool(pd.notna(row.get("p_holm")) and row["p_holm"] < alpha and row["diff"] > 0)
    if control is not None:
        shown = shown and bool(pd.notna(control.get("p")) and control["p"] >= alpha)
    return "shown" if shown else "not shown"


def parent_like(row: Mapping[str, Any]) -> bool:
    """retrieval.is_parent_like on a stored context row: identity >= 0.95 and coverage >= 0.90."""
    return (
        float(row["identity"]) >= retrieval.PARENT_MIN_IDENTITY
        and retrieval.row_coverage(row["row"]) >= retrieval.PARENT_MIN_COVERAGE
    )


def context_flags(contexts: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Per (item_id, cap): number of rag rows, whether one is parent-like, the profile rule's score."""
    rows = [
        {
            "item_id": c["item_id"],
            "cap": float(c["cap"]),
            "n_rows": len(c["rag"]),
            "parent_like": any(parent_like(r) for r in c["rag"]),
            "profile_loglik": math.nan if c.get("profile_loglik") is None else float(c["profile_loglik"]),
        }
        for c in contexts
    ]
    table = pd.DataFrame(rows)
    if table.duplicated(["item_id", "cap"]).any():
        raise ValueError("a (item_id, cap) appears twice in the contexts")
    return table


def both(pairs: pd.DataFrame, flag: pd.Series) -> np.ndarray:
    """Pairs in which both variants carry the flag."""
    return (
        pairs["id_tol"].map(flag).fillna(False).astype(bool)
        & pairs["id_brk"].map(flag).fillna(False).astype(bool)
    ).to_numpy()


def ladder_reading(differences: pd.DataFrame, model: str, alpha: float = ALPHA) -> pd.DataFrame:
    """The fixed reading of arm G for the tested model, on the corrected units.

    'relatives help': rag@0.50 or rag@0.90 minus none positive with Holm p < alpha, and the interval of the
    same rag minus distractor above 0. 'finding the parent helps': rag@1.00 minus none positive with Holm p <
    alpha, and the interval of rag@1.00 minus rag@0.90 above 0 on the pairs with a parent-like row. 'being told
    what changed helps': wildtype minus none positive with Holm p < alpha."""
    mine = differences[(differences["model"] == model) & (differences["units"] == "corrected")]
    if mine["comparison"].duplicated().any():
        raise ValueError("a comparison appears twice for one model and unit definition")
    t = mine[mine["tested"]].set_index("comparison")
    d = mine[~mine["tested"]].set_index("comparison")

    def significant(name: str) -> bool:
        return bool(name in t.index and t.loc[name, "p_holm"] < alpha and t.loc[name, "diff"] > 0)

    def above(name: str) -> bool:
        return bool(name in d.index and d.loc[name, "ci_low"] > 0)

    relatives = [
        c for c in ("0.50", "0.90") if significant(f"rag@{c} - none") and above(f"rag@{c} - distractor@{c}")
    ]
    rows = [
        {"statement": "relatives help", "shown": bool(relatives), "caps": ",".join(relatives)},
        {
            "statement": "finding the parent helps",
            "shown": significant("rag@1.00 - none") and above("rag@1.00 - rag@0.90 (parent-like rows)"),
            "caps": "",
        },
        {"statement": "being told what changed helps", "shown": significant("wildtype - none"), "caps": ""},
    ]
    return pd.DataFrame(rows)
