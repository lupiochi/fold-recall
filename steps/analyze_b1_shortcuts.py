"""B1 (exploratory): do position and hydrophobicity rules (no biology) separate broken from tolerated?

Usage: analyze_b1_shortcuts.py <items_folder> <a1_pair_scores.csv> <baselines_folder> <out_prefix>
                               [--check-provenance strata_provenance.csv]
Writes <prefix>_pairs.csv, _accuracy.csv, _differences.csv, _overlap.csv, _by_provenance.csv. Rules (i)-(vi)
(the RULES table) are oriented so that higher = predicted tolerated. Statistics: corrected units
(provenance.merged_units), pair score 1 / 0.5 / 0 with ties 0.5, unit bootstrap (10,000, seed 0), sign-flip
test per rule (Holm over six), rule-minus-model paired intervals without p-values.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib

import numpy as np
import pandas as pd

WINDOW_HALF = 3  # positions pos-3..pos+3
LLM_SETS = ("fable_M", "opus_M", "sonnet_M", "fable_L", "opus_L", "sonnet_L")
# name -> (feature column, sign so that higher = predicted tolerated, needs the wild type, label)
RULES = {
    "end_distance": ("end_distance", -1.0, False, "(i) distance from the nearer chain end; farther = broken"),
    "relative_position": ("relative_position", -1.0, False, "(ii) relative position; later = broken"),
    "middle_distance": ("middle_distance", 1.0, False, "(iii) distance from the middle; nearer = broken"),
    "kd_window_variant": (
        "kd_window_variant",
        -1.0,
        False,
        "(iv) hydropathy of the variant window i-3..i+3; higher = broken",
    ),
    "kd_window_wt": (
        "kd_window_wt",
        -1.0,
        True,
        "(v) hydropathy of the wild-type window i-3..i+3; higher = broken (needs wild type)",
    ),
}
LR_NAME = "logistic_louo"
LR_LABEL = "(vi) leave-one-unit-out logistic regression on (i)-(iv)"
LR_FEATURES = ("end_distance", "relative_position", "middle_distance", "kd_window_variant")
PROV_GROUPS = {
    "natural": ("natural",),
    "design": ("design",),
    "construct_or_design_pdb": ("natural_construct", "design_pdb"),
}


def load_script(name: str):
    """Import a sibling script as a module (scripts are not a package; every script guards its main)."""
    path = pathlib.Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def position_features(mutation: str, length: int) -> dict:
    """Position of a substitution and the three position rules' raw quantities (see the docstring)."""
    from foldrecall import baselines

    pos = baselines.parse_mutation(mutation).pos
    if length < 2 or not 1 <= pos <= length:
        raise ValueError(f"{mutation} outside a chain of {length}")
    return {
        "pos": pos,
        "end_distance": min(pos - 1, length - pos),
        "relative_position": (pos - 1) / (length - 1),
        "middle_distance": abs(pos - (length + 1) / 2.0),
    }


def kd_window(seq: str, pos: int, half: int = WINDOW_HALF) -> float:
    """Mean Kyte-Doolittle hydropathy over 1-based positions pos-half..pos+half of seq, cut at the chain ends."""
    from foldrecall import baselines

    if not 1 <= pos <= len(seq):
        raise ValueError(f"position {pos} outside a chain of {len(seq)}")
    window = seq[max(0, pos - 1 - half) : pos + half]
    return float(np.mean([baselines.KYTE_DOOLITTLE[a] for a in window]))


def item_features(items: pd.DataFrame) -> pd.DataFrame:
    """One row per broken or tolerated item: position features and the two hydropathy windows. The variant sequence
    must be the wild type with exactly the registered substitution."""
    from foldrecall import baselines

    wt = baselines.wild_types(items)
    var = items[items["kind"].isin(["broken", "tolerated"])]
    rows = []
    for r in var.itertuples(index=False):
        mut = baselines.parse_mutation(r.mutation)
        wt_seq = wt[r.domain]
        if baselines.apply_mutation(wt_seq, mut) != r.seq or len(r.seq) != int(r.length):
            raise ValueError(f"item {r.item_id}: sequence is not the wild type with {r.mutation}")
        row = {"item_id": r.item_id, **position_features(r.mutation, len(r.seq))}
        row["kd_window_variant"] = kd_window(r.seq, mut.pos)
        row["kd_window_wt"] = kd_window(wt_seq, mut.pos)
        rows.append(row)
    return pd.DataFrame(rows).set_index("item_id")


def rule_item_scores(feats: pd.DataFrame) -> dict[str, pd.Series]:
    """Rule name -> item score (higher = predicted tolerated)."""
    return {name: sign * feats[col] for name, (col, sign, _, _) in RULES.items()}


def pair_differences(pairs: pd.DataFrame, feats: pd.DataFrame, cols) -> np.ndarray:
    """Tolerated minus broken, one row per pair, for the given feature columns."""
    t = feats.loc[pairs["id_tol"], list(cols)].to_numpy(float)
    b = feats.loc[pairs["id_brk"], list(cols)].to_numpy(float)
    return t - b


def corrected_units(wt: pd.DataFrame, clusters: pd.Series) -> pd.Series:
    """domain -> corrected unit (provenance.merged_units over the wild-type rows given, as analyze_strata.py does);
    `clusters` maps domain -> source-table WT_cluster read as text."""
    from foldrecall import provenance

    cl = wt["domain"].map(clusters)
    if cl.isna().any():
        raise ValueError(f"domains without a source-table cluster: {list(wt.loc[cl.isna(), 'domain'])[:5]}")
    return pd.Series(provenance.merged_units(wt["domain"], cl.astype(str)))


def read_clusters(data_dir: pathlib.Path) -> pd.Series:
    """domain -> WT_cluster (text) from the source table Single_DMS_list.csv."""
    src = pd.read_csv(data_dir / "Single_DMS_list.csv", usecols=["name", "WT_cluster"], dtype=str)
    return src.drop_duplicates("name").set_index("name")["WT_cluster"]


def labelled_pairs(items: pd.DataFrame, clusters: pd.Series) -> pd.DataFrame:
    """Test pairs (analysis.pair_table) with the corrected unit and the provenance class of their domain."""
    from foldrecall import analysis, provenance

    unit_cor = corrected_units(items[items["kind"] == "wt"], clusters)
    pairs = analysis.pair_table(items[items["split"] == "test"]).reset_index(drop=True)
    pairs["unit_registered"] = pairs["unit"]
    pairs["unit_corrected"] = pairs["domain"].map(unit_cor)
    pairs["provenance"] = pairs["domain"].map(provenance.provenance)
    assert pairs[["unit_corrected", "provenance"]].notna().all().all()
    return pairs


def overlap_counts(rule: np.ndarray, model: np.ndarray) -> dict:
    """2x2 of 'right' (score 1) versus 'not right' (wrong or tied) for a rule and a model on the same pairs."""
    r, m = np.asarray(rule) == 1.0, np.asarray(model) == 1.0
    out = {
        "both_right": int((r & m).sum()),
        "rule_only_right": int((r & ~m).sum()),
        "model_only_right": int((~r & m).sum()),
        "neither_right": int((~r & ~m).sum()),
        "rule_ties": int((np.asarray(rule) == 0.5).sum()),
        "model_ties": int((np.asarray(model) == 0.5).sum()),
    }
    out["p_model_right_given_rule_right"] = float(m[r].mean()) if r.any() else float("nan")
    out["p_model_right_given_rule_not_right"] = float(m[~r].mean()) if (~r).any() else float("nan")
    return out


def main() -> None:
    from foldrecall import analysis, stats

    ap = argparse.ArgumentParser()
    ap.add_argument("items")
    ap.add_argument("pair_scores")
    ap.add_argument("baselines")
    ap.add_argument("out_prefix")
    ap.add_argument("--check-provenance", default="")
    args = ap.parse_args()
    a3 = load_script("analyze_a3_added_value")

    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    data = pathlib.Path(os.environ["FOLDRECALL_DATA"])
    items = pd.read_csv(runs / args.items / "items_private.csv")
    pairs = labelled_pairs(items, read_clusters(data))
    if args.check_provenance:
        ref = pd.read_csv(args.check_provenance).set_index("domain")
        got = pairs.drop_duplicates("domain").set_index("domain")
        assert (got["unit_corrected"] == ref.loc[got.index, "unit_corrected"]).all(), "corrected units differ"
        assert (got["provenance"] == ref.loc[got.index, "provenance"]).all(), "provenance differs"
        print(f"corrected units and provenance reproduce {args.check_provenance}")
    ids = pairs["pair_id"].to_numpy()
    units = pairs["unit_corrected"].to_numpy()
    feats = item_features(items[items["split"] == "test"])
    pos_t = feats.loc[pairs["id_tol"], "pos"].to_numpy()
    pos_b = feats.loc[pairs["id_brk"], "pos"].to_numpy()
    assert not np.any(pos_t == pos_b), "a pair shares a position"
    print(
        f"B1 (EXPLORATORY): {len(pairs)} test pairs, {pairs['domain'].nunique()} domains, "
        f"{len(np.unique(units))} corrected units ({pairs['unit_registered'].nunique()} registered)"
    )

    # pair scores: rules, held-out logistic rule, Claude answer sets, ESM-2
    scores: dict[str, np.ndarray] = {}
    for name, s in rule_item_scores(feats).items():
        scores[name] = analysis.score_pairs(pairs, s)
    assert np.array_equal(scores["end_distance"], scores["middle_distance"]), "(i) and (iii) should coincide"
    x = pair_differences(pairs, feats, LR_FEATURES)
    margins, fold_w = a3.louo_logistic(x, units)
    scores[LR_NAME] = a3.pair_score_from_margin(margins)
    rule_names = list(RULES) + [LR_NAME]

    ps = pd.read_csv(args.pair_scores).set_index("pair_id")
    assert set(ps.index) == set(ids), "a1_pair_scores.csv is on different pairs"
    for s in LLM_SETS:
        scores[s] = ps.loc[ids, f"score_{s}"].to_numpy(float)
    base = pd.read_csv(runs / args.baselines / "baselines.csv").set_index("item_id")
    scores["esm2_pll"] = analysis.score_pairs(pairs, base["esm2_pll"])
    n_missing_esm = analysis.n_missing(pairs, base["esm2_pll"])

    # accuracy per method, corrected units
    pc = pairs.assign(unit=units)
    rows = []
    for name, sc in scores.items():
        row = analysis.accuracy_row(pc, sc)
        is_rule = name in rule_names
        if name in RULES:
            label, needs_wt = RULES[name][3], RULES[name][2]
        elif name == LR_NAME:
            label, needs_wt = LR_LABEL, False
        elif name in LLM_SETS:
            label, needs_wt = f"Claude answer set {name}", False
        else:
            label, needs_wt = "ESM-2 650M pseudo-likelihood (variant only)", False
        row = {
            "method": name,
            "kind": "rule" if is_rule else "reference",
            "label": label,
            "needs_wild_type": needs_wt,
            **row,
        }
        if not is_rule:
            row["p_vs_chance"], row["p_method"] = float("nan"), ""
        rows.append(row)
    acc = pd.DataFrame(rows)
    fam = acc["kind"] == "rule"
    acc.loc[fam, "p_holm"] = stats.holm(acc.loc[fam, "p_vs_chance"].to_numpy())
    acc["p_holm_text"] = [
        analysis.p_text(p, m) if k == "rule" else "not tested here (reference)"
        for p, m, k in zip(acc["p_holm"], acc["p_method"], acc["kind"], strict=True)
    ]
    acc["family"] = np.where(fam, "B1 (Holm over 6 rules), vs chance", "reference, no test")
    for j, c in enumerate(LR_FEATURES):
        acc.loc[acc["method"] == LR_NAME, f"w_{c}_mean"] = fold_w[:, j].mean()
        acc.loc[acc["method"] == LR_NAME, f"w_{c}_min"] = fold_w[:, j].min()
        acc.loc[acc["method"] == LR_NAME, f"w_{c}_max"] = fold_w[:, j].max()
    acc["units"] = "corrected"
    acc["note"] = "EXPLORATORY (B1); unit = corrected homology unit"
    no_tie = acc["method"].isin(list(RULES)) & (acc["ties"] == 0)
    acc.loc[no_tie, "note"] += (
        "; no ties, so the opposite direction scores exactly 1 minus this (a distance from "
        "0.5 either way is a shortcut; the opposite direction is post hoc)"
    )
    pd.set_option("display.width", 250)
    show = [
        "method",
        "needs_wild_type",
        "n_pairs",
        "n_units",
        "mean",
        "ci_low",
        "ci_high",
        "unit_q1",
        "unit_median",
        "unit_q3",
        "ties",
        "p_holm_text",
    ]
    print("\nB1: pair accuracy, all test pairs, corrected units")
    print(acc[show].round(3).to_string(index=False))
    print(f"ESM-2 pairs with a missing score: {n_missing_esm}")
    print(
        "logistic rule, standardised fold weights (mean [min, max]): "
        + "; ".join(
            f"{c} {fold_w[:, j].mean():.3f} [{fold_w[:, j].min():.3f}, {fold_w[:, j].max():.3f}]"
            for j, c in enumerate(LR_FEATURES)
        )
    )

    # rule minus model, paired, intervals only
    diff_rows, ov_rows = [], []
    for r in rule_names:
        for m in LLM_SETS:
            d = stats.paired_difference(scores[r], scores[m], units, ids_a=ids, ids_b=ids)
            diff_rows.append(
                {
                    "rule": r,
                    "needs_wild_type": RULES.get(r, (0, 0, False))[2],
                    "model": m,
                    "n_pairs": d.n_pairs,
                    "n_units": d.n_units,
                    "acc_rule": d.mean_a,
                    "acc_model": d.mean_b,
                    "diff_rule_minus_model": d.diff,
                    "ci_low": d.ci_low,
                    "ci_high": d.ci_high,
                    "note": "EXPLORATORY; interval only, no test",
                }
            )
            ov_rows.append(
                {"rule": r, "model": m, "n_pairs": len(ids), **overlap_counts(scores[r], scores[m])}
            )
    diff = pd.DataFrame(diff_rows)
    ov = pd.DataFrame(ov_rows)
    print("\nrule minus model (paired, corrected units; interval only)")
    print(diff.pivot(index="rule", columns="model", values="diff_rule_minus_model").round(3).to_string())
    print(
        diff.pivot(index="rule", columns="model", values="ci_high")
        .round(3)
        .rename(columns=lambda c: c + "_hi")
        .to_string()
    )
    print("\noverlap (score 1 = right; ties and wrong = not right)")
    print(ov[ov["model"].str.endswith("_M")].round(3).to_string(index=False))

    # by corrected provenance, descriptive
    prov_rows = []
    for group, classes in PROV_GROUPS.items():
        mask = pairs["provenance"].isin(classes).to_numpy()
        for name, sc in scores.items():
            row = stats.summary_row(sc[mask], units[mask])
            prov_rows.append(
                {
                    "provenance_group": group,
                    "method": name,
                    "n_domains": int(pairs.loc[mask, "domain"].nunique()),
                    **row,
                    "note": "EXPLORATORY; side by side, not tested"
                    + ("; small group" if row["n_units"] < 20 else ""),
                }
            )
    prov = pd.DataFrame(prov_rows)
    print("\nby corrected provenance (descriptive; mean [interval])")
    prov["txt"] = [
        f"{a:.3f} [{lo:.3f}, {hi:.3f}]"
        for a, lo, hi in zip(prov["mean"], prov["ci_low"], prov["ci_high"], strict=True)
    ]
    print(prov.pivot(index="method", columns="provenance_group", values="txt").to_string())
    print(
        prov.drop_duplicates("provenance_group")[
            ["provenance_group", "n_domains", "n_pairs", "n_units"]
        ].to_string(index=False)
    )
    prov = prov.drop(columns="txt")

    # per-pair table
    per = pairs[
        ["pair_id", "domain", "unit_registered", "unit_corrected", "provenance", "id_tol", "id_brk"]
    ].copy()
    per["length"] = pairs["id_tol"].map(items.set_index("item_id")["length"]).to_numpy()
    for side, col in (("tol", "id_tol"), ("brk", "id_brk")):
        for f in (
            "pos",
            "end_distance",
            "relative_position",
            "middle_distance",
            "kd_window_variant",
            "kd_window_wt",
        ):
            per[f"{f}_{side}"] = feats.loc[pairs[col], f].to_numpy()
    per["logistic_margin"] = margins
    for name, sc in scores.items():
        per[f"score_{name}"] = sc

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    per.to_csv(f"{out}_pairs.csv", index=False)
    acc.to_csv(f"{out}_accuracy.csv", index=False)
    diff.to_csv(f"{out}_differences.csv", index=False)
    ov.to_csv(f"{out}_overlap.csv", index=False)
    prov.to_csv(f"{out}_by_provenance.csv", index=False)
    print("\nwrote", f"{out}_*.csv (EXPLORATORY)")


if __name__ == "__main__":
    main()
