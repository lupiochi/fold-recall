"""Analysis of arm W (the wild type and the substitution are given), as fixed in PROTOCOL.md.

Usage: analyze_wildtype_arm.py <responses_W.jsonl> <items_folder> <baselines_folder> <armL_pair_scores.csv>
                               <out_prefix> [--strata strata_provenance.csv] [--burial b2_pairs.csv]

Per model, on the 200 test pairs: pair accuracy with unit bootstrap, and arm W minus arm L (paired, sign-flip,
Holm over models). A missing answer scores 0.5 and is counted. Writes <prefix>_accuracy.csv, _differences.csv, ...
"""

from __future__ import annotations

import argparse
import os
import pathlib

import numpy as np
import pandas as pd

from foldrecall import analysis, provenance, stats, wildtype

REFERENCE_ARM = "arm_L_same_model"
RULES = ("esm2_llr_wt", "kd_delta", "blosum62")  # columns of baselines.csv; all three see the wild type
BURIAL = "burial_rule"
PROVENANCE = ("natural", "natural_construct", "design_pdb", "design")
UNITS = ("corrected", "registered")  # the first one decides


def unit_columns(pairs: pd.DataFrame) -> dict[str, np.ndarray]:
    return {"corrected": pairs["unit_corrected"].to_numpy(), "registered": pairs["unit"].to_numpy()}


def count_row(model: str, records: pd.DataFrame, variants: set[str]) -> dict:
    """What came back for one model: every way an answer can be missing is its own column."""
    return {
        "model": model,
        "records": len(records),
        "absent": len(variants - set(records["item_id"])),
        "errored": int((records["result_type"] != "succeeded").sum()),
        "refused": int(records["refused"].sum()),
        "truncated": int(records["truncated"].sum()),
        "answered": int(records["answered"].sum()),
        "usable_p_fold": int(records["p_ok"].sum()),
        "clean_format": int(records["ok"].sum()),
        "output_tokens_median": float(records["output_tokens"].median()) if len(records) else float("nan"),
        "cost_usd": float(pd.to_numeric(records["cost_usd"]).sum()),
    }


def analyse(
    resp: pd.DataFrame,
    pairs: pd.DataFrame,
    arm_l: pd.DataFrame,
    base: pd.DataFrame,
    burial: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Accuracy, differences, counts and pair scores. `pairs` carries unit (registered), unit_corrected,
    stratum and provenance; `arm_l` is indexed by pair_id with one score_<model> column per model; `base` is
    indexed by item_id; `burial` is the burial rule's pair score indexed by pair_id."""
    ids = pairs["pair_id"]
    units = unit_columns(pairs)
    variants = set(pairs["id_tol"]) | set(pairs["id_brk"])
    references = {rule: analysis.score_pairs(pairs, base[rule]) for rule in RULES}
    if burial is not None:
        references[BURIAL] = burial.loc[ids].to_numpy(dtype=float)
    pair_scores = pairs.copy()
    for name, scores in references.items():
        pair_scores[f"score_{name}"] = scores
    acc, diff, counts = [], [], []
    for model in sorted(resp["model"].unique()):
        records = resp[resp["model"] == model]
        if records["item_id"].duplicated().any():
            raise ValueError(f"{model}: an item has more than one answer in this replicate")
        counts.append(count_row(model, records, variants))
        p_fold = records.set_index("item_id")["p_fold"]
        scores = analysis.score_pairs(pairs, p_fold)
        low = arm_l.loc[ids, f"score_{model}"].to_numpy(dtype=float)
        pair_scores[f"score_W_{model}"] = scores
        pair_scores[f"score_L_{model}"] = low
        for unit_name, unit in units.items():
            frame = pairs.assign(unit=unit)
            strata = PROVENANCE if unit_name == "corrected" else ("natural", "designed")
            column = "provenance" if unit_name == "corrected" else "stratum"
            subsets = [("all", np.ones(len(pairs), bool))]
            subsets += [(name, (pairs[column] == name).to_numpy()) for name in strata]
            for label, mask in subsets:
                if not mask.any():
                    continue
                sub = frame[mask].reset_index(drop=True)
                row = analysis.accuracy_row(sub, scores[mask])
                if label != "all":  # by provenance or stratum: shown, not tested
                    row["p_vs_chance"], row["p_method"] = float("nan"), ""
                row.update(
                    {
                        "model": model,
                        "units": unit_name,
                        "subset": label,
                        "n_missing": analysis.n_missing(sub, p_fold),
                    }
                )
                acc.append(row)
            for name, ref in ((REFERENCE_ARM, low), *references.items()):
                d = stats.paired_difference(scores, ref, unit, ids_a=ids, ids_b=ids)
                tested = name == REFERENCE_ARM
                diff.append(
                    {
                        "model": model,
                        "units": unit_name,
                        "reference": name,
                        "tested": tested,
                        "acc_W": d.mean_a,
                        "acc_reference": d.mean_b,
                        "diff": d.diff,
                        "ci_low": d.ci_low,
                        "ci_high": d.ci_high,
                        "p": d.p if tested else float("nan"),
                        "p_method": d.p_method if tested else "",
                        "n_pairs": d.n_pairs,
                        "n_units": d.n_units,
                        "units_W_higher": int((d.unit_deltas > 0).sum()),
                        "units_W_lower": int((d.unit_deltas < 0).sum()),
                    }
                )
    acc_df, diff_df = pd.DataFrame(acc), pd.DataFrame(diff)
    if len(diff_df):
        diff_df["p_holm"] = float("nan")
        for unit_name in UNITS:  # one family per unit definition: the models
            family = (diff_df["units"] == unit_name) & diff_df["tested"]
            diff_df.loc[family, "p_holm"] = stats.holm(diff_df.loc[family, "p"].to_numpy())
    return acc_df, diff_df, pd.DataFrame(counts), pair_scores


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("responses", help="responses.jsonl collected by run_wildtype_arm.py")
    ap.add_argument("items", help="items folder under $FOLDRECALL_RUNS")
    ap.add_argument("baselines", help="baselines folder under $FOLDRECALL_RUNS")
    ap.add_argument("arm_l", help="armL_low_pair_scores.csv")
    ap.add_argument("out_prefix")
    ap.add_argument(
        "--strata", default="", help="strata_provenance.csv: units and provenance must agree with it"
    )
    ap.add_argument(
        "--burial", default="", help="b2_pairs.csv: adds the burial rule as a descriptive reference"
    )
    ap.add_argument("--replicate", type=int, default=1)
    args = ap.parse_args(argv)
    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    data = pathlib.Path(os.environ["FOLDRECALL_DATA"])
    pd.set_option("display.width", 250)

    items = pd.read_csv(runs / args.items / "items_private.csv")
    pub = pd.read_csv(runs / args.items / "items_public.csv")
    base = pd.read_csv(runs / args.baselines / "baselines.csv").set_index("item_id")
    pairs = analysis.pair_table(items[items["split"] == "test"]).reset_index(drop=True)
    clusters = pd.read_csv(data / "Single_DMS_list.csv", usecols=["name", "WT_cluster"], dtype=str)
    clusters = clusters.set_index("name")["WT_cluster"]
    domains = sorted(pairs["domain"].unique())
    corrected = provenance.merged_units(domains, [clusters[d] for d in domains])
    pairs["unit_corrected"] = pairs["domain"].map(corrected)
    pairs["provenance"] = pairs["domain"].map(provenance.provenance)
    if args.strata:
        table = pd.read_csv(args.strata).set_index("domain")
        assert (pairs["unit_corrected"] == pairs["domain"].map(table["unit_corrected"])).all(), "units differ"
        assert (pairs["provenance"] == pairs["domain"].map(table["provenance"])).all(), "provenance differs"
        print(f"corrected units and provenance agree with {args.strata}")
    print(
        f"pairs: {len(pairs)} in {pairs['unit_corrected'].nunique()} corrected units "
        f"({pairs['unit'].nunique()} registered); by provenance: {pairs['provenance'].value_counts().to_dict()}"
    )

    resp = wildtype.load_responses(args.responses, dict(zip(pub["item_id"], pub["length"], strict=True)))
    resp = resp[resp["replicate"] == args.replicate].reset_index(drop=True)
    stray = set(resp["item_id"]) - set(pairs["id_tol"]) - set(pairs["id_brk"])
    if stray or resp.empty:
        raise SystemExit(
            f"replicate {args.replicate}: {len(resp)} records, {len(stray)} of items that are not "
            f"variants of the test split"
        )
    arm_l = pd.read_csv(args.arm_l).set_index("pair_id")
    burial = pd.read_csv(args.burial).set_index("pair_id")[f"score_{BURIAL}"] if args.burial else None
    acc, diff, counts, pair_scores = analyse(resp, pairs, arm_l, base, burial)

    print("\nWHAT CAME BACK (400 variants per model)")
    print(counts.round(3).to_string(index=False))
    cols = [
        "model",
        "units",
        "subset",
        "n_pairs",
        "n_units",
        "mean",
        "ci_low",
        "ci_high",
        "unit_q1",
        "unit_median",
        "unit_q3",
        "ties",
        "n_missing",
        "p_vs_chance",
    ]
    print("\nPAIR ACCURACY, arm W (chance 0.5; rows other than 'all' are descriptive)")
    print(acc[cols].round(3).to_string(index=False))
    tested = diff[diff["tested"]]
    print(
        "\nREGISTERED: arm W minus arm L of the same model, same pairs (corrected units decide; Holm over models)"
    )
    print(tested.drop(columns=["tested"]).round(4).to_string(index=False))
    print(
        "\nDESCRIPTIVE, NO TEST: arm W minus the rules that also see the wild type"
        + (" and minus the burial rule" if burial is not None else "")
    )
    print(
        diff[~diff["tested"]]
        .drop(columns=["tested", "p", "p_method", "p_holm"])
        .round(4)
        .to_string(index=False)
    )

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    acc.to_csv(f"{out}_accuracy.csv", index=False)
    diff.to_csv(f"{out}_differences.csv", index=False)
    counts.to_csv(f"{out}_counts.csv", index=False)
    pair_scores.to_csv(f"{out}_pair_scores.csv", index=False)
    print("\nwrote", f"{out}_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
