"""Part 2 (arm F): the registered tests of PROTOCOL.md, computed from the score files.

    python scripts/analyze_part2.py <p2_dir> <items_dir> <out_prefix> --open-dir <arm O output dir> \\
        --pool p2_pool_domains.csv --related-pairs p2_pool_related_pairs.csv --mask-private items_mask_private.csv \\
        --pairs b2_pairs.csv [--strata strata_provenance.csv] [--shuf-private items_shuf_private.csv \\
        --shuf-public items_shuf_public.csv]

Needs FOLDRECALL_RUNS (holding <items_dir>/items_private.csv) and FOLDRECALL_DATA; <p2_dir> holds F1/, F0/,
F3/ and base/ score files. Corrected units decide; Holm over T1-T3. Writes <out_prefix>_*.csv and
_reading.json. """

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from foldrecall import finetune as ft
from foldrecall import openarm, part2, stats
from foldrecall import openmodels as om

ARMS = ("F1", "F0", "F3")
REFERENCES = {
    "burial_rule": "score_burial_rule",
    "esm2_pll": "score_esm2_pll",
    "esmfold_plddt": "score_esmfold_plddt",
    "claude_fable_L": "score_fable_L",
    "claude_opus_L": "score_opus_L",
    "claude_sonnet_L": "score_sonnet_L",
}


def find_record_file(folder: pathlib.Path, tag: str, readout: str) -> pathlib.Path | None:
    """The output file of one model tag and read-out in a folder (judged by its first record), or None."""
    for path in sorted(folder.glob("*.jsonl")):
        records = om.read_records(path)
        if records and records[0]["tag"] == tag and records[0]["readout"] == readout:
            return path
    return None


def load_scores(path: pathlib.Path | None, expected_tag: str) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    frame = openarm.load_records(str(path), "Y")
    if set(frame["tag"]) != {expected_tag} or set(frame["form"]) != {"plain"}:
        raise SystemExit(
            f"{path}: tags {sorted(set(frame['tag']))}, forms {sorted(set(frame['form']))}; "
            f"expected {expected_tag!r} and 'plain'"
        )
    return frame


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("p2_dir")
    ap.add_argument("items")
    ap.add_argument("out_prefix")
    ap.add_argument("--open-dir", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--related-pairs", required=True)
    ap.add_argument("--mask-private", required=True)
    ap.add_argument("--pairs", required=True, help="b2_pairs.csv (reference pair scores)")
    ap.add_argument("--strata", default="")
    ap.add_argument("--shuf-private", default="", help="items_shuf_private.csv (the composition control)")
    ap.add_argument(
        "--shuf-public", default="", help="items_shuf_public.csv, to check that the shuffles keep the rule"
    )
    args = ap.parse_args(argv)
    runs, data = pathlib.Path(os.environ["FOLDRECALL_RUNS"]), pathlib.Path(os.environ["FOLDRECALL_DATA"])
    p2 = pathlib.Path(args.p2_dir)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    part2.check_registered(args.pool, "p2_pool_domains.csv")
    part2.check_registered(args.related_pairs, "p2_pool_related_pairs.csv")
    pool, related_pairs = pd.read_csv(args.pool), pd.read_csv(args.related_pairs)
    items = pd.read_csv(runs / args.items / "items_private.csv")
    clusters = pd.read_csv(data / "Single_DMS_list.csv", usecols=["name", "WT_cluster"], dtype=str)
    pairs = openarm.test_pairs(items, clusters.set_index("name")["WT_cluster"])
    table = openarm.wt_shuffle_table(items, pairs)
    if args.strata:
        strata = pd.read_csv(args.strata).set_index("domain")
        assert (pairs["unit_corrected"] == pairs["domain"].map(strata["unit_corrected"])).all(), (
            "units differ"
        )
        assert (pairs["provenance"] == pairs["domain"].map(strata["provenance"])).all(), "provenance differs"
    reference = pd.read_csv(args.pairs).set_index("pair_id").loc[pairs["pair_id"]]
    variants = set(pairs["id_tol"]) | set(pairs["id_brk"])
    related = pairs["domain"].isin(part2.related_test_domains(pool, related_pairs)).to_numpy()
    print(
        f"pairs: {len(pairs)} in {pairs['unit_corrected'].nunique()} corrected units "
        f"({pairs['unit'].nunique()} registered); related pairs {int(related.sum())} in "
        f"{pairs.loc[related, 'domain'].nunique()} domains, other pairs {int((~related).sum())}"
    )

    # scores of every arm that has been run
    frames = {"ol7b": load_scores(find_record_file(pathlib.Path(args.open_dir), "ol7b", "Y"), "ol7b")}
    for arm in ARMS:
        frames[arm] = load_scores(p2 / arm / "scores" / f"Y_{arm.lower()}.jsonl", arm.lower())
    frames = {name: frame for name, frame in frames.items() if frame is not None}
    print("score files found:", sorted(frames))
    if "ol7b" not in frames:
        raise SystemExit("arm O's ol7b Y_plain file is needed (--open-dir)")

    accuracy, aware, low = [], [], []
    pair_values: dict[str, np.ndarray] = {}
    pair_table = pairs[["pair_id", "domain", "unit", "unit_corrected", "provenance"]].copy()
    for name, frame in frames.items():
        series = openarm.score_series(frame, "score")
        values, missing = openarm.pair_scores_and_missing(pairs, series)
        pair_values[name] = values
        pair_table[name] = values
        accuracy += openarm.accuracy_rows(pairs, values, missing, {"model": name, "readout": "Y_plain"})
        aware.append(openarm.sequence_awareness(table, series, {"model": name, "readout": "Y_plain"}))
        low.append(openarm.low_mass_row(frame, variants, {"model": name, "readout": "Y_plain"}))
    for name, column in REFERENCES.items():
        values = reference[column].to_numpy(dtype=float)
        pair_table[name] = values
        accuracy += openarm.accuracy_rows(
            pairs, values, np.zeros(len(pairs), bool), {"model": name, "readout": "reference"}
        )
    # Exploratory: the two variants of a pair carry the same new residue, so the one that lost the more
    # hydrophobic wild-type residue has the lower total hydropathy. This is the wild-type-informed "hydropathy
    # change" rule, computed here from the variant sequence alone.
    public = pd.read_csv(runs / args.items / "items_public.csv")
    hydropathy = pd.Series(
        {
            i: part2.hydropathy_sum(s)  # exact: same composition, same number
            for i, s in zip(public["item_id"], public["seq"], strict=True)
        },
        dtype=float,
    )
    rule_values, rule_missing = openarm.pair_scores_and_missing(pairs, hydropathy)
    pair_values["variant_hydropathy_sum"] = rule_values
    pair_table["variant_hydropathy_sum"] = rule_values
    accuracy += openarm.accuracy_rows(
        pairs,
        rule_values,
        rule_missing,
        {"model": "variant_hydropathy_sum", "readout": "exploratory reference"},
    )
    accuracy_df = pd.DataFrame(accuracy)
    cols = [
        "model",
        "readout",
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
    ]
    print("\n1. PAIR ACCURACY (chance 0.5; corrected units)")
    print(accuracy_df.loc[accuracy_df["units"] == "corrected", cols].round(3).to_string(index=False))

    # registered tests 1 to 3 (Holm) and the descriptive differences
    rows = []
    plan = [
        ("T1", "F1 - ol7b", "F1", "ol7b", True, None),
        ("T2", "F1 - F0", "F1", "F0", True, None),
        ("T3", "F3 - F1, related pairs", "F3", "F1", True, related),
        ("D1", "F3 - F1, other pairs", "F3", "F1", False, ~related),
        ("D2", "F3 - F1, all pairs", "F3", "F1", False, None),
        ("D3", "F0 - ol7b", "F0", "ol7b", False, None),
        ("X1", "F1 - variant hydropathy sum (exploratory)", "F1", "variant_hydropathy_sum", False, None),
        ("X2", "F3 - variant hydropathy sum (exploratory)", "F3", "variant_hydropathy_sum", False, None),
    ]
    for name, description, a, b, tested, mask in plan:
        if a in pair_values and b in pair_values:
            rows += openarm.paired_rows(
                pairs,
                pair_values[a],
                pair_values[b],
                {"comparison": name, "description": description},
                tested=tested,
                mask=mask,
            )
    tests = openarm.add_holm(pd.DataFrame(rows)) if rows else pd.DataFrame()
    if not tests.empty:
        print("\n2. REGISTERED T1-T3 (Holm over T1-T3 on each unit definition) and descriptive D1-D3")
        print(tests.round(4).to_string(index=False))

    contrast = {}
    if "F3" in pair_values and "F1" in pair_values:
        gain = pair_values["F3"] - pair_values["F1"]
        for unit_name, unit in openarm.unit_columns(pairs).items():
            contrast[unit_name] = part2.gain_contrast(gain, related, unit)
        print(
            "\n3. F3-minus-F1 gain on related pairs minus gain on the other pairs (unit bootstrap interval only)"
        )
        print(pd.DataFrame(contrast).T.round(4).to_string())

    # exploratory: how often each arm's pair outcome equals the variant-only hydropathy rule's
    agreement = []
    rule = pair_values["variant_hydropathy_sum"]
    for name in ("F1", "F0", "F3", "ol7b"):
        if name in pair_values:
            both = (pair_values[name] != 0.5) & (rule != 0.5)
            same = pair_values[name] == rule
            agreement.append(
                {
                    "model": name,
                    "pairs_decided_by_both": int(both.sum()),
                    "share_same_outcome": float(same[both].mean()),
                    "both_right": int((same & (rule == 1) & both).sum()),
                    "both_wrong": int((same & (rule == 0) & both).sum()),
                    "model_right_rule_wrong": int((both & (pair_values[name] == 1) & (rule == 0)).sum()),
                    "model_wrong_rule_right": int((both & (pair_values[name] == 0) & (rule == 1)).sum()),
                }
            )
    agreement_df = pd.DataFrame(agreement)
    print("\n3b. EXPLORATORY: agreement with the variant-only hydropathy-sum rule (pairs both decide)")
    print(agreement_df.round(3).to_string(index=False))

    # sequence awareness, low mass, by nearest training domain
    aware_df, low_df = pd.DataFrame(aware), pd.DataFrame(low)
    print("\n4. SEQUENCE AWARENESS (wild type above its own shuffle)")
    print(aware_df.round(3).to_string(index=False))
    print("\n   low Yes+No mass on the 400 variants")
    print(low_df.round(3).to_string(index=False))
    by_evalue = []
    test_domains = sorted(pairs["domain"].unique())
    train_domains = {
        "F1": pd.read_csv(p2 / "pairs_F1_train.csv")["domain"].unique(),
        "F0": pd.read_csv(p2 / "pairs_F1_train.csv")["domain"].unique(),
        "F3": pd.read_csv(p2 / "pairs_F3_train.csv")["domain"].unique(),
    }
    for arm in ARMS:
        if arm not in pair_values:
            continue
        nearest = part2.nearest_evalue(related_pairs, train_domains[arm], test_domains)
        bins = pairs["domain"].map(nearest).map(part2.evalue_bin)
        for bin_name in part2.EVALUE_BINS:
            mask = (bins == bin_name).to_numpy()
            if mask.any():
                by_evalue.append(
                    {
                        "model": arm,
                        "bin": bin_name,
                        **stats.summary_row(pair_values[arm][mask], pairs["unit_corrected"].to_numpy()[mask]),
                    }
                )
    by_evalue_df = pd.DataFrame(by_evalue)
    if not by_evalue_df.empty:
        print(
            "\n5. ACCURACY BY THE E-VALUE OF THE TEST DOMAIN TO ITS NEAREST TRAINING DOMAIN (corrected units)"
        )
        print(
            by_evalue_df[["model", "bin", "n_pairs", "n_units", "mean", "ci_low", "ci_high"]]
            .round(3)
            .to_string(index=False)
        )

    # masking test
    mask_private = pd.read_csv(args.mask_private)
    unit_of = pairs.drop_duplicates("domain").set_index("domain")["unit_corrected"]
    masking = []
    for arm, tag in (("F1", "f1"), ("F0", "f0"), ("F3", "f3"), ("base", "base")):
        path = p2 / arm / "scores" / f"Ymask_{tag}.jsonl"
        if not path.exists():
            continue
        frame = openarm.load_records(str(path), "Y")
        mtable = part2.masking_table(mask_private, openarm.score_series(frame, "score"))
        for unit_name, mapping in (("corrected", unit_of), ("registered", None)):
            masking.append(
                part2.masking_test(mtable, mapping, {"model": arm, "units": unit_name}, tested=arm == "F1")
            )
    masking_df = pd.DataFrame(masking)
    if not masking_df.empty:
        print(
            "\n6. MASKING (positive = masking the substituted residue raises harmful variants more than harmless "
            "ones; tested for F1 only)"
        )
        print(masking_df.round(4).to_string(index=False))

    # composition control (residue-shuffled variants)
    composition_acc, composition_delta, composition_single, composition_agree = [], [], [], []
    composition_reading = {}
    if args.shuf_private:
        shuf_private = pd.read_csv(args.shuf_private)
        if set(shuf_private["base_item_id"]) != variants:
            raise SystemExit("the shuffled items are not those of the 400 test variants of the pairs")
        if args.shuf_public:
            shuf_public = pd.read_csv(args.shuf_public)
            sums = pd.Series(
                {
                    i: part2.hydropathy_sum(s)
                    for i, s in zip(shuf_public["item_id"], shuf_public["seq"], strict=True)
                },
                dtype=float,
            )
            by_variant = shuf_private.assign(total=shuf_private["shuf_id"].map(sums)).groupby("base_item_id")[
                "total"
            ]
            if (
                not (by_variant.min() == by_variant.max()).all()
                or not (by_variant.min() == hydropathy.reindex(by_variant.min().index)).all()
            ):
                raise SystemExit(
                    "a shuffle changed the hydropathy sum of its variant: the shuffles are wrong"
                )
            print(
                "check: every shuffle has exactly its variant's hydropathy sum, so the hydropathy-sum rule "
                "scores the shuffled pairs as the real ones"
            )
        rule = pair_values["variant_hydropathy_sum"]
        for arm, tag, name in (
            ("F1", "f1", "F1"),
            ("F0", "f0", "F0"),
            ("F3", "f3", "F3"),
            ("base", "base", "ol7b"),
        ):
            path = p2 / arm / "scores" / f"Yshuf_{tag}.jsonl"
            if not path.exists() or name not in pair_values:
                continue
            frame = openarm.load_records(str(path), "Y")
            table_s = part2.shuffle_scores(shuf_private, openarm.score_series(frame, "score"))
            values, missing = openarm.pair_scores_and_missing(pairs, table_s["s_mean"])
            composition_acc += openarm.accuracy_rows(
                pairs, values, missing, {"model": name, "on": "shuffles (mean of 3)"}
            )
            composition_delta += openarm.paired_rows(
                pairs,
                values,
                pair_values[name],
                {"model": name, "comparison": "shuffled minus real"},
                tested=False,
            )
            for single in ("s1", "s2", "s3"):
                one, one_missing = openarm.pair_scores_and_missing(pairs, table_s[single])
                composition_single += [
                    row
                    for row in openarm.accuracy_rows(
                        pairs, one, one_missing, {"model": name, "on": f"shuffle {single}"}
                    )
                    if row["subset"] == "all"
                ]
            both = (values != 0.5) & (pair_values[name] != 0.5)
            both_rule = (values != 0.5) & (rule != 0.5)
            composition_agree.append(
                {
                    "model": name,
                    "pairs_decided_on_real_and_shuffled": int(both.sum()),
                    "share_same_outcome_real_vs_shuffled": float((values == pair_values[name])[both].mean())
                    if both.any()
                    else float("nan"),
                    "pairs_decided_with_the_rule": int(both_rule.sum()),
                    "share_same_outcome_as_rule_on_shuffles": float((values == rule)[both_rule].mean())
                    if both_rule.any()
                    else float("nan"),
                    "n_missing_pairs": int(missing.sum()),
                }
            )
        composition_acc_df, composition_delta_df = (
            pd.DataFrame(composition_acc),
            pd.DataFrame(composition_delta),
        )
        if not composition_acc_df.empty:
            print(
                "\n9. COMPOSITION CONTROL: accuracy on residue-shuffled variants (corrected units; chance 0.5; "
                "the hydropathy-sum rule scores the same on the shuffled and the real pairs, see accuracy table 1)"
            )
            show = composition_acc_df[(composition_acc_df["units"] == "corrected")]
            print(
                show[
                    [
                        "model",
                        "on",
                        "subset",
                        "n_pairs",
                        "n_units",
                        "mean",
                        "ci_low",
                        "ci_high",
                        "ties",
                        "n_missing",
                    ]
                ]
                .round(3)
                .to_string(index=False)
            )
            print(
                "\n   change from the accuracy on the real variants (shuffled minus real, paired over the pairs)"
            )
            print(
                composition_delta_df[
                    [
                        "model",
                        "units",
                        "acc_a",
                        "acc_b",
                        "diff",
                        "ci_low",
                        "ci_high",
                        "n_units",
                        "units_a_higher",
                        "units_a_lower",
                    ]
                ]
                .round(3)
                .to_string(index=False)
            )
            print("\n   single shuffles (all pairs, corrected units)")
            print(
                pd.DataFrame(composition_single)
                .query("units == 'corrected'")[["model", "on", "mean", "ci_low", "ci_high"]]
                .round(3)
                .to_string(index=False)
            )
            print("\n   agreement of the outcomes")
            print(pd.DataFrame(composition_agree).round(3).to_string(index=False))
            for unit_name in ("corrected", "registered"):
                a_row = composition_acc_df[
                    (composition_acc_df["model"] == "F1")
                    & (composition_acc_df["subset"] == "all")
                    & (composition_acc_df["units"] == unit_name)
                ]
                d_row = composition_delta_df[
                    (composition_delta_df["model"] == "F1") & (composition_delta_df["units"] == unit_name)
                ]
                if len(a_row) == 1 and len(d_row) == 1:
                    composition_reading[unit_name] = part2.composition_reading(a_row.iloc[0], d_row.iloc[0])
            if composition_reading:
                print("\n   REGISTERED READING OF F1 (corrected units decide, registered beside)")
                print(json.dumps(composition_reading, indent=1))

    # validation curves
    curves = []
    summaries = {}
    for arm in ARMS:
        path = p2 / arm / "training_summary.json"
        if path.exists():
            summaries[arm] = json.loads(path.read_text(encoding="utf-8"))
            curves += [{"arm": arm, **row} for row in summaries[arm]["curve"]]
    curves_df = pd.DataFrame(curves)
    if not curves_df.empty:
        print(
            "\n7. VALIDATION CURVES (epoch 0 = untrained; selected epoch per arm: "
            f"{ {a: s['selected_epoch'] for a, s in summaries.items()} })"
        )
        print(curves_df.round(4).to_string(index=False))

    # reading rules
    reading = {}
    needed = (
        not tests.empty
        and {"T1", "T2", "T3"} <= set(tests["comparison"])
        and "F1" in summaries
        and not masking_df.empty
        and contrast
    )
    if needed:
        for unit_name in ("corrected", "registered"):
            f1_mask = (
                masking_df[(masking_df["model"] == "F1") & (masking_df["units"] == unit_name)]
                .iloc[0]
                .to_dict()
            )
            reading[unit_name] = part2.reading_rules(
                tests, f1_mask, contrast[unit_name], part2.learned(summaries["F1"]["curve"]), units=unit_name
            )
        print("\n8. READING RULES (corrected units decide; registered units beside)")
        print(json.dumps(reading, indent=1))
    else:
        print(
            "\n8. READING RULES: not evaluated, a required piece is missing (T1 to T3, F1's summary, masking)"
        )

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, frame in (
        ("accuracy", accuracy_df),
        ("tests", tests),
        ("awareness", aware_df),
        ("low_mass", low_df),
        ("by_evalue", by_evalue_df),
        ("masking", masking_df),
        ("curves", curves_df),
        ("agreement", agreement_df),
        ("composition_accuracy", pd.DataFrame(composition_acc)),
        ("composition_change", pd.DataFrame(composition_delta)),
        ("composition_single", pd.DataFrame(composition_single)),
        ("composition_agreement", pd.DataFrame(composition_agree)),
        ("pair_scores", pair_table),
    ):
        if not frame.empty:
            frame.to_csv(f"{out}_{suffix}.csv", index=False)
    pathlib.Path(f"{out}_reading.json").write_text(
        json.dumps(
            {
                "reading": reading,
                "composition_reading": composition_reading,
                "contrast": contrast,
                "related_pairs": int(related.sum()),
                "related_domains": int(pairs.loc[related, "domain"].nunique()),
            },
            indent=1,
            default=float,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {out}_*.csv and {out}_reading.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ft.FinetuneError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
