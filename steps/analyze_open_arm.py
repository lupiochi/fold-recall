"""Analysis of arm O (open-weight models, no outside information), as fixed in PROTOCOL.md.

Usage: analyze_open_arm.py <open_dir> <items_folder> <out_prefix> --pairs b2_pairs.csv
                           [--strata strata_provenance.csv] [--exposure c1_exposure_domains.csv
                            --gate c1_exposure_gate.json]

<open_dir> holds the outputs of scripts/run_open_arm.py; <items_folder> is under $FOLDRECALL_RUNS.
Writes <prefix>_accuracy.csv, _differences.csv, _awareness.csv, _exposure.csv and the other tables.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np
import pandas as pd

from foldrecall import openarm
from foldrecall import openmodels as om

TESTED_PAIR = ("q8", "q06")
TESTED_READOUTS = ("Y_chat", "S_contiguous", "S_spaced")
BASE_INSTRUCT = (("q8b", "q8"), ("ol7b", "ol7i"))
REFERENCES = {
    "burial_rule": "score_burial_rule",
    "esm2_pll": "score_esm2_pll",
    "esmfold_plddt": "score_esmfold_plddt",
    "claude_fable_L": "score_fable_L",
    "claude_opus_L": "score_opus_L",
    "claude_sonnet_L": "score_sonnet_L",
}


def discover(folder: pathlib.Path) -> list[tuple[str, str, pathlib.Path]]:
    """(tag, read-out, path) of every output file, from its first record."""
    found = []
    for path in sorted(folder.glob("*.jsonl")):
        records = om.read_records(path)
        if not records:
            continue
        first = records[0]
        found.append((first["tag"], first["readout"], path))
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("open_dir")
    ap.add_argument("items")
    ap.add_argument("out_prefix")
    ap.add_argument("--pairs", required=True, help="b2_pairs.csv (reference pair scores)")
    ap.add_argument("--strata", default="", help="strata_provenance.csv: units and provenance must agree")
    ap.add_argument("--exposure", default="", help="c1_exposure_domains.csv of measurement C")
    ap.add_argument("--gate", default="", help="c1_exposure_gate.json of measurement C")
    args = ap.parse_args(argv)
    runs, data = pathlib.Path(os.environ["FOLDRECALL_RUNS"]), pathlib.Path(os.environ["FOLDRECALL_DATA"])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    items = pd.read_csv(runs / args.items / "items_private.csv")
    public = pd.read_csv(runs / args.items / "items_public.csv")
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
    lengths = dict(zip(public["item_id"], public["length"], strict=True))
    variants = set(pairs["id_tol"]) | set(pairs["id_brk"])
    print(
        f"pairs: {len(pairs)} in {pairs['unit_corrected'].nunique()} corrected units "
        f"({pairs['unit'].nunique()} registered); test domains with a wild type and a shuffle: {len(table)}"
    )

    scores: dict[tuple[str, str], pd.Series] = {}
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    acc, aware, low, verbal, memory = [], [], [], [], []
    pair_table = pairs[["pair_id", "domain", "unit", "unit_corrected", "provenance"]].copy()
    for tag, readout, path in discover(pathlib.Path(args.open_dir)):
        frame = openarm.load_records(str(path), readout)
        if readout == "Y":
            form = frame["form"].iloc[0]
            labels = {f"Y_{form}": openarm.score_series(frame, "score")}
            low.append(openarm.low_mass_row(frame, variants, {"model": tag, "readout": f"Y_{form}"}))
        elif readout == "S":
            labels = {f"S_{name}": openarm.score_series(frame, f"ll_{name}") for name in om.SEQ_FORMS}
        elif readout == "M":
            frames[(tag, "M")] = frame
            memory.append(openarm.memory_gaps(table, frame).assign(model=tag))
            continue
        else:
            parsed = openarm.verbal_table(frame, lengths)
            verbal.append(
                {
                    "model": tag,
                    "records": len(parsed),
                    "answered": int(parsed["answered"].sum()),
                    "truncated": int(parsed["truncated"].sum()),
                    "usable_p_fold": int(parsed["p_ok"].sum()),
                    "clean_format": int(parsed["ok"].sum()),
                    "with_problem_note": int((parsed["n_problems"] > 0).sum()),
                    "output_tokens_median": float(parsed["output_tokens"].median()),
                }
            )
            labels = {"V": pd.Series(parsed["p_fold"].to_numpy(), index=parsed["item_id"].to_numpy())}
        for label, series in labels.items():
            if (tag, label) in scores:
                raise SystemExit(f"two files hold {tag} {label}")
            scores[(tag, label)] = series
            values, missing = openarm.pair_scores_and_missing(pairs, series)
            pair_table[f"{tag}_{label}"] = values
            acc += openarm.accuracy_rows(pairs, values, missing, {"model": tag, "readout": label})
            if label != "V":
                aware.append(openarm.sequence_awareness(table, series, {"model": tag, "readout": label}))

    public_items = list(zip(public["item_id"], public["seq"], strict=True))
    composition = openarm.composition_scores(public["seq"], public_items)
    values, missing = openarm.pair_scores_and_missing(pairs, composition)
    pair_table["composition_rule"] = values
    acc += openarm.accuracy_rows(
        pairs, values, missing, {"model": "composition_rule", "readout": "reference"}
    )
    aware.append(
        openarm.sequence_awareness(table, composition, {"model": "composition_rule", "readout": "reference"})
    )
    for name, column in REFERENCES.items():
        values = reference[column].to_numpy(dtype=float)
        pair_table[name] = values
        acc += openarm.accuracy_rows(
            pairs, values, np.zeros(len(pairs), bool), {"model": name, "readout": "reference"}
        )

    diff = []
    a, b = TESTED_PAIR
    for label in TESTED_READOUTS:
        if f"{a}_{label}" in pair_table and f"{b}_{label}" in pair_table:
            diff += openarm.paired_rows(
                pairs,
                pair_table[f"{a}_{label}"].to_numpy(),
                pair_table[f"{b}_{label}"].to_numpy(),
                {"comparison": f"{a} - {b}", "readout": label},
                tested=True,
            )
    for base, instruct in BASE_INSTRUCT:
        if f"{base}_Y_plain" in pair_table and f"{instruct}_Y_plain" in pair_table:
            diff += openarm.paired_rows(
                pairs,
                pair_table[f"{instruct}_Y_plain"].to_numpy(),
                pair_table[f"{base}_Y_plain"].to_numpy(),
                {"comparison": f"{instruct} - {base}", "readout": "Y_plain"},
                tested=False,
            )
    diff_df = openarm.add_holm(pd.DataFrame(diff)) if diff else pd.DataFrame()

    acc_df = pd.DataFrame(acc)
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
    print("\n1. PAIR ACCURACY (chance 0.5; corrected units; intervals only, no test against chance)")
    print(acc_df.loc[acc_df["units"] == "corrected", cols].round(3).to_string(index=False))
    if not diff_df.empty:
        print(
            "\n2. REGISTERED: Qwen3-8B minus Qwen3-0.6B, same pairs (Holm over the read-outs); "
            "3. base minus instruct (descriptive)"
        )
        print(diff_df.round(4).to_string(index=False))
    aware_df, low_df = pd.DataFrame(aware), pd.DataFrame(low)
    print(
        "\n4. SEQUENCE AWARENESS: wild type scored above its own shuffle (share of test domains; aware = "
        "interval above 0.5)"
    )
    print(aware_df.round(3).to_string(index=False))
    if not low_df.empty:
        print("\n   Yes+No mass below 0.5 on the 400 test variants (flagged: more than half)")
        print(low_df.round(3).to_string(index=False))
    verbal_df = pd.DataFrame(verbal)
    if not verbal_df.empty:
        print("\n   verbal read-out: what came back")
        print(verbal_df.to_string(index=False))

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    memory_df = pd.concat(memory, ignore_index=True) if memory else pd.DataFrame()
    exposure_rows, reading_rows = [], []
    if args.exposure and memory_df.size + len(scores):
        gate = json.loads(pathlib.Path(args.gate).read_text(encoding="utf-8"))
        w = gate["primary_w"]
        if w is None:
            print("\n5. measurement C found no specific window length: no exposure test (as registered)")
        else:
            domains = pd.read_csv(args.exposure).set_index("domain")
            found_domain = domains[f"wt_found_{w}"].astype(bool)
            stratum = dict(zip(table["domain"], table["provenance"], strict=True))
            olmo = sorted(
                {tag for tag, _ in list(scores) + list(frames) if om.resolve(tag).family == "olmo2"}
            )
            burial = openarm.stratified_difference(
                reference["score_burial_rule"].to_numpy(dtype=float),
                pairs["domain"],
                pairs["unit_corrected"],
                pairs["domain"].map(found_domain).to_numpy(bool),
                stratum,
            )
            exposure_rows.append(
                {"model": "burial_rule", "measure": "Y-accuracy control", "tested": False, **burial}
            )
            for tag in sorted({t for t, _ in list(scores) + list(frames)}):
                tested = tag in olmo
                part = memory_df[memory_df["model"] == tag] if not memory_df.empty else memory_df
                if len(part):
                    for column in ("gap_ll_contiguous", "gap_ll_spaced", "gap_identity", "gap_lcp"):
                        if column not in part:
                            continue
                        primary = column == "gap_ll_contiguous"
                        values = part[column].to_numpy(dtype=float)
                        if not np.isfinite(values).all():
                            exposure_rows.append(
                                {
                                    "model": tag,
                                    "measure": f"memory {column}",
                                    "tested": False,
                                    "note": f"{int((~np.isfinite(values)).sum())} domains without "
                                    "a value: not compared",
                                }
                            )
                            continue
                        result = openarm.stratified_difference(
                            values,
                            part["domain"],
                            part["unit_corrected"],
                            part["domain"].map(found_domain).to_numpy(bool),
                            stratum,
                            test=tested and primary,
                        )
                        exposure_rows.append(
                            {
                                "model": tag,
                                "measure": f"memory {column}",
                                "tested": tested and primary,
                                **result,
                            }
                        )
                label = "Y_plain" if om.resolve(tag).kind == "base" else "Y_chat"
                if (tag, label) in scores:
                    values = pair_table[f"{tag}_{label}"].to_numpy(dtype=float)
                    result = openarm.stratified_difference(
                        values,
                        pairs["domain"],
                        pairs["unit_corrected"],
                        pairs["domain"].map(found_domain).to_numpy(bool),
                        stratum,
                        test=tested,
                    )
                    exposure_rows.append(
                        {"model": tag, "measure": f"accuracy {label}", "tested": tested, **result}
                    )
            exposure_df = pd.DataFrame(exposure_rows)
            exposure_df["family"] = exposure_df["measure"].str.split(" ").str[0]
            exposure_df = openarm.add_holm(exposure_df, family=("family",))
            for row in exposure_df[exposure_df["tested"]].to_dict("records"):
                control = burial if row["family"] == "accuracy" else None
                reading_rows.append(
                    {
                        "model": row["model"],
                        "measure": row["measure"],
                        "diff": row["diff"],
                        "p": row["p"],
                        "p_holm": row["p_holm"],
                        "control_p": control["p"] if control else np.nan,
                        "reading": openarm.reading_exposure(row, control),
                    }
                )
            show = [
                "model",
                "measure",
                "tested",
                "n_domains_found",
                "n_domains_not",
                "n_units_found",
                "n_units_not",
                "acc_found",
                "acc_not",
                "diff",
                "ci_low",
                "ci_high",
                "p",
                "p_holm",
            ]
            print(
                f"\n5. EXPOSURE (wild type found at {w} letters in the OLMo-2 corpus minus not found; "
                "permutations inside provenance strata; acc_* are group means of the measure)"
            )
            print(exposure_df[show].round(4).to_string(index=False))
            print("\n   FIXED READING (OLMo-2 models)")
            print(pd.DataFrame(reading_rows).round(4).to_string(index=False))
            exposure_df.to_csv(f"{out}_exposure.csv", index=False)
            pd.DataFrame(reading_rows).to_csv(f"{out}_reading.csv", index=False)

    acc_df.to_csv(f"{out}_accuracy.csv", index=False)
    diff_df.to_csv(f"{out}_differences.csv", index=False)
    aware_df.to_csv(f"{out}_awareness.csv", index=False)
    low_df.to_csv(f"{out}_low_mass.csv", index=False)
    verbal_df.to_csv(f"{out}_verbal_counts.csv", index=False)
    memory_df.to_csv(f"{out}_memory.csv", index=False)
    pair_table.to_csv(f"{out}_pair_scores.csv", index=False)
    print("\nwrote", f"{out}_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
