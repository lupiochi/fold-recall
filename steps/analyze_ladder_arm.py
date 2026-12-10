"""Analysis of arm G (the retrieval ladder on open-weight chat models), as fixed in PROTOCOL.md.

Usage: analyze_ladder_arm.py <ladder_dir> <items_folder> <contexts.jsonl> <out_prefix>
                             [--open-dir <arm O folder>] [--strata strata_provenance.csv]

<ladder_dir> holds the outputs of scripts/run_ladder_arm.py; <contexts.jsonl> is the retrieval output the
prompts were built from. Registered comparisons: Qwen3-8B only, Holm over four (rag@c minus none for c = 0.50,
0.90, 1.00, and wildtype minus none); the rest is descriptive. Writes <prefix>_accuracy.csv, _differences.csv
and more."""

from __future__ import annotations

import argparse
import json
import os
import pathlib

import numpy as np
import pandas as pd

from foldrecall import ladder, openarm
from foldrecall import openmodels as om

TESTED_MODEL = "q8"


def discover(folder: pathlib.Path) -> list[tuple[str, str, pathlib.Path]]:
    found = []
    for path in sorted(folder.glob("ladder_*.jsonl")):
        records = om.read_records(path)
        if records:
            found.append((records[0]["tag"], records[0]["condition"], path))
    return found


def comparisons(
    tag: str, pair_table: pd.DataFrame, has_rows: dict[float, np.ndarray], parent: np.ndarray
) -> list[tuple[str, str, str, np.ndarray | None, bool]]:
    """(name, a, b, mask, tested) for one model; only Qwen3-8B has tested rows."""
    main = tag == TESTED_MODEL
    out = []
    for cap in ladder.CAPS:
        c = f"{cap:.2f}"
        out.append((f"rag@{c} - none", f"rag@{c}", "none", has_rows[cap], main))
        out.append((f"rag@{c} - none (all pairs)", f"rag@{c}", "none", None, False))
        out.append((f"rag@{c} - distractor@{c}", f"rag@{c}", f"distractor@{c}", has_rows[cap], False))
        out.append((f"distractor@{c} - none", f"distractor@{c}", "none", has_rows[cap], False))
    out.append(("rag@1.00 - rag@0.90 (parent-like rows)", "rag@1.00", "rag@0.90", parent, False))
    out.append(("wildtype - none", "wildtype", "none", None, main))
    return [row for row in out if f"{tag}|{row[1]}" in pair_table and f"{tag}|{row[2]}" in pair_table]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ladder_dir")
    ap.add_argument("items")
    ap.add_argument("contexts")
    ap.add_argument("out_prefix")
    ap.add_argument("--open-dir", default="", help="arm O outputs, for the reproducibility check of 'none'")
    ap.add_argument("--strata", default="")
    args = ap.parse_args(argv)
    runs, data = pathlib.Path(os.environ["FOLDRECALL_RUNS"]), pathlib.Path(os.environ["FOLDRECALL_DATA"])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    items = pd.read_csv(runs / args.items / "items_private.csv")
    clusters = pd.read_csv(data / "Single_DMS_list.csv", usecols=["name", "WT_cluster"], dtype=str)
    pairs = openarm.test_pairs(items, clusters.set_index("name")["WT_cluster"])
    if args.strata:
        strata = pd.read_csv(args.strata).set_index("domain")
        assert (pairs["unit_corrected"] == pairs["domain"].map(strata["unit_corrected"])).all(), (
            "units differ"
        )
        assert (pairs["provenance"] == pairs["domain"].map(strata["provenance"])).all(), "provenance differs"
    variants = set(pairs["id_tol"]) | set(pairs["id_brk"])
    with open(args.contexts, encoding="utf-8") as handle:
        flags = openarm.context_flags(json.loads(line) for line in handle)
    has_rows, rule_rows = {}, []
    pair_table = pairs[["pair_id", "domain", "unit", "unit_corrected", "provenance"]].copy()
    acc = []
    for cap in ladder.CAPS:
        part = flags[np.isclose(flags["cap"], cap)].set_index("item_id")
        has_rows[cap] = openarm.both(pairs, part["n_rows"] > 0)
        profile = part["profile_loglik"]
        values, missing = openarm.pair_scores_and_missing(pairs, profile)
        pair_table[f"profile_rule|{cap:.2f}"] = values
        acc += openarm.accuracy_rows(
            pairs, values, missing, {"model": "profile_rule", "condition": f"rag@{cap:.2f}", "pairs": "all"}
        )
        mask = has_rows[cap]
        if mask.any():
            sub = pairs[mask].reset_index(drop=True)
            acc += openarm.accuracy_rows(
                sub,
                values[mask],
                missing[mask],
                {"model": "profile_rule", "condition": f"rag@{cap:.2f}", "pairs": "with rows"},
            )
        rule_rows.append(
            {
                "cap": cap,
                "pairs_with_rows": int(mask.sum()),
                "domains_with_rows": int(pairs.loc[mask, "domain"].nunique()),
            }
        )
    top = flags[np.isclose(flags["cap"], 1.0)].set_index("item_id")
    parent = openarm.both(pairs, top["parent_like"])
    print(
        f"pairs: {len(pairs)}; both variants with Swiss-Prot rows: "
        + ", ".join(f"{r['pairs_with_rows']} pairs at cap {r['cap']:.2f}" for r in rule_rows)
        + f"; with a parent-like row at cap 1.00: {int(parent.sum())}"
    )

    scores: dict[tuple[str, str], pd.Series] = {}
    low, absent = [], []
    for tag, condition, path in discover(pathlib.Path(args.ladder_dir)):
        frame = openarm.load_records(str(path), ladder.READOUT, condition)
        if (tag, condition) in scores:
            raise SystemExit(f"two files hold {tag} {condition}")
        series = openarm.score_series(frame, "score")
        scores[(tag, condition)] = series
        absent.append(
            {
                "model": tag,
                "condition": condition,
                "records": len(frame),
                "absent_test_variants": len(variants - set(frame["item_id"])),
            }
        )
        low.append(openarm.low_mass_row(frame, variants, {"model": tag, "condition": condition}))
        values, missing = openarm.pair_scores_and_missing(pairs, series)
        pair_table[f"{tag}|{condition}"] = values
        acc += openarm.accuracy_rows(
            pairs, values, missing, {"model": tag, "condition": condition, "pairs": "all"}
        )
        kind, cap = ladder.parse_condition(condition)
        if cap is not None and has_rows[cap].any():
            mask = has_rows[cap]
            sub = pairs[mask].reset_index(drop=True)
            acc += openarm.accuracy_rows(
                sub, values[mask], missing[mask], {"model": tag, "condition": condition, "pairs": "with rows"}
            )

    diff = []
    for tag in sorted({t for t, _ in scores}):
        for name, a, b, mask, tested in comparisons(tag, pair_table, has_rows, parent):
            if mask is not None and not mask.any():
                continue
            diff += openarm.paired_rows(
                pairs,
                pair_table[f"{tag}|{a}"].to_numpy(),
                pair_table[f"{tag}|{b}"].to_numpy(),
                {"model": tag, "comparison": name},
                tested=tested,
                mask=mask,
            )
    diff_df = openarm.add_holm(pd.DataFrame(diff)) if diff else pd.DataFrame()

    repro = []
    if args.open_dir:
        for path in sorted(pathlib.Path(args.open_dir).glob("*.jsonl")):
            records = om.read_records(path)
            if not records or records[0]["readout"] != "Y" or records[0].get("form") != "chat":
                continue
            tag = records[0]["tag"]
            if (tag, "none") not in scores:
                continue
            arm_o = openarm.score_series(openarm.load_records(str(path), "Y"), "score")
            arm_g = scores[(tag, "none")]
            shared = sorted(set(arm_o.index) & set(arm_g.index))
            gap = (arm_g.loc[shared] - arm_o.loc[shared]).abs()
            repro.append(
                {
                    "model": tag,
                    "items_compared": len(shared),
                    "max_abs_difference": float(gap.max()),
                    "identical": int((gap == 0).sum()),
                }
            )

    acc_df, low_df, absent_df, repro_df = (pd.DataFrame(x) for x in (acc, low, absent, repro))
    cols = [
        "model",
        "condition",
        "pairs",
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
    corrected = acc_df[(acc_df["units"] == "corrected") & (acc_df["subset"] == "all")]
    print("\n1. PAIR ACCURACY (corrected units, chance 0.5; 'with rows' = both variants had Swiss-Prot rows)")
    print(corrected[cols].round(3).to_string(index=False))
    print("\n   records per file (400 test variants expected)")
    print(absent_df.to_string(index=False))
    if not diff_df.empty:
        show = [
            "model",
            "comparison",
            "units",
            "tested",
            "acc_a",
            "acc_b",
            "diff",
            "ci_low",
            "ci_high",
            "p",
            "p_holm",
            "n_pairs",
            "n_units",
            "units_a_higher",
            "units_a_lower",
        ]
        print(f"\n2. REGISTERED ({TESTED_MODEL}, Holm over four per unit definition)")
        print(diff_df.loc[diff_df["tested"], show].round(4).to_string(index=False))
        print("\n3. DESCRIPTIVE, NO TEST")
        print(
            diff_df.loc[~diff_df["tested"] & (diff_df["units"] == "corrected"), show[:9] + show[11:]]
            .round(4)
            .to_string(index=False)
        )
    print("\n   Yes+No mass below 0.5 (flagged: more than half of the 400 test variants)")
    print(low_df.round(3).to_string(index=False))
    if not repro_df.empty:
        print("\n4. 'none' against arm O's yes/no read-out of the same model")
        print(repro_df.to_string(index=False))
    reading = pd.DataFrame()
    if not diff_df.empty and diff_df["tested"].any():
        reading = openarm.ladder_reading(diff_df, TESTED_MODEL)
        print(f"\n5. FIXED READING ({TESTED_MODEL}, corrected units)")
        print(reading.to_string(index=False))

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    acc_df.to_csv(f"{out}_accuracy.csv", index=False)
    diff_df.to_csv(f"{out}_differences.csv", index=False)
    low_df.merge(absent_df, on=["model", "condition"]).to_csv(f"{out}_low_mass.csv", index=False)
    repro_df.to_csv(f"{out}_reproducibility.csv", index=False)
    reading.to_csv(f"{out}_reading.csv", index=False)
    pair_table.to_csv(f"{out}_pair_scores.csv", index=False)
    print("\nwrote", f"{out}_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
