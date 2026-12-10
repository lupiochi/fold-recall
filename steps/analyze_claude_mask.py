"""Claude masking test: the registered analysis of PROTOCOL.md, from the collected responses.

    python scripts/analyze_claude_mask.py <responses.jsonl> --public items_cmask_public.csv \
        --private items_cmask_private.csv --pairs claude_mask_pairs.csv --out-prefix <prefix> \
        [--unmasked-responses <armL_r1/responses.jsonl> --items-public <items_public.csv>]

D = p_fold(p) minus mean p_fold(q1..q3), p = substituted residue replaced by X, q1-q3 = three other residues.
Statistic: mean over corrected units of mean D of broken minus tolerated variants, unit bootstrap, two-sided
sign-flip test (part2.masking_test). Truncated, refused or invalid answers are missing, so the variant has no
D.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import pandas as pd

from foldrecall import analysis, part2
from foldrecall import finetune as ft

MODEL = "claude-sonnet-5-5"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("responses")
    ap.add_argument("--public", required=True)
    ap.add_argument("--private", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--unmasked-responses", default="")
    ap.add_argument("--items-public", default="")
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    public, private, chosen = pd.read_csv(args.public), pd.read_csv(args.private), pd.read_csv(args.pairs)
    lengths = dict(zip(public["item_id"], public["length"], strict=True))
    resp = analysis.load_responses(args.responses, lengths)
    if set(resp["model"]) != {MODEL} or set(resp["kind"]) != {"main"}:
        raise ft.FinetuneError(
            f"expected only {MODEL} main answers, found {sorted(set(resp['model']))}, "
            f"{sorted(set(resp['kind']))}"
        )
    if resp["item_id"].duplicated().any():
        raise ft.FinetuneError(
            "an item was answered twice: the registered design has one answer per masked item"
        )
    unknown = set(resp["item_id"]) - set(lengths)
    if unknown:
        raise ft.FinetuneError(f"{len(unknown)} answers are for items that are not in {args.public}")
    resp = resp.set_index("item_id").reindex(public["item_id"])  # a request without an answer is a row
    counts = {
        "masked_items": int(len(resp)),
        "answered": int(resp["answered"].fillna(False).sum()),
        "truncated": int(resp["truncated"].fillna(False).sum()),
        "refused": int(resp["refused"].fillna(False).sum()),
        "no_answer_row": int(resp["result_type"].isna().sum()),
        "usable_p_fold": int(resp["p_ok"].fillna(False).sum()),
        "cost_usd": float(resp["cost_usd"].sum()),
        "mean_output_tokens": float(resp["output_tokens"].mean()),
    }
    print("1. ANSWERS")
    print(json.dumps(counts, indent=1))

    series = resp["p_fold"].astype(float)
    table = part2.masking_table(private, series)
    unit_of = chosen.drop_duplicates("domain").set_index("domain")["unit_corrected"]
    rows = [
        part2.masking_test(table, mapping, {"model": MODEL, "units": name}, tested=True)
        for name, mapping in (("corrected", unit_of), ("registered", None))
    ]
    masking = pd.DataFrame(rows)
    print(
        "\n2. REGISTERED MASKING TEST (positive = hiding the substituted residue raises harmful variants more; "
        "p_fold scale, two-sided sign-flip over units)"
    )
    print(masking.round(4).to_string(index=False))
    primary = masking[masking["units"] == "corrected"].iloc[0]
    reading = {
        "responds_to_the_substituted_residue": bool(primary["p"] < 0.05 and primary["diff"] > 0),
        "diff": float(primary["diff"]),
        "ci_low": float(primary["ci_low"]),
        "ci_high": float(primary["ci_high"]),
        "p": float(primary["p"]),
        "n_units": int(primary["n_units"]),
        "variants_without_D": int(primary["n_missing"]),
    }
    print("\n   reading (as registered):", json.dumps(reading))

    by_mask = (
        private.assign(p_fold=private["mask_id"].map(series))
        .groupby(["kind", "which"])["p_fold"]
        .agg(n="count", mean="mean", median="median")
        .reset_index()
    )
    print("\n3. p_fold BY KIND AND BY WHICH RESIDUE WAS HIDDEN (descriptive)")
    print(by_mask.round(3).to_string(index=False))
    unmasked = pd.DataFrame()
    if args.unmasked_responses and args.items_public:
        items_public = pd.read_csv(args.items_public)
        all_lengths = dict(zip(items_public["item_id"], items_public["length"], strict=True))
        arm = analysis.load_responses(args.unmasked_responses, all_lengths)
        arm = (
            arm[(arm["model"] == MODEL) & (arm["kind"] == "main")]
            .set_index("item_id")["p_fold"]
            .astype(float)
        )
        base = private.drop_duplicates("base_item_id").set_index("base_item_id")[["kind"]].copy()
        base["unmasked"] = arm.reindex(base.index)
        wide = table.set_index("base_item_id")[["p", "q1", "q2", "q3"]]
        base = base.join(wide)
        base["masked_other_mean"] = base[["q1", "q2", "q3"]].mean(axis=1)
        unmasked = (
            base.groupby("kind")
            .agg(
                n=("unmasked", "count"),
                unmasked=("unmasked", "mean"),
                masked_substituted=("p", "mean"),
                masked_other=("masked_other_mean", "mean"),
            )
            .reset_index()
        )
        print(
            "\n4. THE SAME MODEL'S UNMASKED ANSWER TO THESE VARIANTS (arm L, replicate 1) AGAINST THE MASKED ONES "
            "(descriptive)"
        )
        print(unmasked.round(3).to_string(index=False))

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, frame in (
        ("masking", masking),
        ("by_mask", by_mask),
        ("unmasked", unmasked),
        ("variants", table),
    ):
        if not frame.empty:
            frame.to_csv(f"{out}_{suffix}.csv", index=False)
    pathlib.Path(f"{out}_reading.json").write_text(
        json.dumps({"counts": counts, "reading": reading}, indent=1, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {out}_*.csv and {out}_reading.json")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ft.FinetuneError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
