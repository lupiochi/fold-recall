"""Measurement C: are the wild-type sequences in a public training corpus? Analysis as fixed in PROTOCOL.md.

Usage: analyze_corpus_exposure.py <search_folder> <exposure_ids.csv> <items_private.csv>
                                  <strata_provenance.csv> <b2_pairs.csv> <out_prefix>
                                  [--arm-l armL_low_pair_scores.csv]
                                  [--arm-p armP_recognition_corrected.csv] [--allow-incomplete]
<search_folder> is what scripts/run_corpus_search.py wrote; of the private item table only item_id, domain,
kind and split are read. Compares arm L accuracy where the wild type is found and not found (corrected-unit
bootstrap and permutation, Holm over models); stops on an incomplete search unless --allow-incomplete. Writes
<out_prefix>_domains.csv, _description.csv, _accuracy.csv, _reading.csv, _recognition.csv, _gate.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

from foldrecall import exposure

ARM_L = {
    "score_fable_L": "score_claude-fable-5-2",
    "score_opus_L": "score_claude-opus-5-5",
    "score_sonnet_L": "score_claude-sonnet-5-5",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("search", help="folder written by run_corpus_search.py")
    ap.add_argument("ids", help="exposure_ids.csv: item_id, kind")
    ap.add_argument("items", help="items_private.csv (item_id, domain, kind, split are read)")
    ap.add_argument("strata", help="strata_provenance.csv")
    ap.add_argument("pairs", help="b2_pairs.csv")
    ap.add_argument("out_prefix")
    ap.add_argument("--arm-l", default="", help="armL_low_pair_scores.csv, to check the arm L columns")
    ap.add_argument("--arm-p", default="", help="armP_recognition_corrected.csv")
    ap.add_argument(
        "--allow-incomplete", action="store_true", help="describe an unfinished search; no analysis"
    )
    ap.add_argument("--n-boot", type=int, default=exposure.N_BOOT)
    ap.add_argument("--n-perm", type=int, default=exposure.N_PERM)
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    search = pathlib.Path(args.search)
    manifest = json.loads((search / "manifest.json").read_text(encoding="utf-8"))
    print(
        f"search: status {manifest.get('status')!r}, index {manifest.get('index')}, "
        f"parameters {json.dumps(manifest.get('parameters'))}"
    )
    print(
        f"        requests sent {manifest.get('requests_sent')}, cache hits {manifest.get('cache_hits')}, "
        f"errors {manifest.get('errors')}, items done {manifest.get('items_done')} of {manifest.get('n_items')}"
    )

    ids = pd.read_csv(args.ids, dtype=str)
    items = pd.read_csv(args.items, usecols=["item_id", "domain", "kind", "split"], dtype=str)
    strata = pd.read_csv(args.strata)
    seqs = exposure.sequence_table(pd.read_csv(search / "summary.csv", dtype={"id": str}), ids)
    domains = exposure.domain_table(seqs, items, strata)
    incomplete = int((~seqs["complete"]).sum())
    print(
        f"sequences: {len(ids)} listed ({ids['kind'].value_counts().to_dict()}); "
        f"{incomplete} of {len(seqs)} sequence-by-length rows incomplete"
    )

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    described = exposure.description(domains)
    domains.to_csv(f"{out}_domains.csv", index=False)
    described.to_csv(f"{out}_description.csv", index=False)
    print("\n1. DESCRIPTION (found: at least one window with a count above 0; covered: every window)")
    print(described.round(3).to_string(index=False))

    gate = exposure.specificity_gate(domains)
    pathlib.Path(f"{out}_gate.json").write_text(json.dumps(gate, indent=1) + "\n", encoding="utf-8")
    print(
        f"\n2. SPECIFICITY GATE (at most {exposure.MAX_SHUFFLES_FOUND} of the shuffled items may be found): "
        f"{json.dumps(gate)}"
    )
    if incomplete or manifest.get("status") != "complete":
        if not args.allow_incomplete:
            raise SystemExit(
                "the search is not complete: resume it, or pass --allow-incomplete for the description"
            )
        print("\nINCOMPLETE SEARCH: description only, no comparison of accuracies.")
        return 0
    primary = gate["primary_w"]
    if primary is None:
        print("\nNo window length is specific: counts reported, no comparison of accuracies (as registered).")
        return 0

    pairs = pd.read_csv(args.pairs)
    if pairs["pair_id"].duplicated().any() or len(pairs) != 200:
        raise SystemExit(f"expected the 200 pairs of the test split, got {len(pairs)} rows")
    if args.arm_l:
        arm_l = pd.read_csv(args.arm_l).set_index("pair_id")
        for column, source in ARM_L.items():
            same = np.array_equal(
                pairs[column].to_numpy(float), arm_l.loc[pairs["pair_id"], source].to_numpy(float)
            )
            if not same:
                raise SystemExit(f"{column} differs from {source} of {args.arm_l}")
        print(f"\narm L columns agree with {args.arm_l}, pair by pair")

    table = exposure.accuracy_by_exposure(pairs, domains, primary, n_boot=args.n_boot, n_perm=args.n_perm)
    table.to_csv(f"{out}_accuracy.csv", index=False)
    cols = [
        "score",
        "subset",
        "definition",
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
    first = table["definition"] == f"found_{primary}"
    print(
        f"\n3. REGISTERED: arm L, wild type found at {primary} letters minus not found "
        f"(corrected units; Holm over the three models)"
    )
    print(table.loc[table["tested"], cols].round(4).to_string(index=False))
    print(
        "\n4. DESCRIPTIONS, NO TEST (an interval only where both groups have at least "
        f"{exposure.MIN_UNITS} units)"
    )
    print(table.loc[~table["tested"] & first, cols[:-2]].round(4).to_string(index=False))
    print("\n   stricter definitions (covered at the primary length; found at the other length)")
    print(table.loc[~first, cols[:-2]].round(4).to_string(index=False))

    verdict = exposure.reading(table)
    verdict.to_csv(f"{out}_reading.csv", index=False)
    print(
        "\n5. THE FIXED READING: 'accuracy is higher where the wild type is in the corpus, beyond provenance'"
    )
    print(
        "   needs (a) the tested difference, (b) the same inside the natural domains, (c) none for the burial rule"
    )
    print(verdict.round(4).to_string(index=False))

    if args.arm_p:
        recognition = exposure.recognition_table(pd.read_csv(args.arm_p), domains, primary)
        recognition.to_csv(f"{out}_recognition.csv", index=False)
        print("\n   found in the corpus against recognised in arm P (test domains, counts, no test)")
        print(recognition.round(3).to_string(index=False))
    print("\nwrote", f"{out}_*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
