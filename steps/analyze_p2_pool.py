"""Part 2, before any training: how many training domains are left once the benchmark is kept out?

Counts a leakage-safe training pool (strict and loose) after dropping the benchmark domains, their WT_cluster
units and every domain aligning to a benchmark wild type (identity >= 0.30 over >= 50%, or E <= 1e-3), with
a composition-preserving shuffle null. No model, no GPU; only counts and domain names are written.

  python scripts/analyze_p2_pool.py --table <Tsuboyama2023_Dataset2_Dataset3.csv> --items <items_private.csv> \
      --out <prefix>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from foldrecall import data
from foldrecall import retrieval as R

IDENTITY_MIN, COVERAGE_MIN, EVALUE_MAX = 0.30, 0.50, 1e-3
PAIR_EVALUE_MAX = 0.1  # pairs listed in <out>_related_pairs.csv
NULL_SEED = 20261209


def similarity(a: str, b: str, n_residues: int) -> tuple[float, float, float]:
    """(identity, coverage, E-value) of the best local alignment of a (the query) against b, as arm G reads them:
    identity is over aligned columns, coverage is the aligned share of the SHORTER sequence."""
    q_blocks, t_blocks = R.local_blocks(a, b)
    row = R.anchored_row(len(a), q_blocks, t_blocks, b)
    aligned = sum(1 for c in row if c not in ".-")
    shorter = min(len(a), len(b))
    ev = R.evalue(R.bit_score(R.local_score(a, b)), shorter, n_residues)
    return R.row_identity(a, row), aligned / shorter, ev


def scan(
    queries: Sequence[tuple[str, str]],
    held: Sequence[tuple[str, str]],
    n_residues: int,
    pairs: list | None = None,
) -> pd.DataFrame:
    """For each (name, sequence): its best identity (at coverage >= 50%) and its best E-value against the held-out
    wild types, with the partner that gave each. When `pairs` is a list, every (query, held-out, identity,
    coverage, E-value) with E <= PAIR_EVALUE_MAX is appended to it: which held-out domains each query touches."""
    rows = []
    for name, seq in queries:
        best_identity, identity_partner = 0.0, ""
        best_evalue, evalue_partner = float("inf"), ""
        for held_name, held_seq in held:
            ident, cov, ev = similarity(seq, held_seq, n_residues)
            if cov >= COVERAGE_MIN and ident > best_identity:
                best_identity, identity_partner = ident, held_name
            if ev < best_evalue:
                best_evalue, evalue_partner = ev, held_name
            if pairs is not None and ev <= PAIR_EVALUE_MAX:
                pairs.append(
                    {
                        "pool_domain": name,
                        "benchmark_domain": held_name,
                        "identity": ident,
                        "coverage": cov,
                        "evalue": ev,
                    }
                )
        rows.append(
            {
                "domain": name,
                "max_identity_cov50": best_identity,
                "identity_partner": identity_partner,
                "min_evalue": best_evalue,
                "evalue_partner": evalue_partner,
            }
        )
    table = pd.DataFrame(rows)
    table["related_by_identity"] = table["max_identity_cov50"] >= IDENTITY_MIN
    table["related_by_evalue"] = table["min_evalue"] <= EVALUE_MAX
    table["related"] = table["related_by_identity"] | table["related_by_evalue"]
    return table


def shuffled(seq: str, rng: np.random.Generator) -> str:
    return "".join(rng.permutation(list(seq)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--table", required=True, help="Tsuboyama2023_Dataset2_Dataset3_20230416.csv")
    parser.add_argument(
        "--items", required=True, help="items_private.csv of the benchmark (domain, unit, split)"
    )
    parser.add_argument("--out", required=True, help="output prefix")
    args = parser.parse_args(argv)

    df = data.read_table(args.table)
    dom = data.domain_table(df)
    items = pd.read_csv(args.items, usecols=["domain", "unit", "split"]).drop_duplicates()
    held = dom[dom["domain"].isin(items["domain"])]
    held_units = set(items["unit"])
    held_seqs = list(zip(held["domain"], held["seq"], strict=True))
    n_residues = int(held["length"].sum())

    loose = dom[(dom["n_seq_variants"] == 1) & dom["dg_wt"].notna()]
    summary: dict[str, object] = {
        "benchmark": {
            "domains": len(held),
            "splits": items["split"].value_counts().to_dict(),
            "residues": n_residues,
        },
        "domains_in_table_with_one_sequence_and_a_wild_type_dg": len(loose),
        "domains_passing_the_benchmark_eligibility_rules": int(dom["eligible"].sum()),
    }
    pool = loose[~loose["domain"].isin(held["domain"])]
    summary["loose_without_benchmark_domains"] = len(pool)
    pool = pool[~pool["unit"].isin(held_units)]
    summary["loose_without_same_homology_unit"] = len(pool)

    queries = list(zip(pool["domain"], pool["seq"], strict=True))
    related_pairs: list = []
    table = scan(queries, held_seqs, n_residues, related_pairs).merge(
        pool[["domain", "stratum", "unit", "length", "eligible", "dg_wt"]], on="domain"
    )
    rng = np.random.default_rng(NULL_SEED)
    null = scan([(d, shuffled(s, rng)) for d, s in queries], held_seqs, n_residues).merge(
        pool[["domain", "stratum"]], on="domain"
    )

    # Labelled singles per domain: every numeric, uncensored dG, and the registered classes of data.singles
    # (those exist for eligible domains only).
    sub = df[(df["mut_type"] != "wt") & df["WT_name"].isin(table["domain"])]
    sub = sub[sub["mut_type"].str.match(data.SUB) & sub["dg"].notna() & sub["dg_flag"].ne("above")]
    table["n_singles_numeric"] = table["domain"].map(sub.groupby("WT_name").size()).fillna(0).astype(int)
    cls = data.singles(df, dom).groupby(["WT_name", "cls"]).size().unstack(fill_value=0)
    for c in ("broken", "tolerated"):
        table[f"n_{c}"] = (
            table["domain"].map(cls[c] if c in cls else pd.Series(dtype=int)).fillna(0).astype(int)
        )

    def count(frame: pd.DataFrame) -> dict[str, object]:
        return {
            "domains": len(frame),
            "by_stratum": frame["stratum"].value_counts().to_dict(),
            "singles_numeric": int(frame["n_singles_numeric"].sum()),
            "singles_broken": int(frame["n_broken"].sum()),
            "singles_tolerated": int(frame["n_tolerated"].sum()),
        }

    summary["loose_after_step2"] = count(table)
    summary["strict_after_step2"] = count(table[table["eligible"]])
    flags = {
        "identity_ge_30_cov_ge_50": "related_by_identity",
        "evalue_le_1e-3": "related_by_evalue",
        "either": "related",
    }
    summary["filter_flags_real_domains"] = {k: int(table[v].sum()) for k, v in flags.items()}
    summary["filter_flags_shuffled_null"] = {k: int(null[v].sum()) for k, v in flags.items()}
    summary["filter_flags_by_stratum"] = {
        "real": {
            s: {k: int(g[v].sum()) for k, v in flags.items()} | {"n": len(g)}
            for s, g in table.groupby("stratum")
        },
        "shuffled_null": {
            s: {k: int(g[v].sum()) for k, v in flags.items()} | {"n": len(g)}
            for s, g in null.groupby("stratum")
        },
    }
    for label, rule in (
        ("either", "related"),
        ("evalue_only", "related_by_evalue"),
        ("identity_only", "related_by_identity"),
    ):
        kept = table[~table[rule]]
        summary[f"loose_after_filter_{label}"] = count(kept)
        summary[f"strict_after_filter_{label}"] = count(kept[kept["eligible"]])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(f"{out}_domains.csv", index=False)
    null.to_csv(f"{out}_null.csv", index=False)
    pd.DataFrame(
        related_pairs, columns=["pool_domain", "benchmark_domain", "identity", "coverage", "evalue"]
    ).sort_values(["pool_domain", "evalue"]).to_csv(f"{out}_related_pairs.csv", index=False)
    Path(f"{out}_summary.json").write_text(
        json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=1, default=str))
    print(
        f"wrote {out}_domains.csv, {out}_null.csv, {out}_related_pairs.csv and {out}_summary.json",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
