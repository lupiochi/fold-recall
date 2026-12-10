"""Part 2: build the training and validation pairs of arms F1, F0 and F3.

    python scripts/build_p2_pairs.py --table <Tsuboyama2023_Dataset2_Dataset3.csv> \\
        --items <items_private.csv> --pool <p2_pool_domains.csv> --out-dir <dir>

A pair is two single substitutions of one domain to the SAME amino acid, one broken, one tolerated (`pos` is
trained to score HIGHER). Stops if a domain is in the benchmark or an F1/F0/validation sequence shares a
12-residue window with it; for F3 that count is only reported (its pool holds relatives on purpose).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from foldrecall import data
from foldrecall import finetune as ft

EVALUE_MAX = 1e-3
COLUMNS = [
    "split",
    "domain",
    "unit",
    "stratum",
    "new_aa",
    "pos_seq",
    "neg_seq",
    "pos_mut",
    "neg_mut",
    "pos_dg",
    "neg_dg",
]


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def domain_pairs(g: pd.DataFrame) -> list[dict]:
    """Every (tolerated, broken) pair of one domain with the same new amino acid."""
    out = []
    for aa, h in g.groupby("mut_aa"):
        brk, tol = h[h["cls"] == "broken"], h[h["cls"] == "tolerated"]
        for _, b in brk.iterrows():
            for _, t in tol.iterrows():
                out.append(
                    {
                        "new_aa": aa,
                        "pos_seq": t["aa_seq"],
                        "neg_seq": b["aa_seq"],
                        "pos_mut": f"{t['wt_aa']}{t['pos']}{t['mut_aa']}",
                        "neg_mut": f"{b['wt_aa']}{b['pos']}{b['mut_aa']}",
                        "pos_dg": float(t["dg"]),
                        "neg_dg": float(b["dg"]),
                    }
                )
    return out


def draw(pairs: list[dict], cap: int, domain: str, tag: str) -> list[dict]:
    """At most `cap` pairs, uniformly without replacement, by a generator keyed on (seed, domain, tag)."""
    if len(pairs) <= cap:
        return list(pairs)
    key = int.from_bytes(hashlib.sha256(f"{ft.SEED}|{domain}|{tag}".encode()).digest()[:8], "big")
    index = np.random.default_rng(key).choice(len(pairs), size=cap, replace=False)
    return [pairs[int(i)] for i in sorted(index)]


def build(args: argparse.Namespace) -> dict:
    df = data.read_table(args.table)
    dom = data.domain_table(df)
    singles = data.singles(df, dom)
    items = pd.read_csv(args.items)
    bench_domains = set(items["domain"])
    bench_units = set(items["unit"])
    bench_seqs = sorted(set(items["seq"]))

    pool = pd.read_csv(args.pool)
    elig = pool[pool["eligible"]]
    clean = elig[elig["min_evalue"] > EVALUE_MAX]
    wide = elig
    for name, frame in (("P_clean", clean), ("P_wide", wide)):
        if set(frame["domain"]) & bench_domains or set(frame["unit"]) & bench_units:
            raise ft.FinetuneError(f"{name} holds a benchmark domain or a benchmark homology unit")

    units = sorted(clean["unit"].unique())
    np.random.default_rng(ft.SEED).shuffle(units)
    val_units = set(units[: ft.TRAIN["n_validation_units"]])
    val_domains = sorted(clean[clean["unit"].isin(val_units)]["domain"])

    meta = pool.set_index("domain")[["unit", "stratum"]]
    by_domain = {d: g for d, g in singles.groupby("WT_name")}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def rows_for(domains: list[str], split: str, cap: int, tag: str) -> list[dict]:
        rows = []
        for d in domains:
            if d not in by_domain:
                continue
            for p in draw(domain_pairs(by_domain[d]), cap, d, tag):
                rows.append(
                    {
                        "split": split,
                        "domain": d,
                        "unit": meta.loc[d, "unit"],
                        "stratum": meta.loc[d, "stratum"],
                        **p,
                    }
                )
        return rows

    cap_train, cap_val = ft.TRAIN["max_train_pairs_per_domain"], ft.TRAIN["max_val_pairs_per_domain"]
    val = rows_for(val_domains, "val", cap_val, "val")
    train_clean = rows_for(sorted(set(clean["domain"]) - set(val_domains)), "train", cap_train, "train")
    train_wide = rows_for(sorted(set(wide["domain"]) - set(val_domains)), "train", cap_train, "train")
    swap = np.random.default_rng(ft.SEED + 1).random(len(train_clean)) < 0.5
    permuted = [
        (
            {
                **r,
                "pos_seq": r["neg_seq"],
                "neg_seq": r["pos_seq"],
                "pos_mut": r["neg_mut"],
                "neg_mut": r["pos_mut"],
                "pos_dg": r["neg_dg"],
                "neg_dg": r["pos_dg"],
            }
            if s
            else dict(r)
        )
        for r, s in zip(train_clean, swap, strict=True)
    ]

    files = {
        "pairs_val.csv": val,
        "pairs_F1_train.csv": train_clean,
        "pairs_F0_train.csv": permuted,
        "pairs_F3_train.csv": train_wide,
    }
    checks: dict = {}
    for name, rows in files.items():
        frame = pd.DataFrame(rows, columns=COLUMNS)
        if (frame["pos_seq"] == frame["neg_seq"]).any():
            raise ft.FinetuneError(f"{name}: a pair has two equal sequences")
        frame.to_csv(out_dir / name, index=False)
        seqs = sorted(set(frame["pos_seq"]) | set(frame["neg_seq"]))
        shared = ft.shared_windows(seqs, bench_seqs, 12)
        checks[name] = {
            "pairs": len(frame),
            "domains": int(frame["domain"].nunique()),
            "sequences": len(seqs),
            "sequences_sharing_a_12mer_with_the_benchmark": shared,
            "by_stratum": frame.groupby("stratum")["domain"].nunique().to_dict(),
            "pairs_per_domain_min_median_max": [
                int(x) for x in frame.groupby("domain").size().agg(["min", "median", "max"])
            ],
        }
        if name != "pairs_F3_train.csv" and shared:
            raise ft.FinetuneError(f"{name}: {shared} sequences share a 12-residue window with the benchmark")
    f0 = pd.read_csv(out_dir / "pairs_F0_train.csv")
    f1 = pd.read_csv(out_dir / "pairs_F1_train.csv")
    checks["pairs_F0_train.csv"]["share_of_pairs_with_swapped_roles"] = float(
        (f0["pos_seq"] != f1["pos_seq"]).mean()
    )

    manifest = {
        "script": "scripts/build_p2_pairs.py",
        "seed": ft.SEED,
        "validation_units": sorted(val_units),
        "validation_domains": val_domains,
        "pools": {
            "P_clean": {"domains": int(clean["domain"].nunique())},
            "P_wide": {"domains": int(wide["domain"].nunique())},
        },
        "singles_labelled": {
            "broken": int((singles["cls"] == "broken").sum()),
            "tolerated": int((singles["cls"] == "tolerated").sum()),
        },
        "caps": {"train_per_domain": cap_train, "val_per_domain": cap_val},
        "files": checks,
        "input_sha256": {"pool": sha256(args.pool), "items": sha256(args.items), "table": sha256(args.table)},
        "output_sha256": {name: sha256(out_dir / name) for name in files},
        "script_sha256": sha256(__file__),
        "finetune_sha256": sha256(Path(ft.__file__)),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, default=str) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--table", required=True, help="Tsuboyama2023_Dataset2_Dataset3_20230416.csv")
    parser.add_argument(
        "--items", required=True, help="items_private.csv of the benchmark (domain, unit, seq)"
    )
    parser.add_argument("--pool", required=True, help="p2_pool_domains.csv from scripts/analyze_p2_pool.py")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    try:
        manifest = build(args)
    except ft.FinetuneError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k not in ("output_sha256", "input_sha256")},
            indent=1,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
