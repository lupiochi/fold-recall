"""Template retrieval for TRAINING (part 3), and how often a chain has a template at all.

    python scripts/p3_train_templates.py --data <p3 folder> --mmseqs <mmseqs binary> [--threads 24]
        [--max-seqs 1000] [--no-date-rule] [--afdb-only] [--reuse-raw]

A PDB query's template must come from another entry with a strictly earlier release date; val and test chains
are searched only as a diagnostic, never for training or a score. Writes train_hits, coords_train_unreduced
and strata_templates under <data>/templates/."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foldrecall import fold3_search as fs  # noqa: E402

MAX_SEQS = 1000
OUT_COLUMNS = [
    "chain_id",
    "stratum",
    "target",
    "fident",
    "qcov",
    "evalue",
    "bits",
    "qstart",
    "tstart",
    "qaln",
    "taln",
    "target_release",
    "source",
]


def select(
    rows: list[dict], queries: dict[str, dict], pool_release: dict[str, str], date_rule: bool
) -> dict[str, dict | None]:
    """Best counted template per query. `queries[name]` has `kind` ("pdb" or "afdb"), `entry` (PDB entry id, pdb only) and
    `release` (pdb only). For PDB queries the hit must come from another entry; with `date_rule` also from an entry with
    a release date strictly earlier than the query's."""
    kept = []
    for rec in rows:
        query = queries.get(rec["query"])
        if query is None:
            continue
        if query["kind"] == "pdb":
            if rec["target"] == query["entry"]:
                continue
            if date_rule and not pool_release[rec["target"]] < query["release"]:
                continue
        kept.append(rec)
    return fs.best_hits(kept, queries.keys())


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_fasta(records: list[tuple[str, str]], path: Path) -> None:
    path.write_text("".join(f">{name}\n{seq}\n" for name, seq in records), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--mmseqs", required=True)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--max-seqs", type=int, default=MAX_SEQS)
    ap.add_argument(
        "--no-date-rule", action="store_true", help="PDB queries: any other entry, no release-date condition"
    )
    ap.add_argument("--afdb-only", action="store_true", help="only the AFDB queries (the file must exist)")
    ap.add_argument(
        "--reuse-raw", action="store_true", help="reuse the mmseqs table if the query fasta is unchanged"
    )
    args = ap.parse_args(argv)
    data = Path(args.data)
    out = data / "templates"
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    date_rule = not args.no_date_rule
    tag = ("_nodate" if args.no_date_rule else "") + ("_afdb" if args.afdb_only else "")
    suffix = "_afdb" if args.afdb_only else ""

    # pool: the unreduced training chains, keyed by their PDB entry id (unique: one chain per entry)
    parsed = list(np.load(data / "parsed_train.npy", allow_pickle=True))
    pool_ids = [str(c["id"]).upper() for c in parsed]
    if len(set(pool_ids)) != len(pool_ids):
        raise ValueError("duplicate PDB entry ids in parsed_train.npy")
    pool_release = {pid: str(c["release"])[:10] for pid, c in zip(pool_ids, parsed, strict=True)}
    pool_coords = {
        pid: np.asarray(c["coords"], dtype=np.float32) for pid, c in zip(pool_ids, parsed, strict=True)
    }
    write_fasta([(pid, str(c["seq"])) for pid, c in zip(pool_ids, parsed, strict=True)], work / "pool.fasta")

    # queries: training representatives and AFDB chains; val and test only as diagnostics (not with --afdb-only)
    queries: dict[str, dict] = {}
    group_of: dict[str, str] = {}
    pdb_groups = (
        ()
        if args.afdb_only
        else (("train", "chains_train.csv"), ("val", "chains_val.csv"), ("test", "chains_test.csv"))
    )
    for group, name in pdb_groups:
        for row in read_csv_rows(data / name):
            queries[row["chain_id"]] = {
                "kind": "pdb",
                "entry": row["pdb_id"].upper(),
                "release": row["release"][:10],
                "seq": row["seq"],
            }
            group_of[row["chain_id"]] = group
    afdb_path = data / "afdb" / "chains_afdb.csv"
    if args.afdb_only and not afdb_path.exists():
        raise FileNotFoundError(f"--afdb-only needs {afdb_path}")
    if afdb_path.exists():
        for row in read_csv_rows(afdb_path):
            if row["chain_id"] in queries:
                raise ValueError(f"query id {row['chain_id']} is used twice")
            queries[row["chain_id"]] = {"kind": "afdb", "entry": None, "release": None, "seq": row["seq"]}
            group_of[row["chain_id"]] = "afdb"
    fasta_text = "".join(f">{name}\n{q['seq']}\n" for name, q in queries.items())
    query_fasta = work / f"queries{suffix}.fasta"
    raw = work / f"hits_raw{suffix}.tsv"
    reuse = (
        args.reuse_raw
        and raw.exists()
        and query_fasta.exists()
        and query_fasta.read_text(encoding="utf-8") == fasta_text
    )
    write_fasta([(name, q["seq"]) for name, q in queries.items()], query_fasta)

    if reuse:
        print(f"reusing {raw} (query fasta unchanged)", flush=True)
    else:
        tmp = work / f"tmp{suffix}"
        shutil.rmtree(tmp, ignore_errors=True)
        cmd = [
            args.mmseqs,
            "easy-search",
            str(query_fasta),
            str(work / "pool.fasta"),
            str(raw),
            str(tmp),
            "-s",
            "7.5",
            "-e",
            "10",
            "-c",
            "0.5",
            "--cov-mode",
            "2",
            "--max-seqs",
            str(args.max_seqs),
            "--threads",
            str(args.threads),
            "--format-output",
            fs.FORMAT,
        ]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    rows = fs.read_hits(raw)
    per_query = Counter(rec["query"] for rec in rows)
    capped = sum(1 for n in per_query.values() if n >= args.max_seqs)
    print(
        f"{len(queries)} queries, {len(pool_ids)} pool entries, {len(rows)} alignments; "
        f"queries that reached --max-seqs {args.max_seqs}: {capped}",
        flush=True,
    )

    train_queries = {k: v for k, v in queries.items() if group_of[k] in ("train", "afdb")}
    best_main = select(rows, train_queries, pool_release, date_rule=date_rule)
    best_rule = select(rows, train_queries, pool_release, date_rule=True)
    best_free = select(rows, train_queries, pool_release, date_rule=False)

    used = sorted({hit["target"] for hit in best_main.values() if hit})
    np.savez_compressed(out / f"coords_train_unreduced{tag}.npz", **{pid: pool_coords[pid] for pid in used})
    with open(out / f"train_hits{tag}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(OUT_COLUMNS)
        for name in train_queries:
            hit = best_main[name]
            source = "afdb" if queries[name]["kind"] == "afdb" else "pdb"
            if hit:
                writer.writerow(
                    [
                        name,
                        fs.stratum(hit["fident"]),
                        hit["target"],
                        f"{hit['fident']:.4f}",
                        f"{hit['qcov']:.4f}",
                        f"{hit['evalue']:.3g}",
                        f"{hit['bits']:.1f}",
                        hit["qstart"],
                        hit["tstart"],
                        hit["qaln"],
                        hit["taln"],
                        pool_release[hit["target"]],
                        source,
                    ]
                )
            else:
                writer.writerow([name, "novel", "", "", "", "", "", "", "", "", "", "", source])

    # strata: training queries under both rules; val and test against the unreduced pool (diagnostic) and the reduced pool
    rows_out = []
    pdb_train = [n for n in train_queries if queries[n]["kind"] == "pdb"]
    afdb_train = [n for n in train_queries if queries[n]["kind"] == "afdb"]
    sets = [
        ("train PDB, unreduced pool, date rule", pdb_train, best_rule),
        ("train PDB, unreduced pool, no date rule", pdb_train, best_free),
        ("train AFDB, unreduced pool", afdb_train, best_main),
    ]
    if not args.afdb_only:
        for group in ("val", "test"):
            names = [n for n in queries if group_of[n] == group]
            sets.append(
                (
                    f"{group}, unreduced pool (diagnostic)",
                    names,
                    select(rows, {n: queries[n] for n in names}, pool_release, True),
                )
            )
    for label, names, best in sets:
        if names:
            counts = Counter(fs.stratum(best[n]["fident"] if best[n] else None) for n in names)
            rows_out.append((label, len(names), counts))
    if not args.afdb_only:
        for label, group in (
            ("val, reduced pool (hits_val.csv)", "val"),
            ("test, reduced pool (hits_test.csv)", "test"),
        ):
            counts = Counter(r["stratum"] for r in read_csv_rows(data / f"hits_{group}.csv"))
            rows_out.append((label, sum(counts.values()), counts))

    with open(out / f"strata_templates{tag}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_set", "chains", *fs.STRATA, ">=90% share"])
        for label, total, counts in rows_out:
            writer.writerow(
                [
                    label,
                    total,
                    *[counts.get(s, 0) for s in fs.STRATA],
                    f"{counts.get('>=90%', 0) / total:.3f}",
                ]
            )
    print(f"\n{'query set':42s} {'n':>6s} " + " ".join(f"{s:>8s}" for s in fs.STRATA) + "   >=90% share")
    for label, total, counts in rows_out:
        print(
            f"{label:42s} {total:6d} "
            + " ".join(f"{counts.get(s, 0):8d}" for s in fs.STRATA)
            + f"   {counts.get('>=90%', 0) / total:.3f}"
        )
    print(f"\nunreduced pool entries used as templates: {len(used)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
