"""Part 4: a strict 30%-identity check between the validation/test chains and everything the part-4 arms may train on.

    python scripts/p4_strict30.py search --p3 DIR --out DIR [--threads 8]
    python scripts/p4_strict30.py table  --p3 DIR --out DIR

A chain fails when any training sequence aligns over >= 30 residues at >= 30% identity with E <= 1e-3, with no
coverage condition (unlike the part-3 strata). A unit passes only if every member does.
Writes strict30_{val,test}.csv and strict30_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

MMSEQS = "mmseqs"
FORMAT = "query,target,fident,alnlen,qcov,tcov,evalue,bits,qlen,tlen"
COLUMNS = FORMAT.split(",")
# Target names carry a source prefix. NOT "pdb|": mmseqs2 reads `pdb|ID` as a database identifier and reports only `ID`.
PDB_PREFIX = "PDBTRAIN__"
AFDB_PREFIX = "AFDB__"
MIN_ALN = 30
IDENTITY = 0.30
PART3_QCOV = 0.5
E_MAX = 1e-3


def read_chains(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for name, seq in records:
            handle.write(f">{name}\n{seq}\n")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    out, name, seq = [], None, []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    out.append((name, "".join(seq)))
                name, seq = line[1:].split()[0], []
            elif line:
                seq.append(line)
    if name is not None:
        out.append((name, "".join(seq)))
    return out


def parse_m8(lines: list[str]) -> dict[str, list[dict]]:
    hits: dict[str, list[dict]] = defaultdict(list)
    for line in lines:
        if not line.strip():
            continue
        rec = dict(zip(COLUMNS, line.rstrip("\n").split("\t"), strict=True))
        for key in ("fident", "qcov", "tcov", "evalue", "bits"):
            rec[key] = float(rec[key])
        for key in ("alnlen", "qlen", "tlen"):
            rec[key] = int(rec[key])
        hits[rec["query"]].append(rec)
    return hits


def summarize(hits: list[dict]) -> dict:
    """Per-chain summary of its hits (E <= E_MAX already applied by the search; re-applied here)."""
    kept = [h for h in hits if h["evalue"] <= E_MAX and h["alnlen"] >= MIN_ALN]
    best = max(kept, key=lambda h: (h["fident"], h["bits"]), default=None)
    cov = [h for h in kept if h["qcov"] >= PART3_QCOV]
    return {
        "max_fident_any": best["fident"] if best else 0.0,
        "n_hits_ge30": sum(1 for h in kept if h["fident"] >= IDENTITY),
        "max_fident_cov50": max((h["fident"] for h in cov), default=0.0),
        "best_target": best["target"] if best else "",
        "best_source": ("pdb" if best["target"].startswith(PDB_PREFIX) else "afdb") if best else "",
        "best_qcov": best["qcov"] if best else 0.0,
        "le30_strict": not any(h["fident"] >= IDENTITY for h in kept),
        "le30_strict_pdbonly": not any(
            h["fident"] >= IDENTITY and h["target"].startswith(PDB_PREFIX) for h in kept
        ),
        "le30_part3": not any(h["fident"] >= IDENTITY for h in cov),
        "afdb_relatives": ";".join(
            sorted(
                {
                    h["target"][len(AFDB_PREFIX) :]
                    for h in kept
                    if h["fident"] >= IDENTITY and h["target"].startswith(AFDB_PREFIX)
                }
            )
        ),
    }


def unit_flags(rows: list[dict], key: str) -> dict[str, bool]:
    """A unit (30% cluster) passes only if every member of it passes."""
    ok: dict[str, bool] = {}
    for r in rows:
        ok[r["c30"]] = ok.get(r["c30"], True) and bool(r[key])
    return ok


def search(args: argparse.Namespace) -> int:
    p3, out = Path(args.p3), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    queries = [
        (r["chain_id"], r["seq"]) for s in ("val", "test") for r in read_chains(p3 / f"chains_{s}.csv")
    ]
    targets = [(f"{PDB_PREFIX}{r['chain_id']}", r["seq"]) for r in read_chains(p3 / "chains_train.csv")]
    targets += [(f"{AFDB_PREFIX}{n}", s) for n, s in read_fasta(p3 / "afdb" / "kept.fasta")]
    write_fasta(out / "queries.fasta", queries)
    write_fasta(out / "targets.fasta", targets)
    print(f"{len(queries)} queries, {len(targets)} targets", flush=True)
    cmd = [
        args.mmseqs,
        "easy-search",
        str(out / "queries.fasta"),
        str(out / "targets.fasta"),
        str(out / "hits.m8"),
        str(out / "tmp"),
        "-s",
        "7.5",
        "-e",
        str(E_MAX),
        "--max-seqs",
        "1000",
        "--threads",
        str(args.threads),
        "--format-output",
        FORMAT,
    ]
    (out / "mmseqs_command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    return subprocess.run(cmd, check=False).returncode


def table(args: argparse.Namespace) -> int:
    p3, out = Path(args.p3), Path(args.out)
    hits = parse_m8((out / "hits.m8").read_text(encoding="utf-8").splitlines())
    summary: dict = {
        "rule": f"fident >= {IDENTITY} over >= {MIN_ALN} aligned residues, E <= {E_MAX}, any coverage",
        "part3_rule": f"same, restricted to query coverage >= {PART3_QCOV}",
    }
    afdb_hit: set[str] = set()
    for split in ("val", "test"):
        chains = read_chains(p3 / f"chains_{split}.csv")
        strata = {r["chain_id"]: r for r in read_chains(p3 / f"strata_{split}.csv")}
        rows = []
        for c in chains:
            s = summarize(hits.get(c["chain_id"], []))
            rows.append(
                {
                    "chain_id": c["chain_id"],
                    "c30": c["c30"],
                    "length": len(c["seq"]),
                    "stratum": strata[c["chain_id"]]["stratum"],
                    "unit_stratum": strata[c["chain_id"]]["unit_stratum"],
                    **s,
                }
            )
        for r in rows:
            afdb_hit.update(a for a in r["afdb_relatives"].split(";") if a)
        strict_unit = unit_flags(rows, "le30_strict")
        part3_unit = unit_flags(rows, "le30_part3")
        for r in rows:
            r["unit_le30_strict"] = strict_unit[r["c30"]]
            r["unit_le30_part3"] = part3_unit[r["c30"]]
        fields = list(rows[0])
        with open(out / f"strict30_{split}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows
            )
        cross = Counter((r["unit_stratum"], r["unit_le30_strict"]) for r in rows)
        summary[split] = {
            "n_chains": len(rows),
            "n_units": len(strict_unit),
            "chains_le30_strict": sum(r["le30_strict"] for r in rows),
            "chains_le30_strict_pdbonly": sum(r["le30_strict_pdbonly"] for r in rows),
            "chains_unit_le30_strict": sum(r["unit_le30_strict"] for r in rows),
            "chains_unit_le30_part3": sum(r["unit_le30_part3"] for r in rows),
            "units_le30_strict": sum(strict_unit.values()),
            "crosstab_unit_stratum_vs_unit_le30_strict": {
                f"{a} | strict={b}": n for (a, b), n in sorted(cross.items())
            },
            "chains_with_any_hit_ge30": sum(r["n_hits_ge30"] > 0 for r in rows),
            "best_source_of_relatives": dict(Counter(r["best_source"] for r in rows if not r["le30_strict"])),
        }
    (out / "strict30_afdb_relatives.txt").write_text("\n".join(sorted(afdb_hit)) + "\n", encoding="utf-8")
    (out / "strict30_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("search", search), ("table", table)):
        p = sub.add_parser(name)
        p.add_argument("--p3", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--mmseqs", default=MMSEQS)
        p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
