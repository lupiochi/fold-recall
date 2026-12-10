"""Search the validation and test chains against the training pool with mmseqs2 and write relatedness strata.

    python scripts/p3_search.py --data <p3 folder> --mmseqs <path to mmseqs> [--threads 24]

One pool (the training chains after the 95% reduction), one rule (E <= 1e-3 and at least 50% of the query
covered, see `foldrecall.fold3_search`). Writes hits_<split>.csv and strata_<split>.csv per split; no engine
output is read."""

from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foldrecall import fold3_search as fs  # noqa: E402


def read_chains(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_fasta(chains: list[dict], path: Path) -> None:
    path.write_text("".join(f">{c['chain_id']}\n{c['seq']}\n" for c in chains), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--mmseqs", required=True)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args(argv)
    data = Path(args.data)
    work = data / "mmseqs"
    work.mkdir(exist_ok=True)
    pool = read_chains(data / "chains_train.csv")
    write_fasta(pool, work / "pool.fasta")
    for split in ("val", "test"):
        chains = read_chains(data / f"chains_{split}.csv")
        write_fasta(chains, work / f"query_{split}.fasta")
        out = work / f"hits_raw_{split}.tsv"
        cmd = [
            args.mmseqs,
            "easy-search",
            str(work / f"query_{split}.fasta"),
            str(work / "pool.fasta"),
            str(out),
            str(work / f"tmp_{split}"),
            "-s",
            "7.5",
            "-e",
            "10",
            "-c",
            "0.5",
            "--cov-mode",
            "2",
            "--max-seqs",
            "300",
            "--threads",
            str(args.threads),
            "--format-output",
            fs.FORMAT,
        ]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        best = fs.best_hits(fs.read_hits(out), [c["chain_id"] for c in chains])
        chain_stratum = {}
        with open(data / f"hits_{split}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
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
                ]
            )
            for c in chains:
                hit = best[c["chain_id"]]
                name = fs.stratum(hit["fident"] if hit else None)
                chain_stratum[c["chain_id"]] = name
                if hit:
                    writer.writerow(
                        [
                            c["chain_id"],
                            name,
                            hit["target"],
                            f"{hit['fident']:.4f}",
                            f"{hit['qcov']:.4f}",
                            f"{hit['evalue']:.3g}",
                            f"{hit['bits']:.1f}",
                            hit["qstart"],
                            hit["tstart"],
                            hit["qaln"],
                            hit["taln"],
                        ]
                    )
                else:
                    writer.writerow([c["chain_id"], name, "", "", "", "", "", "", "", "", ""])
        units = fs.unit_strata(chain_stratum, {c["chain_id"]: c["c30"] for c in chains})
        with open(data / f"strata_{split}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["chain_id", "c30", "stratum", "unit_stratum", "length"])
            for c in chains:
                writer.writerow(
                    [c["chain_id"], c["c30"], chain_stratum[c["chain_id"]], units[c["c30"]], c["length"]]
                )
        print(f"\n{split}: {len(chains)} chains, {len(units)} units (30% clusters)")
        print(f"{'stratum':8s} {'chains':>7s} {'units':>6s} {'length median':>14s} {'[min, max]':>12s}")
        for name in fs.STRATA:
            lengths = [int(c["length"]) for c in chains if chain_stratum[c["chain_id"]] == name]
            n_units = sum(1 for v in units.values() if v == name)
            if lengths:
                print(
                    f"{name:8s} {len(lengths):7d} {n_units:6d} {statistics.median(lengths):14.0f} {f'[{min(lengths)}, {max(lengths)}]':>12s}"
                )
            else:
                print(f"{name:8s} {0:7d} {n_units:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
