"""Build the AFDB pool at 90% identity from the homology-filtered candidates of afdb/.

    python scripts/p3_afdb_big_pool.py --afdb DIR --clusters DIR/clu90_cluster.tsv --out DIR \
        --max-chains 150000 --cluster-command "<the mmseqs command that wrote --clusters>"

--afdb is the AFDB folder (kept.fasta, candidates.csv, the 50% pool, cand_coords.npz, removed_accessions.txt);
--clusters the mmseqs easy-cluster output of kept.fasta at 90%; --out gets chains_afdb.csv, coords_afdb.npz
and afdb_big_manifest.json. One chain per cluster (the representative; above --max-chains, the highest mean
pLDDT). The homology filter is not repeated: the script asserts that no removed accession is kept.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

NEW_PREFIX = "afdbB"
COLUMNS = ["chain_id", "uniprot", "length", "mean_plddt", "resolved_share", "c50", "seq"]
RESOLVED_TOL = 1e-3


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_fasta(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    name = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in out:
                    raise SystemExit(f"duplicate id in {path}: {name}")
                out[name] = ""
            elif line:
                out[name] += line
    return out


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def sha256_lines(items: list[str]) -> str:
    return hashlib.sha256(("\n".join(items) + "\n").encode("utf-8")).hexdigest()


def quantiles(values) -> dict:
    a = np.asarray(list(values), dtype=np.float64)
    return {
        "n": int(a.size),
        "min": round(float(a.min()), 4),
        "q25": round(float(np.percentile(a, 25)), 4),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(a.mean()), 4),
        "q75": round(float(np.percentile(a, 75)), 4),
        "max": round(float(a.max()), 4),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--afdb", required=True)
    p.add_argument("--clusters", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-chains", type=int, default=150_000)
    p.add_argument(
        "--cluster-command", default="", help="the mmseqs command that wrote --clusters (recorded verbatim)"
    )
    args = p.parse_args(argv)
    afdb, out = Path(args.afdb), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. candidates and the homology filter's output
    cand = {row["accession"]: row for row in read_csv(afdb / "candidates.csv")}
    kept_seq = read_fasta(afdb / "kept.fasta")
    kept = set(kept_seq)
    if not kept <= set(cand):
        raise SystemExit("kept.fasta has accessions that are not in candidates.csv")
    if any(cand[a]["seq"] != kept_seq[a] for a in kept):
        raise SystemExit("kept.fasta sequence differs from candidates.csv")
    removed = {
        line.strip() for line in (afdb / "removed_accessions.txt").read_text().splitlines() if line.strip()
    }
    removed_in_kept = len(removed & kept)
    if removed_in_kept:
        raise SystemExit(f"{removed_in_kept} removed accessions are in kept.fasta")

    # 2. 90% clusters: representative and size
    rep_of: dict[str, str] = {}
    size: Counter = Counter()
    with open(args.clusters, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rep, member = line.rstrip("\n").split("\t")
            if member in rep_of:
                raise SystemExit(f"member in two clusters: {member}")
            rep_of[member] = rep
            size[rep] += 1
    if set(rep_of) != kept:
        raise SystemExit(f"clusters cover {len(rep_of)} sequences, kept.fasta has {len(kept)}")
    reps = sorted(size)
    if not set(reps) <= kept:
        raise SystemExit("a representative is not in kept.fasta")

    # 3. selection
    plddt = {a: float(cand[a]["mean_plddt"]) for a in reps}
    if len(reps) > args.max_chains:
        chosen = sorted(sorted(reps, key=lambda a: (-plddt[a], a))[: args.max_chains])
        selection = "top mean pLDDT among the representatives (ties by accession)"
    else:
        chosen = reps
        selection = "all representatives"

    # 4. chain ids: reuse the 50% pool's id where the representative is already a chain there
    existing = {row["uniprot"]: row for row in read_csv(afdb / "chains_afdb.csv")}
    rows, reused, new_index = [], 0, 0
    for acc in chosen:
        old = existing.get(acc)
        if old is not None:
            if old["seq"] != kept_seq[acc]:
                raise SystemExit(f"{acc}: sequence differs from chains_afdb.csv")
            chain_id = old["chain_id"]
            reused += 1
        else:
            chain_id = f"{NEW_PREFIX}{new_index:06d}"
            new_index += 1
        rows.append(
            {
                "chain_id": chain_id,
                "uniprot": acc,
                "length": cand[acc]["length"],
                "mean_plddt": cand[acc]["mean_plddt"],
                "resolved_share": cand[acc]["resolved_share"],
                "c50": size[acc],
                "seq": kept_seq[acc],
            }
        )
    if len({r["chain_id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate chain ids")
    rows.sort(key=lambda r: r["chain_id"])
    chains_path = out / "chains_afdb.csv"
    with open(chains_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    # 5. C-alpha: from cand_coords.npz; the 50% pool's chains must match coords_afdb.npz exactly
    cand_coords = np.load(afdb / "cand_coords.npz")
    old_coords = np.load(afdb / "coords_afdb.npz")
    arrays: dict[str, np.ndarray] = {}
    compared = mismatched = 0
    resolved_max, resolved_bad = 0.0, 0
    for row in rows:
        ca = np.asarray(cand_coords[row["uniprot"]], dtype=np.float32)
        if ca.shape != (int(row["length"]), 3):
            raise SystemExit(f"{row['uniprot']}: C-alpha shape {ca.shape} for length {row['length']}")
        if row["chain_id"] in old_coords.files:
            compared += 1
            if not np.array_equal(old_coords[row["chain_id"]], ca, equal_nan=True):
                mismatched += 1
        share = float(np.isfinite(ca[:, 0]).mean())
        dev = abs(share - float(row["resolved_share"]))
        resolved_max = max(resolved_max, dev)
        resolved_bad += int(dev > RESOLVED_TOL)
        arrays[row["chain_id"]] = ca
    if mismatched or resolved_bad:
        raise SystemExit(
            f"coordinate checks failed: {mismatched} differ from coords_afdb.npz, {resolved_bad} resolved shares off"
        )
    np.savez(out / "coords_afdb.npz", **arrays)

    # 6. checks and manifest
    chosen_set = set(chosen)
    removed_in_chosen = len(removed & chosen_set)
    if removed_in_chosen:
        raise SystemExit(f"{removed_in_chosen} removed accessions are in the chosen pool")
    manifest = {
        "pool": "afdb_big",
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": "one chain per 90% cluster (mmseqs representative); max_chains by mean pLDDT; no removed accession",
        "commands": {
            "cluster90": args.cluster_command,
            "select": "python scripts/p3_afdb_big_pool.py " + " ".join(sys.argv[1:]),
        },
        "candidates_csv_rows": len(cand),
        "kept_fasta_sequences": len(kept),
        "removed_accessions_file": len(removed),
        "removed_in_kept": removed_in_kept,
        "removed_in_chosen": removed_in_chosen,
        "cluster90": {"sequences": len(rep_of), "clusters": len(reps), "size": quantiles(size.values())},
        "selection": {
            "rule": selection,
            "max_chains": args.max_chains,
            "chosen": len(chosen),
            "reused_chain_ids_from_afdb": reused,
            "new_chain_ids": new_index,
            "c50_column": "size of the chain's 90% cluster in this pool (the 50% pool's column keeps its own meaning)",
        },
        "chains": {
            "rows": len(rows),
            "length": quantiles(int(r["length"]) for r in rows),
            "mean_plddt": quantiles(float(r["mean_plddt"]) for r in rows),
            "resolved_share": quantiles(float(r["resolved_share"]) for r in rows),
        },
        "coords": {
            "keys": len(arrays),
            "compared_with_coords_afdb": compared,
            "mismatch_with_coords_afdb": mismatched,
            "resolved_share_max_abs_dev": round(resolved_max, 6),
            "resolved_share_failures": resolved_bad,
        },
        "accession_list_sha256": sha256_lines(chosen),
        "outputs": {
            "chains_afdb.csv": {"sha256": sha256_file(chains_path), "bytes": chains_path.stat().st_size},
            "coords_afdb.npz": {
                "sha256": sha256_file(out / "coords_afdb.npz"),
                "bytes": (out / "coords_afdb.npz").stat().st_size,
            },
        },
    }
    (out / "afdb_big_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps({k: manifest[k] for k in ("cluster90", "selection", "chains", "coords")}, indent=2),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
