"""Part 4: the training chain list of an arm that uses the 90%-identity AFDB pool.

    python scripts/p4_pool_list.py --p3 DIR --relatives strict30_afdb_relatives.txt --out DIR

Writes train_chains.txt (every PDB training chain plus every `afdb_big/chains_afdb.csv` chain whose accession is
not in --relatives) and pool_manifest.json (counts, sha256 of every input). Pass the list to `p4_train.py --chain-list`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_list(pdb_ids: list[str], afdb_rows: list[dict], excluded: set[str]) -> tuple[list[str], list[str]]:
    """(kept chain ids, excluded chain ids): PDB chains always, AFDB chains unless their accession is excluded."""
    kept = list(pdb_ids)
    dropped = []
    for r in afdb_rows:
        (dropped if r["uniprot"] in excluded else kept).append(r["chain_id"])
    return kept, dropped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--p3", required=True)
    ap.add_argument("--relatives", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    p3, out = Path(args.p3), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(p3 / "chains_train.csv", newline="", encoding="utf-8") as handle:
        pdb_ids = [r["chain_id"] for r in csv.DictReader(handle)]
    with open(p3 / "afdb_big" / "chains_afdb.csv", newline="", encoding="utf-8") as handle:
        afdb_rows = list(csv.DictReader(handle))
    excluded = {x.strip() for x in Path(args.relatives).read_text(encoding="utf-8").split() if x.strip()}
    kept, dropped = build_list(pdb_ids, afdb_rows, excluded)
    (out / "train_chains.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
    manifest = {
        "n_pdb": len(pdb_ids),
        "n_afdb_pool": len(afdb_rows),
        "n_afdb_excluded": len(dropped),
        "n_listed": len(kept),
        "excluded_accessions_in_list_file": len(excluded),
        "excluded_chain_ids": dropped,
        "inputs": {
            "chains_train.csv": sha256(p3 / "chains_train.csv"),
            "afdb_big/chains_afdb.csv": sha256(p3 / "afdb_big" / "chains_afdb.csv"),
            Path(args.relatives).name: sha256(Path(args.relatives)),
        },
        "train_chains.txt": sha256(out / "train_chains.txt"),
    }
    (out / "pool_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("excluded_chain_ids", "inputs")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
