"""The training list of the big AFDB pool: PDB chains stay, AFDB chains with a strict relative are dropped."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import p4_pool_list as pl  # noqa: E402


def test_build_list():
    rows = [
        {"chain_id": "afdb0", "uniprot": "A"},
        {"chain_id": "afdb1", "uniprot": "B"},
        {"chain_id": "afdb2", "uniprot": "C"},
    ]
    kept, dropped = pl.build_list(["train0", "train1"], rows, {"B", "Z"})
    assert kept == ["train0", "train1", "afdb0", "afdb2"] and dropped == ["afdb1"]


def test_main_writes_list_and_manifest(tmp_path):
    p3 = tmp_path / "p3"
    (p3 / "afdb_big").mkdir(parents=True)
    for path, rows in (
        (p3 / "chains_train.csv", [{"chain_id": "train0", "seq": "AAA"}]),
        (
            p3 / "afdb_big" / "chains_afdb.csv",
            [
                {"chain_id": "afdb0", "uniprot": "A", "seq": "K"},
                {"chain_id": "afdb1", "uniprot": "B", "seq": "L"},
            ],
        ),
    ):
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    rel = tmp_path / "rel.txt"
    rel.write_text("B\n", encoding="utf-8")
    assert pl.main(["--p3", str(p3), "--relatives", str(rel), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "train_chains.txt").read_text().split() == ["train0", "afdb0"]
    m = json.loads((tmp_path / "o" / "pool_manifest.json").read_text())
    assert (
        m["n_afdb_excluded"] == 1
        and m["excluded_chain_ids"] == ["afdb1"]
        and len(m["train_chains.txt"]) == 64
    )
