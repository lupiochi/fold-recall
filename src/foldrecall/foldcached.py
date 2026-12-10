"""Precomputed adapters: `foldtool.FoldTool` evaluated on the real validation and test chains.

`PrecomputedEngine` reads ESMFold v1 C-alpha and pLDDT from `esmfold_<split>.npz`; `PrecomputedTemplates` reads
the best counted hit of `hits_<split>.csv` (E <= 1e-3, 50% query coverage) and the template C-alpha from
`coords_train.npz`. A sequence that is not a chain of the split is refused (`engine_unavailable`). No GPU, no mmseqs.
"""

from __future__ import annotations

import csv
import threading
from pathlib import Path

import numpy as np

from .foldtool import EngineOutput, TemplateCandidate
from .tools import ToolError


def read_chains(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sequence_to_chain(chains: list[dict[str, str]]) -> dict[str, str]:
    """First chain id for each sequence. Two chains with one sequence are the same query for the tool."""
    out: dict[str, str] = {}
    for row in chains:
        out.setdefault(row["seq"].strip().upper(), row["chain_id"])
    return out


class PrecomputedEngine:
    """EngineAdapter over the ESMFold tables of one split."""

    id = "esmfold_v1_precomputed"

    def __init__(
        self,
        chains_csv: str | Path,
        esmfold_npz: str | Path,
        version: str = "facebook/esmfold_v1, as released",
    ):
        self.version = version
        self._chain = sequence_to_chain(read_chains(chains_csv))
        self._npz = np.load(esmfold_npz)
        self._lock = threading.Lock()  # an open npz is one shared file handle: one reader at a time

    def predict(self, sequence: str) -> EngineOutput:
        cid = self._chain.get(sequence)
        if cid is None or f"ca_{cid}" not in self._npz:
            raise ToolError(
                "engine_unavailable",
                "no precomputed ESMFold model for this sequence (not a chain of this split)",
            )
        with self._lock:
            ca, plddt = self._npz[f"ca_{cid}"], self._npz[f"plddt_{cid}"]
        return EngineOutput(ca=ca.astype(float), plddt=plddt.astype(float))


class PrecomputedTemplates:
    """TemplateSource over the counted hits of one split, with the template coordinates of the training pool."""

    def __init__(self, chains_csv: str | Path, hits_csv: str | Path, train_coords_npz: str | Path):
        self._chain = sequence_to_chain(read_chains(chains_csv))
        self._hits: dict[str, dict[str, str]] = {}
        with open(hits_csv, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["target"]:
                    self._hits[row["chain_id"]] = row
        self._coords = np.load(train_coords_npz)
        self._lock = threading.Lock()

    def lookup(self, sequence: str) -> TemplateCandidate | None:
        cid = self._chain.get(sequence)
        hit = self._hits.get(cid) if cid is not None else None
        if hit is None:
            return None
        target = hit["target"]
        with self._lock:
            coords = self._coords[target]
        return TemplateCandidate(
            target_id=target,
            identity=float(hit["fident"]),
            query_coverage=float(hit["qcov"]),
            evalue=float(hit["evalue"]),
            qstart=int(hit["qstart"]),
            tstart=int(hit["tstart"]),
            qaln=hit["qaln"],
            taln=hit["taln"],
            coords=coords.astype(float),
        )
