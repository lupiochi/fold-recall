"""Part 3: relatedness strata and template hits from an mmseqs2 search against the training chains.

A hit counts as a relative iff E <= 1e-3 and it covers at least 50% of the query. Pure python, so it is
tested on small tables without mmseqs.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

FORMAT = "query,target,fident,alnlen,qstart,qend,tstart,tend,evalue,bits,qlen,tlen,qaln,taln"
COLUMNS = FORMAT.split(",")
E_MAX = 1e-3
MIN_QCOV = 0.5
STRATA = ("novel", "<30%", "30-50%", "50-90%", ">=90%")


def stratum(identity: float | None) -> str:
    """Stratum of a chain from the identity of its best counted hit (None = no counted hit)."""
    if identity is None:
        return "novel"
    if identity < 0.30:
        return "<30%"
    if identity < 0.50:
        return "30-50%"
    if identity < 0.90:
        return "50-90%"
    return ">=90%"


def read_hits(path: str | Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for line in csv.reader(handle, delimiter="\t"):
            rec = dict(zip(COLUMNS, line, strict=True))
            for key in ("alnlen", "qstart", "qend", "tstart", "tend", "qlen", "tlen"):
                rec[key] = int(rec[key])
            for key in ("fident", "evalue", "bits"):
                rec[key] = float(rec[key])
            rec["qcov"] = (rec["qend"] - rec["qstart"] + 1) / rec["qlen"]
            rows.append(rec)
    return rows


def best_hits(rows: Iterable[dict], queries: Iterable[str]) -> dict[str, dict | None]:
    """For every query the counted hit with the highest bit score (ties: the smaller target id), or None."""
    best: dict[str, dict | None] = {q: None for q in queries}
    for rec in rows:
        if rec["evalue"] > E_MAX or rec["qcov"] < MIN_QCOV or rec["query"] not in best:
            continue
        cur = best[rec["query"]]
        if cur is None or (rec["bits"], cur["target"]) > (cur["bits"], rec["target"]):
            best[rec["query"]] = rec
    return best


def unit_strata(chain_stratum: dict[str, str], chain_unit: dict[str, int | str]) -> dict[int | str, str]:
    """The stratum of a 30% cluster is that of its MOST related member."""
    order = {name: i for i, name in enumerate(STRATA)}
    out: dict[int | str, str] = {}
    for chain, name in chain_stratum.items():
        unit = chain_unit[chain]
        if unit not in out or order[name] > order[out[unit]]:
            out[unit] = name
    return out
