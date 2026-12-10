"""Part 3: the inputs of the template channel of the structure head.

Pure numpy and csv, so it is tested without a GPU or mmseqs. Entry points: `template_bins`, `template_scalars`,
`shuffled_bins` (same mask with an unrelated donor's classes, the negative control) and `load_template_table`.
Classes are the `fold3` distogram classes (N_BINS = 32, 2 to 22 A); unplaced pairs and the diagonal are -1.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import fold3
from .fold3_templates import fill_by_interpolation, thread

NO_TEMPLATE = -1
NUMERIC_COLUMNS = {
    "fident": float,
    "qcov": float,
    "evalue": float,
    "bits": float,
    "qstart": int,
    "tstart": int,
}


def template_bins(
    qlen: int, qstart: int, tstart: int, qaln: str, taln: str, tcoords: np.ndarray
) -> np.ndarray:
    """Distance classes (int16, shape (qlen, qlen)) of the query placed on the template.

    `qstart` and `tstart` are the 1-based first aligned positions and `qaln`, `taln` the aligned strings ('-' = gap), as in
    the mmseqs table. A pair gets its class from the template C-alpha distance iff both residues are placed; it is -1
    otherwise, and -1 on the diagonal."""
    placed = thread(qlen, qstart, tstart, qaln, taln, np.asarray(tcoords, dtype=float))
    out = np.full((qlen, qlen), NO_TEMPLATE, dtype=np.int16)
    idx = np.flatnonzero(np.isfinite(placed[:, 0]))
    if len(idx) == 0:
        return out
    classes = fold3.distance_bins(fold3.ca_distances(placed[idx])).astype(np.int16)
    out[np.ix_(idx, idx)] = classes
    np.fill_diagonal(out, NO_TEMPLATE)
    return out


def template_scalars(identity: float, coverage: float) -> np.ndarray:
    """The two scalar inputs of the channel: the identity of the hit and the fraction of the query it covers (both in
    [0, 1], float32, in this order)."""
    values = np.array([identity, coverage], dtype=np.float32)
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError(
            f"identity and coverage must be fractions in [0, 1], got {identity!r} and {coverage!r}"
        )
    return values


def shuffled_bins(bins: np.ndarray, donor_coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The mask of `bins` with the distance classes of a donor chain.

    The donor map is cropped at a window drawn from `rng` (tiled when shorter than the query); unresolved donor
    residues are interpolated first. The caller must pick a donor unrelated to the query."""
    bins = np.asarray(bins)
    if bins.ndim != 2 or bins.shape[0] != bins.shape[1]:
        raise ValueError("bins must be a square (qlen, qlen) array")
    qlen = bins.shape[0]
    donor = np.asarray(donor_coords, dtype=float)
    if donor.ndim != 2 or donor.shape[1] != 3 or len(donor) < 2:
        raise ValueError("donor_coords must be an (L, 3) array with at least two residues")
    if not np.isfinite(donor[:, 0]).any():
        raise ValueError("the donor has no resolved residue")
    donor = fill_by_interpolation(donor)
    if len(donor) >= qlen:
        start = int(rng.integers(0, len(donor) - qlen + 1))
        window = donor[start : start + qlen]
    else:
        window = donor[np.arange(qlen) % len(donor)]
    donor_classes = fold3.distance_bins(fold3.ca_distances(window)).astype(np.int16)
    return np.where(bins >= 0, donor_classes, NO_TEMPLATE).astype(np.int16)


def load_template_table(path: str | Path) -> dict[str, dict]:
    """The hit table (hits_<split>.csv or train_hits.csv) as {chain_id: row}. Numeric columns are converted (None when
    empty, i.e. for a chain without a counted hit); all other columns stay strings."""
    table: dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for key, convert in NUMERIC_COLUMNS.items():
                if key in row:
                    row[key] = convert(row[key]) if row[key] != "" else None
            chain = row["chain_id"]
            if chain in table:
                raise ValueError(f"duplicate chain id {chain} in {path}")
            table[chain] = row
    return table
