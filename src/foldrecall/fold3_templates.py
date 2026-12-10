"""Template channel and router of the structure system (part 3). Pure numpy: no GPU or mmseqs needed.

`thread` places a query's C-alpha coordinates by an alignment to a template (NaN where unaligned);
`fill_by_interpolation` is the template-only model; `complete` takes aligned residues from the template and
the rest from the engine's model; `features` and `Router` give the six features and the router (least squares,
fitted once on validation chains).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import fold3

FEATURES = ("plddt", "identity", "coverage", "log_evalue", "length", "resolved_share")


def thread(qlen: int, qstart: int, tstart: int, qaln: str, taln: str, tcoords: np.ndarray) -> np.ndarray:
    """Query coordinates from an alignment. `qstart` and `tstart` are 1-based first aligned positions; `qaln` and `taln` are
    the aligned strings with '-' for gaps. A query residue gets the template residue it is aligned to, NaN otherwise."""
    if len(qaln) != len(taln):
        raise ValueError("the two aligned strings differ in length")
    out = np.full((qlen, 3), np.nan, dtype=float)
    qi, ti = qstart - 1, tstart - 1
    for a, b in zip(qaln, taln, strict=True):
        if a != "-" and b != "-":
            if not (0 <= qi < qlen and 0 <= ti < len(tcoords)):
                raise ValueError("the alignment runs outside the sequences")
            out[qi] = tcoords[ti]
        if a != "-":
            qi += 1
        if b != "-":
            ti += 1
    return out


def fill_by_interpolation(coords: np.ndarray) -> np.ndarray:
    """Unplaced residues (NaN) by linear interpolation between the nearest placed neighbours, and by the nearest placed
    residue beyond the ends. If nothing is placed the result is all NaN."""
    placed = np.isfinite(coords[:, 0])
    if not placed.any():
        return coords.copy()
    idx = np.arange(len(coords))
    out = coords.copy()
    for axis in range(3):
        out[:, axis] = np.interp(idx, idx[placed], coords[placed, axis])
    return out


def complete(engine: np.ndarray, placed: np.ndarray, min_core: int = 4) -> np.ndarray:
    """The template-completed model: residues placed by the template keep its coordinates; the others come from the
    engine's model after the least-squares superposition of the engine on the placed core."""
    core = np.isfinite(placed[:, 0]) & np.isfinite(engine[:, 0])
    if core.sum() < min_core:
        return engine.copy()
    rot, mu_m, mu_f = fold3.kabsch(engine[core], placed[core])
    moved = (engine - mu_m) @ rot + mu_f
    return np.where(np.isfinite(placed[:, 0])[:, None], placed, moved)


def features(
    mean_plddt: float, identity: float, coverage: float, evalue: float, length: int, resolved_share: float
) -> np.ndarray:
    """The six registered features, on the scales of the registration (pLDDT / 100, identity and coverage as fractions,
    log10 E / 100 clipped to [-1, 0], length / 256)."""
    log_e = float(np.clip(math.log10(max(evalue, 1e-300)) / 100.0, -1.0, 0.0))
    return np.array(
        [mean_plddt / 100.0, identity, coverage, log_e, length / 256.0, resolved_share], dtype=float
    )


@dataclass
class Router:
    """Ordinary least squares for d = TM(template-completed) - TM(engine) on the features, with an intercept; the template
    model is returned iff the predicted d is above 0. A constant feature is dropped (and listed)."""

    coef: np.ndarray
    intercept: float
    kept: tuple[int, ...]
    dropped: tuple[str, ...]

    @classmethod
    def fit(cls, x: np.ndarray, d: np.ndarray) -> Router:
        x, d = np.asarray(x, dtype=float), np.asarray(d, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(FEATURES) or len(x) != len(d) or len(d) < 10:
            raise ValueError("need at least 10 chains and the six features")
        varying = [j for j in range(x.shape[1]) if np.ptp(x[:, j]) > 1e-12]
        design = np.column_stack([np.ones(len(x)), x[:, varying]])
        beta, *_ = np.linalg.lstsq(design, d, rcond=None)
        coef = np.zeros(x.shape[1])
        coef[varying] = beta[1:]
        dropped = tuple(FEATURES[j] for j in range(x.shape[1]) if j not in varying)
        return cls(coef=coef, intercept=float(beta[0]), kept=tuple(varying), dropped=dropped)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float) @ self.coef + self.intercept

    def use_template(self, x: np.ndarray) -> np.ndarray:
        return self.predict(x) > 0.0


def isotonic_fit(x: Sequence[float], y: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Isotonic (non-decreasing) regression of y on x by pool-adjacent-violators; returns (knots, values) for `np.interp`."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    blocks: list[list[float]] = []  # [sum, count, x_sum]
    for xv, yv in zip(xs, ys, strict=True):
        blocks.append([yv, 1.0, xv])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            top = blocks.pop()
            blocks[-1] = [blocks[-1][0] + top[0], blocks[-1][1] + top[1], blocks[-1][2] + top[2]]
    knots = np.array([b[2] / b[1] for b in blocks])
    values = np.array([b[0] / b[1] for b in blocks])
    return knots, values


def isotonic_predict(knots: np.ndarray, values: np.ndarray, x: Sequence[float]) -> np.ndarray:
    return np.interp(np.asarray(x, dtype=float), knots, values)
