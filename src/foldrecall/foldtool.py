"""`fold_sequence`, the structure tool: one amino-acid sequence in, structure information out.

Returns C-alpha coordinates, pLDDT, a calibrated predicted TM-score, the structure source, the router's decision
and the template used. Everything that decides is deterministic and fitted on the validation chains only
(`router.json`, `calibration.json`). Not given to arm T or any matched-pair arm: it would reveal the benchmark protein.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import fold3_search as fs
from . import fold3_templates as ft
from .tools import ToolError

AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
HARD_MIN, HARD_MAX = 20, 400  # outside this the engine is not asked
CALIBRATED_MIN, CALIBRATED_MAX = (
    30,
    256,
)  # the length range of the validation chains the calibration was fitted on
PLDDT_LOW = 70.0
EXACT_IDENTITY, EXACT_COVERAGE = 0.99, 0.9
DIGITS = 3
TOOL_FORMAT = "foldrecall-fold/1"


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TemplateInfo(Model):
    target_id: str
    identity: float
    query_coverage: float
    evalue: float
    exact_pool_match: bool


class RouterInfo(Model):
    features: dict[str, float]
    d_hat: float | None
    threshold: float = 0.0
    template_used: bool
    reason: str


class EngineInfo(Model):
    id: str
    version: str


class FoldResult(Model):
    format: str = TOOL_FORMAT
    length: int
    ca: list[list[float]]
    plddt: list[float]
    mean_plddt: float
    predicted_tm: float | None = Field(
        description="isotonic map of the engine's mean pLDDT to TM-score (full-length), validation fit"
    )
    calibration: str
    source: Literal["engine", "template_completed"]
    engine: EngineInfo
    router: RouterInfo
    template: TemplateInfo | None
    warnings: list[str]
    cache_key: str


@dataclass(frozen=True)
class EngineOutput:
    ca: np.ndarray  # (L, 3)
    plddt: np.ndarray  # (L,), 0-100


class EngineAdapter(Protocol):
    id: str
    version: str

    def predict(self, sequence: str) -> EngineOutput: ...


@dataclass(frozen=True)
class TemplateCandidate:
    target_id: str
    identity: float
    query_coverage: float
    evalue: float
    qstart: int
    tstart: int
    qaln: str
    taln: str
    coords: np.ndarray  # (Lt, 3) C-alpha of the template, NaN where unresolved


class TemplateSource(Protocol):
    def lookup(self, sequence: str) -> TemplateCandidate | None: ...


class FakeEngine:
    """Deterministic stand-in for tests: a noisy helix whose coordinates and pLDDT depend only on the sequence."""

    id, version = "fake", "0"

    def predict(self, sequence: str) -> EngineOutput:
        rng = np.random.default_rng(int(hashlib.sha256(sequence.encode()).hexdigest()[:12], 16))
        t = np.arange(len(sequence))
        ca = np.stack([2.3 * np.cos(1.745 * t), 2.3 * np.sin(1.745 * t), 1.5 * t], axis=1) + rng.normal(
            0, 0.1, (len(sequence), 3)
        )
        return EngineOutput(ca=ca, plddt=np.clip(rng.normal(80, 8, len(sequence)), 0, 100))


class TableTemplates:
    """Template hits of known sequences from the search tables of `steps/p3_search.py`: `hits` maps a sequence to a
    candidate. An unknown sequence has no template (the tool then returns the engine, and says so)."""

    def __init__(self, hits: dict[str, TemplateCandidate]):
        self.hits = dict(hits)

    def lookup(self, sequence: str) -> TemplateCandidate | None:
        return self.hits.get(sequence)


class MmseqsTemplates:
    """Live template search against the training pool with the registered command (`-s 7.5 -e 10 -c 0.5 --cov-mode 2`, then
    E <= 1e-3 and 50% query coverage). `pool_fasta` and `pool_coords` (npz keyed by chain id) are those of the pool."""

    def __init__(self, mmseqs: str, pool_fasta: str | Path, pool_coords: str | Path, threads: int = 8):
        self.mmseqs, self.pool_fasta, self.threads = mmseqs, str(pool_fasta), threads
        self.coords = np.load(pool_coords)

    def command(self, query: Path, out: Path, tmp: Path) -> list[str]:
        return [
            self.mmseqs,
            "easy-search",
            str(query),
            self.pool_fasta,
            str(out),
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
            "300",
            "--threads",
            str(self.threads),
            "--format-output",
            fs.FORMAT,
        ]

    def lookup(self, sequence: str) -> TemplateCandidate | None:
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            (work / "q.fasta").write_text(f">q\n{sequence}\n")
            try:
                subprocess.run(
                    self.command(work / "q.fasta", work / "out.tsv", work / "tmp"),
                    check=True,
                    capture_output=True,
                )
            except (OSError, subprocess.CalledProcessError) as error:
                raise ToolError(
                    "template_search_unavailable", "the template search could not be run"
                ) from error
            hit = fs.best_hits(fs.read_hits(work / "out.tsv"), ["q"])["q"]
        if hit is None:
            return None
        return TemplateCandidate(
            hit["target"],
            hit["fident"],
            hit["qcov"],
            hit["evalue"],
            hit["qstart"],
            hit["tstart"],
            hit["qaln"],
            hit["taln"],
            self.coords[hit["target"]].astype(float),
        )


def list_hash(ids: Sequence[str]) -> str:
    """The hash `steps/p3_score.py` writes into router.json for the validation chain list."""
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:16]


def load_router(path: str | Path, validation_ids: Sequence[str]) -> tuple[ft.Router, dict]:
    spec = json.loads(Path(path).read_text())
    if spec["validation_list_sha256_16"] != list_hash(validation_ids):
        raise ToolError(
            "artefact_mismatch", "the router was not fitted on the validation list it is paired with"
        )
    coef = np.array(spec["coef"], dtype=float)
    kept = tuple(j for j in range(len(coef)) if spec["features"][j] not in spec["dropped"])
    return ft.Router(
        coef=coef, intercept=float(spec["intercept"]), kept=kept, dropped=tuple(spec["dropped"])
    ), spec


def load_calibrator(path: str | Path) -> tuple[np.ndarray, np.ndarray, str]:
    spec = json.loads(Path(path).read_text())
    blob = json.dumps([spec["knots"], spec["values"]]).encode()
    return (
        np.array(spec["knots"], dtype=float),
        np.array(spec["values"], dtype=float),
        hashlib.sha256(blob).hexdigest()[:12],
    )


class FoldTool:
    def __init__(
        self,
        engine: EngineAdapter,
        templates: TemplateSource | None,
        router: ft.Router,
        calibrator: tuple[np.ndarray, np.ndarray, str],
        pool_hash: str = "none",
    ):
        self.engine, self.templates, self.router = engine, templates, router
        self.knots, self.values, self.calibration = calibrator
        self.pool_hash = pool_hash
        self._cache: dict[str, FoldResult] = {}
        self.cache_hits = 0

    def key(self, sequence: str, use_templates: bool) -> str:
        spec = {
            "sequence": sequence,
            "engine": [self.engine.id, self.engine.version],
            "templates": use_templates,
            "pool": self.pool_hash,
            "router": [self.router.coef.tolist(), self.router.intercept],
            "calibration": self.calibration,
            "format": TOOL_FORMAT,
        }
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:24]

    def fold_sequence(self, sequence: str, templates: bool = True) -> FoldResult:
        sequence = sequence.strip().upper()
        if not (HARD_MIN <= len(sequence) <= HARD_MAX) or set(sequence) - AA:
            raise ToolError(
                "invalid_sequence",
                f"give one sequence of {HARD_MIN}-{HARD_MAX} standard amino acids (20 letters)",
            )
        key = self.key(sequence, templates)
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        out = self.engine.predict(sequence)
        ca, plddt = np.asarray(out.ca, dtype=float), np.asarray(out.plddt, dtype=float)
        if (
            ca.shape != (len(sequence), 3)
            or plddt.shape != (len(sequence),)
            or not (np.isfinite(ca).all() and np.isfinite(plddt).all())
        ):
            raise ToolError("engine_unavailable", "the engine returned an invalid structure")
        warnings: list[str] = []
        mean_plddt = float(plddt.mean())
        cand = self.templates.lookup(sequence) if (templates and self.templates is not None) else None
        model, source = ca, "engine"
        features = {name: 0.0 for name in ft.FEATURES}
        d_hat, template, reason = (
            None,
            None,
            "templates switched off"
            if not templates
            else "no template in the pool (E <= 1e-3, 50% coverage)",
        )
        if cand is not None:
            placed = ft.thread(len(sequence), cand.qstart, cand.tstart, cand.qaln, cand.taln, cand.coords)
            share = float(np.isfinite(placed[:, 0]).mean())
            x = ft.features(mean_plddt, cand.identity, cand.query_coverage, cand.evalue, len(sequence), share)
            features = dict(zip(ft.FEATURES, (float(v) for v in x), strict=True))
            d_hat = float(self.router.predict(x[None])[0])
            exact = cand.identity >= EXACT_IDENTITY and cand.query_coverage >= EXACT_COVERAGE
            template = TemplateInfo(
                target_id=cand.target_id,
                identity=cand.identity,
                query_coverage=cand.query_coverage,
                evalue=cand.evalue,
                exact_pool_match=exact,
            )
            if d_hat > 0.0 and share > 0.0:
                model, source, reason = (
                    ft.complete(ca, placed),
                    "template_completed",
                    "predicted gain over the engine is positive",
                )
            else:
                reason = "predicted gain over the engine is not positive; the engine's model is returned"
            if exact:
                warnings.append(
                    "exact_pool_match: the pool holds a near-identical chain, so this is recall, not prediction"
                )
        elif templates and self.templates is not None:
            warnings.append("no relative in the pool: the answer is the engine's alone")
        if not CALIBRATED_MIN <= len(sequence) <= CALIBRATED_MAX:
            warnings.append(
                f"length outside the calibrated range {CALIBRATED_MIN}-{CALIBRATED_MAX}: predicted_tm is not reported"
            )
        if mean_plddt < PLDDT_LOW:
            warnings.append(
                f"mean pLDDT {mean_plddt:.1f} is below {PLDDT_LOW:.0f}: treat the fold as uncertain"
            )
        tm = None
        if CALIBRATED_MIN <= len(sequence) <= CALIBRATED_MAX:
            tm = round(float(ft.isotonic_predict(self.knots, self.values, [mean_plddt])[0]), DIGITS)
        result = FoldResult(
            length=len(sequence),
            ca=np.round(model, DIGITS).tolist(),
            plddt=np.round(plddt, 2).tolist(),
            mean_plddt=round(mean_plddt, 2),
            predicted_tm=tm,
            calibration=self.calibration,
            source=source,
            engine=EngineInfo(id=self.engine.id, version=self.engine.version),
            router=RouterInfo(
                features=features,
                d_hat=None if d_hat is None else round(d_hat, 5),
                template_used=source == "template_completed",
                reason=reason,
            ),
            template=template,
            warnings=warnings,
            cache_key=key,
        )
        if any(not math.isfinite(v) for row in result.ca for v in row):
            raise ToolError("engine_unavailable", "a coordinate is not finite")
        self._cache[key] = result
        return result

    def as_json(self, result: FoldResult) -> dict[str, Any]:
        return result.model_dump(mode="json")
