"""Part 3: the structure system for one chain (engine, template channel, template-completed model, router features).

Pure numpy. `chain_models` builds the three candidate models of a chain from the engine's C-alpha trace and its best counted
hit; `score_models` scores them against the true trace. The router and the tables live in `steps/p3_score.py`.
"""

from __future__ import annotations

import numpy as np

from . import fold3
from . import fold3_templates as ft


def chain_models(engine: np.ndarray, hit: dict | None, template_coords: np.ndarray | None) -> dict:
    """{"engine": ..., "template": template-only model or None, "completed": template-completed model, "placed": share}.

    `hit` carries qstart, tstart, qaln, taln (1-based starts, aligned strings with '-' gaps). With no hit the template-only
    model is None and the completed model IS the engine model (the system equals the engine by construction)."""
    n = len(engine)
    if hit is None or template_coords is None:
        return {"engine": engine, "template": None, "completed": engine.copy(), "placed_share": 0.0}
    placed = ft.thread(n, int(hit["qstart"]), int(hit["tstart"]), hit["qaln"], hit["taln"], template_coords)
    share = float(np.isfinite(placed[:, 0]).mean())
    return {
        "engine": engine,
        "template": ft.fill_by_interpolation(placed) if share > 0 else None,
        "completed": ft.complete(engine, placed),
        "placed_share": share,
    }


def score_models(models: dict, true: np.ndarray) -> dict:
    """TM-score (full-length and resolved normalisation) and lDDT-CA of every model; a missing template model scores 0."""
    out = {}
    for name in ("engine", "template", "completed"):
        m = models[name]
        if m is None:
            out[f"tm_full_{name}"] = out[f"tm_res_{name}"] = out[f"lddt_{name}"] = 0.0
            continue
        out[f"tm_full_{name}"] = fold3.tm_score(m, true, norm="full")
        out[f"tm_res_{name}"] = fold3.tm_score(m, true, norm="resolved")
        out[f"lddt_{name}"] = fold3.lddt_ca(m, true)
    return out


def router_features(mean_plddt: float, hit: dict, length: int, placed_share: float) -> np.ndarray:
    return ft.features(
        mean_plddt, float(hit["fident"]), float(hit["qcov"]), float(hit["evalue"]), length, placed_share
    )
