"""Protein-evidence tools for the tool arm (arm T): plm_profile(sequence) and fold_confidence(sequence).

plm_profile gives ESM-2 650M pseudo-log-likelihood per residue and the five least likely residues;
fold_confidence gives ESMFold v1 mean pLDDT and runs of low confidence, as in baselines.py, with calibration
quantiles from domains outside the benchmark. Both take the sequence alone (cache keyed by sha256(sequence);
no id, label or name). FOLDRECALL_TOOLS_LIVE=1 computes uncached sequences on the local GPU.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import pathlib
import threading
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import baselines as bl

log = logging.getLogger(__name__)

AA = "ACDEFGHIKLMNPQRSTVWY"
MIN_LENGTH, MAX_LENGTH = 20, 120
SEQUENCE_PATTERN = f"^[{AA}]{{{MIN_LENGTH},{MAX_LENGTH}}}$"

N_LOWEST = 5  # positions reported by plm_profile
PLDDT_LOW = 70.0  # per-residue pLDDT strictly below this is "low confidence"
MIN_SEGMENT = 4  # shortest run of low-confidence residues that is reported
DIGITS_LOGP = 4  # output rounding: enough to rank, few tokens for the reader
DIGITS_PLDDT = 2

CACHE_ENV = "FOLDRECALL_TOOL_CACHE"
LIVE_ENV = "FOLDRECALL_TOOLS_LIVE"
CACHE_FORMAT = "foldrecall-tool-cache/1"
CALIBRATION_GROUPS = ("folded_domains", "shuffled")
CALIBRATION_SEED = 20261208
# The only fields an entry may have: nothing that could identify an item, a domain or a label.
ENTRY_FIELDS = frozenset({"sequence", "mean_pll", "logprobs", "mean_plddt", "plddt"})
QUANTITIES = {"plm": "mean_pll", "fold": "mean_plddt"}


class ToolError(Exception):
    """An anticipated tool failure. `code` is stable for programs, the message is written for the reader
    (a language model or a person) and never contains a file path or a stack trace."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


SEQUENCE_DESCRIPTION = (
    f"Protein sequence: {MIN_LENGTH}-{MAX_LENGTH} upper-case one-letter codes of the 20 standard amino "
    f"acids ({AA}), with no spaces or other characters."
)

_CALIBRATION_TEXT = (
    "median, 10th and 90th percentile of {q} on a reference set of small protein domains (natural and "
    "designed, 30-72 residues) that are NOT part of this evaluation: folded_domains = their sequences, "
    "measured experimentally to fold stably; shuffled = the same sequences with their residues randomly "
    "reordered (same composition). n_folded and n_shuffled are the sizes of the two groups."
)

PLM_DESCRIPTION = (
    "How typical a protein sequence looks to the ESM-2 protein language model (650M parameters, "
    "facebook/esm2_t33_650M_UR50D). Each position is hidden in turn and the model predicts it from the rest "
    "of the sequence.\n"
    "Returns:\n"
    "- length: number of residues.\n"
    "- mean_pll: mean over positions of the natural-log probability the model gives to the residue actually "
    "present (pseudo-log-likelihood per residue). Always below 0; closer to 0 means the sequence looks more "
    "like the natural proteins the model was trained on. A uniform guess over 20 amino acids gives about "
    "-3.0.\n"
    f"- lowest_positions: the {N_LOWEST} positions (1-based) whose residue gets the lowest log-probability, "
    "lowest first, as {pos, residue, logprob}.\n"
    "- calibration: " + _CALIBRATION_TEXT.format(q="mean_pll") + "\n"
    f"Log-probabilities are rounded to {DIGITS_LOGP} decimals. The result depends only on the sequence: the "
    "same sequence always gives the same result."
)

FOLD_DESCRIPTION = (
    "Structure-prediction confidence for a protein sequence from ESMFold v1 (facebook/esmfold_v1), which "
    "predicts a 3D structure from the single sequence, without a multiple sequence alignment.\n"
    "Returns:\n"
    "- length: number of residues.\n"
    "- mean_plddt: ESMFold's pLDDT (predicted local distance difference test: the model's own estimate of "
    "how accurate its predicted structure is locally) averaged over all atoms, on a 0-100 scale; higher "
    "means more confident. The usual reading: above 90 very high, 70-90 confident, 50-70 low, below 50 very "
    "low.\n"
    f"- low_confidence_segments: maximal runs of at least {MIN_SEGMENT} consecutive residues whose "
    f"per-residue pLDDT (mean over the residue's atoms) is below {PLDDT_LOW:g}, as [start, end, mean pLDDT "
    "of the run], positions 1-based and inclusive; empty if there is none.\n"
    "- calibration: " + _CALIBRATION_TEXT.format(q="mean_plddt") + "\n"
    f"pLDDT values are rounded to {DIGITS_PLDDT} decimals. The result depends only on the sequence: the "
    "same sequence always gives the same result."
)


class Quantiles(BaseModel):
    model_config = ConfigDict(extra="forbid")
    median: float = Field(description="median over the group")
    q10: float = Field(description="10th percentile over the group")
    q90: float = Field(description="90th percentile over the group")


class Calibration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folded_domains: Quantiles = Field(
        description="reference domains not in this evaluation, as measured (they fold stably)"
    )
    shuffled: Quantiles = Field(description="the same domains with their residues randomly reordered")
    n_folded: int = Field(description="number of sequences in folded_domains")
    n_shuffled: int = Field(description="number of sequences in shuffled")


class LowPosition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pos: int = Field(description="1-based position")
    residue: str = Field(description="one-letter code of the residue present at that position")
    logprob: float = Field(
        description="natural-log probability ESM-2 gives that residue with the position hidden"
    )


class PlmProfile(BaseModel):
    """Output of plm_profile; the MCP output schema and the service responses are generated from it."""

    model_config = ConfigDict(extra="forbid")
    length: int = Field(description="number of residues")
    mean_pll: float = Field(
        description="mean per-residue natural-log probability of the residues present, "
        "each predicted with its own position hidden"
    )
    lowest_positions: list[LowPosition] = Field(description=f"the {N_LOWEST} lowest, lowest first")
    calibration: Calibration


class FoldConfidence(BaseModel):
    """Output of fold_confidence."""

    model_config = ConfigDict(extra="forbid")
    length: int = Field(description="number of residues")
    mean_plddt: float = Field(description="ESMFold pLDDT averaged over all atoms, 0-100")
    low_confidence_segments: list[tuple[int, int, float]] = Field(
        description=f"[start, end, mean pLDDT] of each maximal run of >= {MIN_SEGMENT} residues with "
        f"per-residue pLDDT < {PLDDT_LOW:g}, 1-based inclusive"
    )
    calibration: Calibration


def tool_specs() -> list[dict[str, Any]]:
    """Name, description and JSON schemas of both tools, for any client that is not MCP (GET /tools)."""
    seq_schema = {
        "type": "string",
        "description": SEQUENCE_DESCRIPTION,
        "pattern": SEQUENCE_PATTERN,
        "minLength": MIN_LENGTH,
        "maxLength": MAX_LENGTH,
    }
    inp = {
        "type": "object",
        "properties": {"sequence": seq_schema},
        "required": ["sequence"],
        "additionalProperties": False,
    }
    return [
        {
            "name": "plm_profile",
            "description": PLM_DESCRIPTION,
            "input_schema": inp,
            "output_schema": PlmProfile.model_json_schema(),
        },
        {
            "name": "fold_confidence",
            "description": FOLD_DESCRIPTION,
            "input_schema": inp,
            "output_schema": FoldConfidence.model_json_schema(),
        },
    ]


def cache_key(sequence: str) -> str:
    """sha256 of the sequence text: the only key the cache knows."""
    return hashlib.sha256(sequence.encode("utf-8")).hexdigest()


def validate_sequence(sequence: object) -> str:
    """The sequence itself if it is 20-120 upper-case standard residues, otherwise a ToolError that says
    what is wrong. Nothing is cleaned up silently: a tolerated typo would make two strings share a result."""
    expected = (
        f"expected {MIN_LENGTH}-{MAX_LENGTH} upper-case one-letter codes of the 20 standard amino "
        f"acids ({AA})"
    )
    if not isinstance(sequence, str):
        raise ToolError("invalid_sequence", f"invalid sequence: got {type(sequence).__name__}, {expected}")
    bad = [(i, c) for i, c in enumerate(sequence, start=1) if c not in AA]
    if bad:
        shown = ", ".join(sorted({repr(c) for _, c in bad})[:5])
        raise ToolError(
            "invalid_sequence",
            f"invalid sequence: {len(bad)} character(s) outside the 20 "
            f"standard amino acids ({shown}; first at position {bad[0][0]}); "
            f"{expected}",
        )
    if not MIN_LENGTH <= len(sequence) <= MAX_LENGTH:
        raise ToolError("invalid_sequence", f"invalid sequence: length {len(sequence)}; {expected}")
    return sequence


def lowest_positions(sequence: str, logprobs: Sequence[float], k: int = N_LOWEST) -> list[dict[str, Any]]:
    """The k positions with the lowest log-probability of the residue present, lowest first; a tie goes to
    the earlier position, so the order never depends on anything but the numbers."""
    if len(logprobs) != len(sequence):
        raise ValueError("log-probabilities and sequence differ in length")
    order = np.argsort(np.asarray(logprobs, dtype=float), kind="stable")[:k]
    return [
        {"pos": int(i) + 1, "residue": sequence[i], "logprob": round(float(logprobs[i]), DIGITS_LOGP)}
        for i in order
    ]


def low_confidence_segments(
    plddt: Sequence[float], threshold: float = PLDDT_LOW, min_length: int = MIN_SEGMENT
) -> list[list[float | int]]:
    """Maximal runs of >= min_length consecutive values strictly below threshold, as [start, end, mean],
    1-based inclusive. The test uses the unrounded values; only the reported mean is rounded."""
    out: list[list[float | int]] = []
    start = None
    values = [float(v) for v in plddt]
    for i, v in enumerate([*values, math.inf]):  # the sentinel closes a run that reaches the end
        if v < threshold and start is None:
            start = i
        elif v >= threshold and start is not None:
            if i - start >= min_length:
                out.append([start + 1, i, round(float(np.mean(values[start:i])), DIGITS_PLDDT)])
            start = None
    return out


def per_residue_plddt(plddt: np.ndarray, atom_exists: np.ndarray) -> np.ndarray:
    """(L,) mean pLDDT over the atoms each residue has. Consistent with baselines.mean_plddt, which averages
    over the same atoms for the whole chain."""
    if plddt.shape != atom_exists.shape or plddt.ndim != 2:
        raise ValueError(f"shapes {plddt.shape} and {atom_exists.shape}")
    w = atom_exists.astype(float)
    n = w.sum(axis=1)
    if (n <= 0).any():
        raise ValueError("a residue has no atoms")
    return (plddt * w).sum(axis=1) / n


def quantiles(values: Sequence[float]) -> dict[str, float]:
    """Median and 10th/90th percentiles (numpy's default linear interpolation)."""
    x = np.asarray(values, dtype=float)
    if len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("quantiles need finite values")
    q10, med, q90 = np.quantile(x, [0.1, 0.5, 0.9])
    return {"median": float(med), "q10": float(q10), "q90": float(q90)}


def calibration_from_entries(
    entries: Mapping[str, Mapping[str, Any]], calibration_set: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, Any]]:
    """{"plm": ..., "fold": ...} quantiles over the calibration keys only. Benchmark entries share the
    cache but never enter this function's selection, so the scale cannot carry a benchmark label."""
    out: dict[str, dict[str, Any]] = {}
    for tool, field in QUANTITIES.items():
        groups = {g: quantiles([entries[k][field] for k in calibration_set[g]]) for g in CALIBRATION_GROUPS}
        out[tool] = {
            **groups,
            "n_folded": len(calibration_set["folded_domains"]),
            "n_shuffled": len(calibration_set["shuffled"]),
        }
    return out


def _rounded_calibration(cal: Mapping[str, Any], digits: int) -> dict[str, Any]:
    return {
        **{g: {k: round(v, digits) for k, v in cal[g].items()} for g in CALIBRATION_GROUPS},
        "n_folded": int(cal["n_folded"]),
        "n_shuffled": int(cal["n_shuffled"]),
    }


def plm_result(sequence: str, entry: Mapping[str, Any], calibration: Mapping[str, Any]) -> dict[str, Any]:
    """plm_profile output from a cache entry and the plm calibration."""
    return {
        "length": len(sequence),
        "mean_pll": round(float(entry["mean_pll"]), DIGITS_LOGP),
        "lowest_positions": lowest_positions(sequence, entry["logprobs"]),
        "calibration": _rounded_calibration(calibration, DIGITS_LOGP),
    }


def fold_result(sequence: str, entry: Mapping[str, Any], calibration: Mapping[str, Any]) -> dict[str, Any]:
    """fold_confidence output from a cache entry and the fold calibration."""
    if len(entry["plddt"]) != len(sequence):
        raise ValueError("pLDDT and sequence differ in length")
    return {
        "length": len(sequence),
        "mean_plddt": round(float(entry["mean_plddt"]), DIGITS_PLDDT),
        "low_confidence_segments": low_confidence_segments(entry["plddt"]),
        "calibration": _rounded_calibration(calibration, DIGITS_PLDDT),
    }


def select_calibration_domains(
    domains: Any, excluded_domains: Collection[str], excluded_units: Collection[str]
) -> Any:
    """Eligible wild types (data.domain_table) whose domain AND homology unit are both outside the
    benchmark, one per distinct sequence, sorted by name. Excluding by unit as well keeps close homologues
    of a benchmark domain off the reference scale."""
    ok = domains[domains["eligible"].astype(bool)]
    keep = ~ok["domain"].isin(set(excluded_domains)) & ~ok["unit"].isin(set(excluded_units))
    out = ok[keep].sort_values("domain")
    return out[~out["seq"].duplicated()].reset_index(drop=True)


def calibration_shuffles(sequences: Sequence[str], seed: int = CALIBRATION_SEED) -> list[str]:
    """One composition-preserving shuffle per sequence (data.shuffled, as for the benchmark controls), in
    the given order, from one seeded generator: rerunning gives the same shuffles."""
    from . import data

    rng = np.random.default_rng(seed)
    return [data.shuffled(s, rng) for s in sequences]


def _finite(x: object) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def check_entry(key: str, entry: Mapping[str, Any]) -> None:
    """Refuse an entry that is not exactly {sequence, mean_pll, logprobs, mean_plddt, plddt} with the
    right lengths, scales and key. A stray field (an id, a label) is an error, not something to ignore."""
    if set(entry) != ENTRY_FIELDS:
        raise ValueError(f"entry {key[:12]}: fields {sorted(entry)}, expected {sorted(ENTRY_FIELDS)}")
    seq = entry["sequence"]
    try:
        validate_sequence(seq)
    except ToolError as e:
        raise ValueError(f"entry {key[:12]}: {e}") from None
    if cache_key(seq) != key:
        raise ValueError(f"entry {key[:12]}: key is not sha256(sequence)")
    lp, pl = entry["logprobs"], entry["plddt"]
    if not (isinstance(lp, list) and isinstance(pl, list) and len(lp) == len(pl) == len(seq)):
        raise ValueError(f"entry {key[:12]}: per-residue arrays do not match the sequence length")
    if not all(_finite(v) and v <= 0 for v in lp) or not _finite(entry["mean_pll"]):
        raise ValueError(f"entry {key[:12]}: log-probabilities must be finite and <= 0")
    if abs(float(np.mean(lp)) - entry["mean_pll"]) > 1e-9:
        raise ValueError(f"entry {key[:12]}: mean_pll is not the mean of the per-residue values")
    if not all(_finite(v) and 0 <= v <= 100 for v in [*pl, entry["mean_plddt"]]):
        raise ValueError(f"entry {key[:12]}: pLDDT must be on 0-100")


def make_cache_document(
    entries: Mapping[str, Mapping[str, Any]],
    calibration_set: Mapping[str, Sequence[str]],
    info: Mapping[str, Any],
) -> dict[str, Any]:
    """The JSON document the builder writes: entries, the calibration keys, and quantiles computed from
    those keys alone."""
    doc = {
        "format": CACHE_FORMAT,
        "info": dict(info),
        "calibration_set": {g: list(calibration_set[g]) for g in CALIBRATION_GROUPS},
        "calibration": calibration_from_entries(entries, calibration_set),
        "entries": {k: dict(v) for k, v in entries.items()},
    }
    ToolCache.from_document(doc)  # the builder never writes what the loader refuses
    return doc


class ToolCache:
    """A loaded, checked cache document."""

    def __init__(
        self,
        entries: dict[str, dict[str, Any]],
        calibration: dict[str, dict[str, Any]],
        calibration_set: dict[str, list[str]],
        info: dict[str, Any],
    ):
        self.entries, self.calibration = entries, calibration
        self.calibration_set, self.info = calibration_set, info

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> ToolCache:
        """Check everything a tool relies on; recompute the calibration from its keys and compare."""
        if doc.get("format") != CACHE_FORMAT:
            raise ValueError(f"not a tool cache of format {CACHE_FORMAT}")
        if set(doc) != {"format", "info", "calibration_set", "calibration", "entries"}:
            raise ValueError(f"unexpected top-level fields {sorted(doc)}")
        entries = doc["entries"]
        for key, entry in entries.items():
            check_entry(key, entry)
        cal_set = doc["calibration_set"]
        if set(cal_set) != set(CALIBRATION_GROUPS):
            raise ValueError("calibration_set must have exactly folded_domains and shuffled")
        for g in CALIBRATION_GROUPS:
            keys = cal_set[g]
            if not keys or len(set(keys)) != len(keys) or not set(keys) <= set(entries):
                raise ValueError(f"calibration group {g}: empty, repeated, or keys without an entry")
        if set(cal_set["folded_domains"]) & set(cal_set["shuffled"]):
            raise ValueError("a sequence is in both calibration groups")
        expect = calibration_from_entries(entries, cal_set)
        cal = doc["calibration"]
        for tool, groups in expect.items():
            for g in CALIBRATION_GROUPS:
                if any(abs(cal[tool][g][q] - v) > 1e-9 for q, v in groups[g].items()):
                    raise ValueError(f"stored {tool} calibration does not match its calibration set")
            if (cal[tool]["n_folded"], cal[tool]["n_shuffled"]) != (groups["n_folded"], groups["n_shuffled"]):
                raise ValueError(f"stored {tool} calibration counts do not match its calibration set")
        if not _finite(doc["info"].get("plddt_factor")):
            raise ValueError("info.plddt_factor is missing")
        return cls(
            dict(entries),
            {t: dict(cal[t]) for t in QUANTITIES},
            {g: list(cal_set[g]) for g in CALIBRATION_GROUPS},
            dict(doc["info"]),
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ToolCache:
        with open(path) as fh:
            return cls.from_document(json.load(fh))


def esm2_values(model: Any, vocab: bl.Vocab, sequence: str, device: str) -> tuple[float, list[float]]:
    """(mean_pll, per-position log-probabilities of the residues present) from one call of
    baselines.masked_logprobs, i.e. exactly the masked passes behind baselines.esm2_pll."""
    logp = bl.masked_logprobs(model, vocab, sequence, device)
    per = logp[np.arange(len(sequence)), [vocab.ids[a] for a in sequence]]
    mean = bl.pll(logp, vocab, sequence)
    if abs(float(per.mean()) - mean) > 1e-12:
        raise RuntimeError("per-position values do not average to the pseudo-log-likelihood")
    return mean, [float(v) for v in per]


def esmfold_values(
    model: Any, tokenizer: Any, sequence: str, device: str
) -> tuple[float, list[float], float]:
    """(mean pLDDT, per-residue pLDDT, largest per-atom pLDDT), on the scale the model returns. The forward
    pass repeats baselines.esmfold_plddt_raw line for line (one sequence, no padding) because that function
    returns the mean only; the builder's check compares the means with baselines.csv."""
    import torch

    enc = tokenizer([sequence], return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"].to(device)
    if ids.shape != (1, len(sequence)):
        raise RuntimeError(f"tokenised to {tuple(ids.shape)} for a sequence of {len(sequence)}")
    with torch.inference_mode():
        out = model(ids)
    plddt = out.plddt[0].float().cpu().numpy()
    exists = out.atom37_atom_exists[0].float().cpu().numpy()
    if plddt.shape != (len(sequence), 37):
        raise RuntimeError(f"unexpected pLDDT shape {plddt.shape}")
    per = per_residue_plddt(plddt, exists)
    return bl.mean_plddt(plddt, exists), [float(v) for v in per], float(plddt[exists > 0].max())


def make_entry(
    sequence: str,
    esm2: tuple[float, list[float]],
    fold: tuple[float, list[float], float],
    plddt_factor: float,
) -> dict[str, Any]:
    """One cache entry; pLDDT is put on 0-100 by the factor the build measured (baselines.plddt_factor)."""
    mean_pll, logprobs = esm2
    mean_raw, per_raw, _ = fold
    return {
        "sequence": sequence,
        "mean_pll": mean_pll,
        "logprobs": logprobs,
        "mean_plddt": mean_raw * plddt_factor,
        "plddt": [v * plddt_factor for v in per_raw],
    }


_lock = threading.RLock()
_state: dict[str, Any] = {"path": None, "cache": None, "live": {}, "models": None}


def default_cache_path() -> pathlib.Path | None:
    """$FOLDRECALL_TOOL_CACHE, else $FOLDRECALL_RUNS/tools_cache/tool_cache.json, else none."""
    if os.environ.get(CACHE_ENV):
        return pathlib.Path(os.environ[CACHE_ENV])
    if os.environ.get("FOLDRECALL_RUNS"):
        return pathlib.Path(os.environ["FOLDRECALL_RUNS"]) / "tools_cache" / "tool_cache.json"
    return None


def configure(cache_path: str | os.PathLike[str] | None = None) -> None:
    """Point the tools at a cache file (None: the environment default) and forget what was loaded or
    computed live, so that a server or a test starts from a known state."""
    with _lock:
        _state.update(path=None if cache_path is None else pathlib.Path(cache_path), cache=None, live={})


def get_cache() -> ToolCache:
    """The configured cache, loaded and checked once. The reason for a failure is logged on the server;
    the caller is told only that the data are unavailable."""
    with _lock:
        if _state["cache"] is None:
            path = _state["path"] or default_cache_path()
            if path is None:
                log.warning("no tool cache configured (set %s)", CACHE_ENV)
                raise ToolError(
                    "cache_unavailable", "the precomputed tool data are not available on this server"
                )
            try:
                _state["cache"] = ToolCache.load(path)
            except (OSError, ValueError, KeyError, TypeError) as e:
                log.warning("tool cache %s could not be loaded: %s", path, e)
                raise ToolError(
                    "cache_unavailable", "the precomputed tool data could not be loaded on this server"
                ) from None
        return _state["cache"]


def live_enabled() -> bool:
    return os.environ.get(LIVE_ENV) == "1"


def _gpu_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _live_models() -> tuple[Any, ...]:
    """ESM-2 and ESMFold on the GPU, loaded once, with the precision settings of run_baselines.py."""
    if _state["models"] is None:
        import torch

        cache_dir = os.environ.get("FOLDRECALL_ESMFOLD_CACHE")
        if not cache_dir:
            log.warning("live mode needs FOLDRECALL_ESMFOLD_CACHE")
            raise ToolError(
                "live_unavailable",
                "no precomputed result for this sequence, and live "
                "computation is not configured on this server",
            )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        esm, vocab, _ = bl.load_esm2("cuda")
        fold, tok, _ = bl.load_esmfold("cuda", cache_dir)
        _state["models"] = (esm, vocab, fold, tok)
    return _state["models"]


def _compute_entry(sequence: str, plddt_factor: float) -> dict[str, Any]:
    """One entry computed now, on this machine's GPU, with the builder's code."""
    esm, vocab, fold, tok = _live_models()
    return make_entry(
        sequence,
        esm2_values(esm, vocab, sequence, "cuda"),
        esmfold_values(fold, tok, sequence, "cuda"),
        plddt_factor,
    )


def _entry(sequence: str) -> tuple[dict[str, Any], ToolCache]:
    """The entry for a validated sequence: from the cache, from earlier live calls, or computed live."""
    cache = get_cache()
    key = cache_key(sequence)
    with _lock:
        entry = cache.entries.get(key)
        if entry is None:
            entry = _state["live"].get(key)
        if entry is not None:
            return entry, cache
        if not live_enabled():
            raise ToolError(
                "not_cached",
                "no precomputed result for this sequence: this server answers only "
                "for the sequences it has precomputed (live computation is off)",
            )
        if not _gpu_available():
            raise ToolError(
                "live_unavailable",
                "no precomputed result for this sequence, and live "
                "computation is not possible on this server (no GPU)",
            )
        entry = _compute_entry(sequence, float(cache.info["plddt_factor"]))
        check_entry(key, entry)
        _state["live"][key] = entry
        return entry, cache


def plm_profile(sequence: str) -> dict[str, Any]:
    """ESM-2 650M profile of one sequence (see PLM_DESCRIPTION). Depends on the sequence only."""
    seq = validate_sequence(sequence)
    entry, cache = _entry(seq)
    return plm_result(seq, entry, cache.calibration["plm"])


def fold_confidence(sequence: str) -> dict[str, Any]:
    """ESMFold v1 confidence of one sequence (see FOLD_DESCRIPTION). Depends on the sequence only."""
    seq = validate_sequence(sequence)
    entry, cache = _entry(seq)
    return fold_result(seq, entry, cache.calibration["fold"])
