"""Non-LLM reference scores for the broken-versus-tolerated pairs.

Two groups that must never share one ranking: VARIANT_ONLY scores use only the item's own sequence (what a
language model sees); WT_INFORMED scores also use the wild type and the mutation. Every score is oriented so
that higher means more likely folded/tolerated; nothing is fitted to stability labels. torch and transformers
are imported lazily."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

AA = "ACDEFGHIKLMNPQRSTVWY"
SUB = re.compile(r"^([A-Z])(\d+)([A-Z])$")

VARIANT_ONLY = ("esm2_pll", "esmfold_plddt", "hydrophobic_moment")
WT_INFORMED = ("esm2_llr_wt", "blosum62", "kd_delta", "wt_hydrophobic", "mut_identity")
METHODS = VARIANT_ONLY + WT_INFORMED
PAIR_KINDS = ("broken", "tolerated")

ESM2_NAME = "facebook/esm2_t33_650M_UR50D"
ESMFOLD_NAME = "facebook/esmfold_v1"

# Hydrophobic moment settings: fixed by the protocol, not tuned.
MOMENT_WINDOW = 11
MOMENT_ANGLES = (100.0, 160.0)  # degrees per residue: alpha helix, beta strand

# Kyte & Doolittle 1982, J Mol Biol 157:105, hydropathy index.
KYTE_DOOLITTLE = {
    "A": 1.8,
    "R": -4.5,
    "N": -3.5,
    "D": -3.5,
    "C": 2.5,
    "Q": -3.5,
    "E": -3.5,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "L": 3.8,
    "K": -3.9,
    "M": 1.9,
    "F": 2.8,
    "P": -1.6,
    "S": -0.8,
    "T": -0.7,
    "W": -0.9,
    "Y": -1.3,
    "V": 4.2,
}
# Eisenberg, Schwarz, Komaromy & Wall 1984, J Mol Biol 179:125, normalised consensus scale.
EISENBERG = {
    "A": 0.62,
    "R": -2.53,
    "N": -0.78,
    "D": -0.90,
    "C": 0.29,
    "Q": -0.85,
    "E": -0.74,
    "G": 0.48,
    "H": -0.40,
    "I": 1.38,
    "L": 1.06,
    "K": -1.50,
    "M": 0.64,
    "F": 1.19,
    "P": 0.12,
    "S": -0.18,
    "T": -0.05,
    "W": 0.81,
    "Y": 0.26,
    "V": 1.08,
}


@dataclass(frozen=True)
class Mutation:
    wt: str
    pos: int  # 1-based, as written in the table ("L12P")
    new: str


def parse_mutation(text: str) -> Mutation:
    """Read "L12P". Anything else is an error: a silent mis-parse would shift every wild-type score."""
    m = SUB.match(str(text))
    if m is None or m[1] not in AA or m[3] not in AA:
        raise ValueError(f"not a single substitution: {text!r}")
    return Mutation(m[1], int(m[2]), m[3])


def apply_mutation(wt_seq: str, mut: Mutation) -> str:
    """The variant sequence implied by a mutation, after checking the stated wild-type residue."""
    if not 1 <= mut.pos <= len(wt_seq) or wt_seq[mut.pos - 1] != mut.wt:
        raise ValueError(f"wild-type residue {mut.wt}{mut.pos} is not in the wild-type sequence")
    return wt_seq[: mut.pos - 1] + mut.new + wt_seq[mut.pos :]


def window_moment(seq: str, angle_deg: float, window: int = MOMENT_WINDOW) -> float:
    """Mean over all sliding windows of Eisenberg's hydrophobic moment per residue,
    |sum_n H_n exp(i n angle)| / window. A sequence shorter than the window is one window."""
    h = np.array([EISENBERG[a] for a in seq], dtype=float)
    if len(h) == 0:
        raise ValueError("empty sequence")
    w = min(window, len(h))
    phase = np.deg2rad(angle_deg) * np.arange(w)
    wins = np.lib.stride_tricks.sliding_window_view(h, w)
    mu = np.hypot(wins @ np.cos(phase), wins @ np.sin(phase)) / w
    return float(mu.mean())


def hydrophobic_moment(seq: str) -> float:
    """Crude amphipathic-order score: the larger of the helix and the strand window-means."""
    return max(window_moment(seq, a) for a in MOMENT_ANGLES)


@functools.lru_cache(maxsize=1)
def _blosum62() -> Any:
    from Bio.Align import substitution_matrices

    return substitution_matrices.load("BLOSUM62")


def blosum62(mut: Mutation) -> float:
    """Substitution-matrix score of wild-type -> new residue: how conservative the exchange is."""
    return float(_blosum62()[mut.wt, mut.new])


def kd_delta(mut: Mutation) -> float:
    """Change in Kyte-Doolittle hydropathy, new minus wild type."""
    return KYTE_DOOLITTLE[mut.new] - KYTE_DOOLITTLE[mut.wt]


def wt_hydrophobic(mut: Mutation) -> float:
    """The rule "replacing a hydrophobic wild-type residue is bad": minus the wild-type hydropathy."""
    return -KYTE_DOOLITTLE[mut.wt]


def mut_identity(mut: Mutation) -> float:
    """A number that depends only on the NEW residue. Pairs share the new residue, so this ties on every
    pair and must score exactly 0.5: a built-in check that the pairing is what it claims to be."""
    return float(AA.index(mut.new))


def cheap_scores(items: pd.DataFrame) -> pd.DataFrame:
    """hydrophobic_moment for every row; the four table-lookup wild-type scores for mutated rows only."""
    out = pd.DataFrame({"item_id": items["item_id"].to_numpy()})
    out["hydrophobic_moment"] = [hydrophobic_moment(s) for s in items["seq"]]
    lookups = {
        "blosum62": blosum62,
        "kd_delta": kd_delta,
        "wt_hydrophobic": wt_hydrophobic,
        "mut_identity": mut_identity,
    }
    for name, fn in lookups.items():
        out[name] = [
            fn(parse_mutation(m)) if k in PAIR_KINDS else np.nan
            for m, k in zip(items["mutation"], items["kind"], strict=True)
        ]
    return out


def wild_types(items: pd.DataFrame) -> dict[str, str]:
    """domain -> wild-type sequence, from the kind == "wt" rows (exactly one per domain)."""
    wt = items[items["kind"] == "wt"]
    if wt["domain"].duplicated().any():
        raise ValueError("more than one wild-type row for a domain")
    missing = set(items["domain"]) - set(wt["domain"])
    if missing:
        raise ValueError(f"domains without a wild-type row: {sorted(missing)[:5]}")
    return dict(zip(wt["domain"], wt["seq"], strict=True))


def check_items(items: pd.DataFrame) -> None:
    """Stop before any GPU time is spent if the table is not what the scores assume: unique ids, only the
    20 standard residues, and every variant equal to its wild type with exactly the stated mutation."""
    if not items["item_id"].is_unique:
        raise ValueError("item_id is not unique")
    bad = [s for s in items["seq"] if not s or set(s) - set(AA)]
    if bad:
        raise ValueError(f"non-standard residues in {len(bad)} sequences, e.g. {bad[0]!r}")
    wt_of = wild_types(items)
    for dom, kind, seq, mut in zip(
        items["domain"], items["kind"], items["seq"], items["mutation"], strict=True
    ):
        if kind in PAIR_KINDS:
            if apply_mutation(wt_of[dom], parse_mutation(mut)) != seq:
                raise ValueError(f"{dom} {mut}: the variant is not the wild type plus this mutation")
        elif kind not in ("wt", "shuffled"):
            raise ValueError(f"unknown kind {kind!r}")


@dataclass(frozen=True)
class Vocab:
    """Token ids of the checkpoint, so that encoding does not depend on tokenizer side effects."""

    ids: dict[str, int]
    cls: int
    eos: int
    mask: int

    def encode(self, seq: str) -> np.ndarray:
        """<cls> residues <eos>. A letter outside the 20 is an error, never a silent <unk>."""
        if not seq or set(seq) - set(AA):
            raise ValueError(f"cannot encode {seq!r}")
        return np.array([self.cls, *[self.ids[a] for a in seq], self.eos], dtype=np.int64)


def masked_inputs(tokens: np.ndarray, mask_id: int) -> np.ndarray:
    """Row i is the full sequence with residue i hidden. Residue i sits at token i + 1 (after <cls>);
    <cls> and <eos> are never masked."""
    n = len(tokens) - 2
    out = np.tile(tokens, (n, 1))
    out[np.arange(n), np.arange(n) + 1] = mask_id
    return out


def masked_logprobs(
    model: Any, vocab: Vocab, seq: str, device: str = "cpu", batch_size: int = 128
) -> np.ndarray:
    """(L, vocabulary) array: row i is log p(token | sequence with residue i masked), normalised over the
    whole vocabulary as in the ESM-1v masked-marginal code. One mask per forward pass, so no position
    ever sees its own identity."""
    import torch

    tokens = vocab.encode(seq)
    x = torch.from_numpy(masked_inputs(tokens, vocab.mask)).to(device)
    rows = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            chunk = x[start : start + batch_size]
            logits = model(input_ids=chunk, attention_mask=torch.ones_like(chunk)).logits
            row = torch.arange(len(chunk), device=logits.device)
            at_mask = logits[row, row + start + 1]
            rows.append(torch.log_softmax(at_mask.float(), dim=-1).double().cpu())
    return torch.cat(rows).numpy()


def pll(logp: np.ndarray, vocab: Vocab, seq: str) -> float:
    """Mean per residue of log p(true residue | rest): the pseudo-log-likelihood of the sequence."""
    if logp.shape[0] != len(seq):
        raise ValueError("log-probabilities and sequence differ in length")
    true = np.array([vocab.ids[a] for a in seq])
    return float(logp[np.arange(len(seq)), true].mean())


def llr(logp_wt: np.ndarray, vocab: Vocab, wt_seq: str, mut: Mutation) -> float:
    """Masked-marginal ratio on the WILD TYPE: log p(new) - log p(wild type) at the masked position."""
    if logp_wt.shape[0] != len(wt_seq) or wt_seq[mut.pos - 1] != mut.wt:
        raise ValueError("mutation does not match the wild-type sequence")
    row = logp_wt[mut.pos - 1]
    return float(row[vocab.ids[mut.new]] - row[vocab.ids[mut.wt]])


def load_esm2(device: str) -> tuple[Any, Vocab, dict[str, Any]]:
    """ESM-2 650M in eval mode and fp32, plus what was actually loaded (commit, key mismatches)."""
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM

    tok = AutoTokenizer.from_pretrained(ESM2_NAME)
    model, info = EsmForMaskedLM.from_pretrained(
        ESM2_NAME, torch_dtype=torch.float32, output_loading_info=True
    )
    model = model.eval().to(device)
    vocab = Vocab(dict(tok.get_vocab()), tok.cls_token_id, tok.eos_token_id, tok.mask_token_id)
    if tok(AA)["input_ids"] != vocab.encode(AA).tolist():
        raise RuntimeError("manual encoding disagrees with the checkpoint tokenizer")
    meta = {
        "name": ESM2_NAME,
        "commit": getattr(model.config, "_commit_hash", None),
        "dtype": str(next(model.parameters()).dtype),
        "training_mode": model.training,
        "token_dropout": bool(model.config.token_dropout),
        "vocab_size": int(model.config.vocab_size),
        "missing_keys": sorted(info["missing_keys"]),
        "unexpected_keys": sorted(info["unexpected_keys"]),
        "softmax_over": "full vocabulary",
    }
    return model, vocab, meta


def mean_plddt(plddt: np.ndarray, atom_exists: np.ndarray) -> float:
    """ESMFold's own summary (mean_plddt in the original code): the average over the atoms that exist.
    plddt and atom_exists are (L, 37); the slots of atoms a residue does not have are ignored."""
    if plddt.shape != atom_exists.shape or plddt.ndim != 2:
        raise ValueError(f"shapes {plddt.shape} and {atom_exists.shape}")
    w = atom_exists.astype(float)
    if w.sum() <= 0:
        raise ValueError("no atoms")
    return float((plddt * w).sum() / w.sum())


def plddt_factor(raw_max: float) -> float:
    """Multiplier that puts pLDDT on 0-100, decided from the largest per-atom value of the whole run.
    Implementations differ (0-1 or 0-100), so the scale is measured, recorded, and never assumed."""
    if 0.0 < raw_max <= 1.0:
        return 100.0
    if 1.0 < raw_max <= 100.0:
        return 1.0
    raise ValueError(f"pLDDT maximum {raw_max} fits neither 0-1 nor 0-100")


def esmfold_plddt_raw(model: Any, tokenizer: Any, seq: str, device: str) -> tuple[float, float]:
    """(mean pLDDT, largest per-atom pLDDT) of one sequence folded alone, on the scale the model returns.
    One sequence per call: no padding, so a score cannot depend on what else is in the batch."""
    import torch

    enc = tokenizer([seq], return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"].to(device)
    if ids.shape != (1, len(seq)):
        raise RuntimeError(f"tokenised to {tuple(ids.shape)} for a sequence of {len(seq)}")
    with torch.inference_mode():
        out = model(ids)
    plddt = out.plddt[0].float().cpu().numpy()
    exists = out.atom37_atom_exists[0].float().cpu().numpy()
    if plddt.shape != (len(seq), 37):
        raise RuntimeError(f"unexpected pLDDT shape {plddt.shape}")
    return mean_plddt(plddt, exists), float(plddt[exists > 0].max())


def load_esmfold(device: str, cache_dir: str) -> tuple[Any, Any, dict[str, Any]]:
    """ESMFold v1 in eval mode, read from an existing cache without touching the network (and therefore
    without writing into that shared cache). Precision is left as released and recorded per module: the
    checkpoint runs its ESM-2 language model in half precision (fp16_esm) and the folding part in fp32,
    so "fp32" alone would be a wrong description."""
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    tok = AutoTokenizer.from_pretrained(ESMFOLD_NAME, cache_dir=cache_dir, local_files_only=True)
    model, info = EsmForProteinFolding.from_pretrained(
        ESMFOLD_NAME,
        cache_dir=cache_dir,
        local_files_only=True,
        torch_dtype=torch.float32,
        output_loading_info=True,
    )
    model = model.eval().to(device)
    dtypes = {
        name: sorted({str(p.dtype) for p in child.parameters()})
        for name, child in model.named_children()
        if any(True for _ in child.parameters())
    }
    meta = {
        "name": ESMFOLD_NAME,
        "commit": getattr(model.config, "_commit_hash", None),
        "cache_dir": cache_dir,
        "dtypes": dtypes,
        "training_mode": model.training,
        "fp16_esm": bool(model.config.esmfold_config.fp16_esm),
        "passes_through_trunk": int(model.config.esmfold_config.trunk.max_recycles),
        "num_recycles_argument": None,
        "missing_keys": sorted(info["missing_keys"]),
        "unexpected_keys": sorted(info["unexpected_keys"]),
        "summary": "mean over existing atoms (atom37) of per-atom pLDDT, one sequence per forward",
    }
    return model, tok, meta


def pair_outcomes(items: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    """One row per pair: 1 if the tolerated variant scores higher than the broken one, 0.5 on a tie,
    0 otherwise. scores is indexed by item_id. A missing score is an error, never a silent tie."""
    cols = ["item_id", "domain", "pair", "kind", "split", "stratum"]
    pr = items.loc[items["kind"].isin(PAIR_KINDS), cols].copy()
    pr["score"] = pr["item_id"].map(scores).astype(float)
    if pr["score"].isna().any():
        raise ValueError(f"{int(pr['score'].isna().sum())} pair items have no score")
    wide = pr.pivot(index=["domain", "pair"], columns="kind", values="score")
    if set(wide.columns) != set(PAIR_KINDS) or wide.isna().any().any():
        raise ValueError("a pair does not have exactly one broken and one tolerated item")
    b, t = wide["broken"].to_numpy(), wide["tolerated"].to_numpy()
    out = pr.groupby(["domain", "pair"])[["split", "stratum"]].first().loc[wide.index]
    out["outcome"] = np.where(t > b, 1.0, np.where(t == b, 0.5, 0.0))
    return out.reset_index()


def pair_accuracy(outcomes: pd.DataFrame) -> dict[str, float]:
    """Mean outcome (chance is 0.5), with the number of pairs and of ties."""
    o = outcomes["outcome"].to_numpy()
    return {
        "n_pairs": int(len(o)),
        "accuracy": float(o.mean()) if len(o) else float("nan"),
        "ties": int((o == 0.5).sum()),
    }


def sanity_table(
    items: pd.DataFrame, scores: pd.DataFrame, methods: tuple[str, ...] | list[str] = METHODS
) -> pd.DataFrame:
    """Pair accuracy of every method by split and stratum. A quick check of the pipeline, not a result:
    no intervals, and the dev split exists only for prompt formatting."""
    rows = []
    for method in methods:
        o = pair_outcomes(items, scores.set_index("item_id")[method])
        for split in sorted(o["split"].unique()):
            for stratum in ("all", *sorted(o["stratum"].unique())):
                sel = (o["split"] == split) & ((stratum == "all") | (o["stratum"] == stratum))
                group = "variant_only" if method in VARIANT_ONLY else "wt_informed"
                rows.append(
                    {
                        "method": method,
                        "group": group,
                        "split": split,
                        "stratum": stratum,
                        **pair_accuracy(o[sel]),
                    }
                )
    return pd.DataFrame(rows)
