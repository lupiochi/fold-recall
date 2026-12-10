"""Part 2: training an open model to read a substitution, and the pieces its test needs (registered in PROTOCOL.md,
"REGISTERED, NOT RUN: part 2, arm F").

What is trained. The model sees ONE variant sequence inside arm O's plain-text yes/no question and is read out the
way arm O reads every model: s = log p(Yes) - log p(No) at the answer position. Training pairs are two single
substitutions of one domain with the SAME new amino acid, one measured to break the domain and one to leave it alone,
and the loss is the logistic loss on s(tolerated) - s(broken). The input is the variant alone, as at test, so the
model can only tell the two apart by reading the sequence.

Rules that keep the numbers honest:

  * the score is arm O's (`openmodels.yn_prompt_ids`, `answer_token_sets`): same text, same token sets. Training
    runs in bfloat16 with float32 adapters; every number that is reported is computed afterwards in float32 by the
    unchanged arm O code on the merged model (scripts/score_p2.py);
  * the pure functions below (schedule, checkpoint choice, pair accuracy, masking) import neither torch nor
    transformers, so the registered rules are tested without a GPU;
  * nothing here reads a label from a prompt file: pairs are built by scripts/build_p2_pairs.py, which writes
    sequences and which one is the tolerated variant, and nothing else.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from . import openmodels as om

MASK_CHAR = "X"                      # unknown residue
N_CONTROLS = 3                       # other residues masked, for each variant
MIN_CONTROL_DISTANCE = 3             # a control position is at least this far from the substituted one
SEED = 20261209                      # the seed of every random draw of part 2
N_SHUFFLES = 3                       # residue shuffles of each variant, for the composition control
MIN_CHANGED = 0.5                    # a shuffle differs from the variant at this share of the positions or more

# Registered hyper-parameters (PROTOCOL.md). A change here is a deviation, not a tuning step.
LORA = {"r": 32, "lora_alpha": 64, "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
TRAIN = {"pairs_per_step": 16, "learning_rate": 1e-4, "weight_decay": 0.0, "warmup_fraction": 0.05,
         "final_fraction": 0.10, "grad_clip": 1.0, "max_epochs": 4, "max_train_pairs_per_domain": 300,
         "max_val_pairs_per_domain": 100, "n_validation_units": 8}


class FinetuneError(Exception):
    """A problem with the inputs, reported as one line instead of a traceback."""


# ------------------------------------------------------------------------------------- pure functions
def lr_at(step: int, total_steps: int, base: float = TRAIN["learning_rate"],
          warmup_fraction: float = TRAIN["warmup_fraction"], final_fraction: float = TRAIN["final_fraction"]) -> float:
    """Learning rate at `step` (0-based): linear warm-up over the first `warmup_fraction` of the steps, then a cosine
    from `base` down to `final_fraction * base` at the last step."""
    if total_steps < 1 or not 0 <= step < total_steps:
        raise ValueError(f"step {step} is outside 0..{total_steps - 1}")
    warmup = max(1, int(round(warmup_fraction * total_steps)))
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup - 1)
    floor = final_fraction * base
    return floor + 0.5 * (base - floor) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def pair_accuracy(s_tolerated: Sequence[float], s_broken: Sequence[float]) -> float:
    """Share of pairs where the tolerated variant scores above the broken one, a tie counting half (the
    benchmark's pair score)."""
    if len(s_tolerated) != len(s_broken) or not len(s_tolerated):
        raise ValueError("need the same, non-zero number of tolerated and broken scores")
    total = 0.0
    for tolerated, broken in zip(s_tolerated, s_broken, strict=True):
        total += 1.0 if tolerated > broken else 0.5 if tolerated == broken else 0.0
    return total / len(s_tolerated)


def select_epoch(accuracies: Sequence[float]) -> int:
    """Index (0-based) of the epoch to keep: the highest validation accuracy, the earlier epoch on a tie."""
    if not len(accuracies) or any(not math.isfinite(a) for a in accuracies):
        raise ValueError("every epoch needs a finite validation accuracy")
    best = max(accuracies)
    return next(i for i, a in enumerate(accuracies) if a == best)


def total_steps(n_pairs: int, epochs: int, pairs_per_step: int = TRAIN["pairs_per_step"]) -> int:
    """Optimiser steps of a run: whole batches only, the short last batch of an epoch is kept."""
    return epochs * math.ceil(n_pairs / pairs_per_step)


def epoch_batches(n_pairs: int, seed: int, epoch: int,
                  pairs_per_step: int = TRAIN["pairs_per_step"]) -> Iterator[list[int]]:
    """Index batches of one epoch: a fresh permutation per (seed, epoch), so a resumed run sees the same order."""
    order = np.random.default_rng([seed, epoch]).permutation(n_pairs)
    for start in range(0, n_pairs, pairs_per_step):
        yield [int(i) for i in order[start : start + pairs_per_step]]


def control_positions(item_key: str, length: int, position: int, n: int = N_CONTROLS,
                      min_distance: int = MIN_CONTROL_DISTANCE, seed: int = SEED) -> list[int]:
    """`n` distinct 0-based positions at least `min_distance` from the substituted one, drawn by a generator keyed on
    the item (so the draw does not depend on which other items were scored). Sorted."""
    candidates = [i for i in range(length) if abs(i - position) >= min_distance]
    if len(candidates) < n:
        raise FinetuneError(f"{item_key}: only {len(candidates)} positions are {min_distance} or more from "
                            f"position {position} in a sequence of {length}")
    digest = hashlib.sha256(f"{seed}|{item_key}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    return sorted(int(i) for i in rng.choice(candidates, size=n, replace=False))


def mask_at(seq: str, positions: Sequence[int], mask: str = MASK_CHAR) -> str:
    """`seq` with each listed 0-based position replaced by the mask character."""
    if any(not 0 <= p < len(seq) for p in positions):
        raise ValueError(f"position outside a sequence of {len(seq)}")
    letters = list(seq)
    for p in positions:
        letters[p] = mask
    return "".join(letters)


def masked_variants(item_key: str, seq: str, position: int, n_controls: int = N_CONTROLS) -> dict[str, str]:
    """The masking test's inputs for one variant: 'p' (the substituted residue masked) and 'q1'..'qn' (one other residue
    masked each). `position` is 0-based."""
    out = {"p": mask_at(seq, [position])}
    for k, q in enumerate(control_positions(item_key, len(seq), position, n_controls), start=1):
        out[f"q{k}"] = mask_at(seq, [q])
    return out


def shuffled_variants(item_key: str, seq: str, n: int = N_SHUFFLES, seed: int = SEED,
                      min_changed: float = MIN_CHANGED) -> dict[str, str]:
    """The composition control's inputs for one variant: `n` residue shuffles 's1'..'sn' of the whole sequence, drawn by a
    generator keyed on the item (so the draw does not depend on which other items are scored). Each is a permutation
    of the variant's residues that differs from it at `min_changed` of the positions or more (the rule of
    `data.shuffled`, which made arm O's wild-type shuffles), and no two of a variant's shuffles are the same."""
    digest = hashlib.sha256(f"{seed}|shuffle|{item_key}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    out: dict[str, str] = {}
    for k in range(1, n + 1):
        for _ in range(1000):
            candidate = "".join(rng.permutation(list(seq)))
            changed = sum(a != b for a, b in zip(candidate, seq, strict=True)) / len(seq)
            if changed >= min_changed and candidate not in out.values():
                out[f"s{k}"] = candidate
                break
        else:
            raise FinetuneError(f"{item_key}: could not draw {n} distinct shuffles that differ from the variant at "
                                f"{min_changed:.0%} of the positions")
    return out


def masking_effect(s_p: float, s_controls: Sequence[float]) -> float:
    """D = score with the substituted residue masked minus the mean score with other residues masked."""
    if not len(s_controls):
        raise ValueError("need at least one control score")
    return float(s_p) - float(np.mean(s_controls))


def kmers(seq: str, k: int) -> set[str]:
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def shared_windows(sequences: Sequence[str], reference: Sequence[str], k: int = 12) -> int:
    """How many of `sequences` share a window of k residues with any of `reference`."""
    held = set().union(*(kmers(s, k) for s in reference)) if len(reference) else set()
    return sum(1 for s in sequences if kmers(s, k) & held)


# ----------------------------------------------------------------------------------- torch-dependent
def score_rows(model: Any, rows: Sequence[Sequence[int]], pad_id: int, yes_ids: Sequence[int],
               no_ids: Sequence[int]) -> Any:
    """Differentiable yes/no scores, one per row: log p(Yes set) - log p(No set) at the last real token.

    The same quantity as `openmodels.yes_no_from_logprobs`, but computed with gradients; right padding, so the last
    real token of a row sits at len(row) - 1 whatever the padding."""
    import torch

    length = max(len(r) for r in rows)
    ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), length), dtype=torch.long)
    for b, row in enumerate(rows):
        ids[b, : len(row)] = torch.tensor(list(row), dtype=torch.long)
        mask[b, : len(row)] = 1
    device = next(model.parameters()).device
    logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
    last = torch.tensor([len(r) - 1 for r in rows], device=logits.device)
    at_last = logits[torch.arange(len(rows), device=logits.device), last].float()
    logp = torch.log_softmax(at_last, dim=-1)
    return torch.logsumexp(logp[:, list(yes_ids)], dim=-1) - torch.logsumexp(logp[:, list(no_ids)], dim=-1)


def pair_loss(s_tolerated: Any, s_broken: Any) -> Any:
    """Mean logistic loss -log sigmoid(s_tolerated - s_broken)."""
    import torch

    return -torch.nn.functional.logsigmoid(s_tolerated - s_broken).mean()


def prompt_rows(tokenizer: Any, seqs: Sequence[str]) -> list[list[int]]:
    """Token ids of arm O's plain-text question for each sequence (BOS, then the text)."""
    return [om.yn_prompt_ids(tokenizer, seq, "plain") for seq in seqs]


def read_masked_items(path: str) -> list[tuple[str, str]]:
    """(item_id, seq) of a masked-variant file: the public columns, letters of the 20 residues plus the mask
    character. `openmodels.read_public_items` refuses the mask on purpose; this reader allows exactly that letter."""
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if sorted(reader.fieldnames or ()) != sorted(om.PUBLIC_COLUMNS):
            raise FinetuneError(f"{path}: columns {reader.fieldnames}, expected exactly {list(om.PUBLIC_COLUMNS)}")
        rows = list(reader)
    items, seen = [], set()
    for number, row in enumerate(rows, start=2):
        item_id, seq = row["item_id"], row["seq"]
        if not item_id or item_id in seen:
            raise FinetuneError(f"{path} line {number}: item_id {item_id!r} is empty or repeated")
        if not seq or set(seq) - om.AA20 - {MASK_CHAR} or row["length"] != str(len(seq)):
            raise FinetuneError(f"{path} line {number}: bad sequence or length")
        seen.add(item_id)
        items.append((item_id, seq))
    if not items:
        raise FinetuneError(f"{path} has no items")
    return items
