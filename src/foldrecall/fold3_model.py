"""Part 3 (arm S): the learned head, its targets and its loss (PROTOCOL.md, part 3, arm S).

The head reads per-residue vectors (the last hidden layer of OLMo-2 at the residue tokens, or of ESM-2) and writes a
distogram over C-alpha distances (32 classes, see `fold3`) and a torsion distribution. It is the same module for every
arm; the arms differ only in what produces the per-residue vectors. Needs torch.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import fold3

MAX_REL = 32  # relative-position embedding is clipped at +-32
D_RES = 128  # width of the per-residue projection
CHANNELS = 64  # width of the pair map
DILATIONS = (1, 2, 4, 8, 1, 2)  # six residual blocks
TORSION_WEIGHT = 0.1
N_TEMPLATE_CLASSES = fold3.N_BINS + 1  # template channel: the distance classes, then "none" (index N_BINS)


class Block(nn.Module):
    """Two 3x3 dilated convolutions with a per-cell layer norm over channels (independent of padding), residual."""

    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(channels), nn.LayerNorm(channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)

    def forward(
        self, z: torch.Tensor, cell_mask: torch.Tensor
    ) -> torch.Tensor:  # z (B, C, L, L), mask (B, 1, L, L)
        y = self.norm1(z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        y = self.conv1(F.elu(y) * cell_mask)
        y = self.norm2(y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        y = self.conv2(F.elu(y) * cell_mask)
        return (z + y) * cell_mask


class StructureHead(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, D_RES)
        self.left, self.right = nn.Linear(D_RES, CHANNELS), nn.Linear(D_RES, CHANNELS)
        self.rel = nn.Embedding(2 * MAX_REL + 1, CHANNELS)
        self.blocks = nn.ModuleList(Block(CHANNELS, d) for d in DILATIONS)
        self.out = nn.Conv2d(CHANNELS, fold3.N_BINS, 1)
        self.torsion = nn.Sequential(nn.Linear(4 * D_RES, 256), nn.GELU(), nn.Linear(256, fold3.N_TORSION))
        # Template channel, created last so the modules above keep their seeded initial weights; with
        # tbins=None the head is the same function as one without the channel.
        self.tmpl = nn.Embedding(N_TEMPLATE_CLASSES, CHANNELS)  # 32 distance classes and "none"
        self.tscal = nn.Linear(2, CHANNELS)  # (identity, coverage) of the template, broadcast

    def forward(
        self,
        h: torch.Tensor,
        real_mask: torch.Tensor,
        tbins: torch.Tensor | None = None,
        tscal: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """h (B, L, d_in) and a (B, L) boolean mask of real (non-padding) positions. The mask must NEVER carry the
        resolved/unresolved pattern of the labels (the head would learn which residues are missing); unresolved residues are
        ordinary real positions here and are excluded only in the loss. Returns distogram logits
        (B, N_BINS, L, L), symmetric, and torsion logits (B, L - 3, N_TORSION).

        Template channel (optional): tbins (B, L, L) int16 with the distance class of the template for each residue pair
        (0 .. N_BINS - 1) or -1 where the template gives no information; tscal (B, 2) float (identity, coverage). A dropped
        or absent template is tbins all -1 and tscal zeros. tbins=None means no template input at all."""
        length = h.shape[1]
        x = self.proj(self.norm(h.float()))
        idx = torch.arange(length, device=h.device)
        rel = (idx[None, :] - idx[:, None]).clamp(-MAX_REL, MAX_REL) + MAX_REL
        pair = self.left(x)[:, :, None, :] + self.right(x)[:, None, :, :] + self.rel(rel)[None]
        if tbins is not None:
            if tscal is None or tscal.shape != (h.shape[0], 2):
                raise ValueError("tscal must be given with tbins, shape (B, 2)")
            if tbins.shape != (h.shape[0], length, length):
                raise ValueError(
                    f"tbins must be (B, L, L) = {(h.shape[0], length, length)}, got {tuple(tbins.shape)}"
                )
            if int(tbins.max()) >= fold3.N_BINS:
                raise ValueError("tbins classes must be -1 (none) or in 0..N_BINS-1")
            cls = torch.where(tbins < 0, torch.full_like(tbins, fold3.N_BINS), tbins).long()
            pair = (
                pair
                + self.tmpl(cls.to(h.device))
                + self.tscal(tscal.to(h.device, torch.float32))[:, None, None, :]
            )
        cell = (real_mask[:, :, None] & real_mask[:, None, :]).unsqueeze(1).to(pair.dtype)
        z = pair.permute(0, 3, 1, 2) * cell
        for block in self.blocks:
            z = block(z, cell)
        logits = self.out(z)
        logits = (logits + logits.transpose(2, 3)) / 2
        quad = torch.cat(
            [x[:, 0 : length - 3], x[:, 1 : length - 2], x[:, 2 : length - 1], x[:, 3:length]], dim=-1
        )
        return logits, self.torsion(quad)


def virtual_dihedrals_t(coords: torch.Tensor) -> torch.Tensor:
    p0, p1, p2, p3 = coords[:, :-3], coords[:, 1:-2], coords[:, 2:-1], coords[:, 3:]
    b0, b1, b2 = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = torch.cross(b0, b1, dim=-1), torch.cross(b1, b2, dim=-1)
    mid = b1 / b1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.atan2((torch.cross(n1, n2, dim=-1) * mid).sum(-1), (n1 * n2).sum(-1))


def targets(coords: torch.Tensor) -> dict[str, torch.Tensor]:
    """coords (B, L, 3), NaN where unresolved or padded. Distance classes and torsion classes with their validity."""
    resolved = torch.isfinite(coords[..., 0])
    filled = torch.where(resolved[..., None], coords, torch.zeros_like(coords))
    dist = torch.cdist(filled, filled)
    cls = torch.floor((dist - fold3.D_MIN) / fold3.BIN_WIDTH).long().clamp(0, fold3.N_BINS - 2)
    cls = torch.where(dist >= fold3.D_MAX, torch.full_like(cls, fold3.N_BINS - 1), cls)
    pair_ok = (
        resolved[:, :, None]
        & resolved[:, None, :]
        & ~torch.eye(coords.shape[1], dtype=torch.bool, device=coords.device)
    )
    angles = virtual_dihedrals_t(filled)
    tcls = (
        torch.floor((angles + math.pi) / (2 * math.pi) * fold3.N_TORSION).long().clamp(0, fold3.N_TORSION - 1)
    )
    t_ok = resolved[:, :-3] & resolved[:, 1:-2] & resolved[:, 2:-1] & resolved[:, 3:]
    return {"dist_class": cls, "pair_ok": pair_ok, "tors_class": tcls, "tors_ok": t_ok}


def structure_loss(
    logits: torch.Tensor, tors_logits: torch.Tensor, coords: torch.Tensor
) -> tuple[torch.Tensor, dict]:
    t = targets(coords)
    ce = F.cross_entropy(logits, t["dist_class"], reduction="none")  # (B, L, L)
    n_pairs = t["pair_ok"].sum().clamp_min(1)
    dist_loss = (ce * t["pair_ok"]).sum() / n_pairs
    tce = F.cross_entropy(tors_logits.transpose(1, 2), t["tors_class"], reduction="none")
    tors_loss = (tce * t["tors_ok"]).sum() / t["tors_ok"].sum().clamp_min(1)
    return dist_loss + TORSION_WEIGHT * tors_loss, {
        "distogram": float(dist_loss),
        "torsion": float(tors_loss),
    }


def load_split(folder: str | Path, split: str) -> list[dict]:
    """Chains of one split: chain_id, seq, coords (L, 3) float32 with NaN, and the CSV row."""
    folder = Path(folder)
    coords = np.load(folder / f"coords_{split}.npz")
    chains = []
    with open(folder / f"chains_{split}.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            xyz = coords[row["chain_id"]].astype(np.float32)
            if len(xyz) != len(row["seq"]):
                raise ValueError(f"{row['chain_id']}: {len(xyz)} coordinates for {len(row['seq'])} residues")
            chains.append({**row, "coords": xyz})
    return chains


def scramble_structures(chains: list[dict], seed: int) -> list[dict]:
    """The control (S0): each sequence gets the structure of ANOTHER training chain of exactly its length (a cyclic shift of
    a seeded order within the group of that length); a chain whose length is unique keeps its own, as registered."""
    rng = np.random.default_rng(seed)
    by_len: dict[int, list[int]] = {}
    for i, chain in enumerate(chains):
        by_len.setdefault(len(chain["seq"]), []).append(i)
    out = [dict(c) for c in chains]
    for members in by_len.values():
        if len(members) < 2:
            continue
        order = list(rng.permutation(members))
        for k, i in enumerate(order):
            out[i]["coords"] = chains[order[(k + 1) % len(order)]]["coords"]
    return out


def length_batches(lengths: list[int], batch_size: int, seed: int, epoch: int) -> list[list[int]]:
    """Batches of similar length: a seeded shuffle, then sorting inside blocks of 50 batches, then a shuffle of batches."""
    rng = np.random.default_rng([seed, epoch])
    order = [int(i) for i in rng.permutation(len(lengths))]
    block = batch_size * 50
    batches = []
    for start in range(0, len(order), block):
        part = sorted(order[start : start + block], key=lambda i: lengths[i])
        batches += [part[k : k + batch_size] for k in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def pad_coords(chains: list[dict], idx: list[int]) -> torch.Tensor:
    length = max(len(chains[i]["seq"]) for i in idx)
    out = np.full((len(idx), length, 3), np.nan, dtype=np.float32)
    for row, i in enumerate(idx):
        out[row, : len(chains[i]["seq"])] = chains[i]["coords"]
    return torch.from_numpy(out)
