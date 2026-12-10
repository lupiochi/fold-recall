"""Trainable folders and the data plumbing shared by steps/p3_train.py and steps/p3_predict.py.

`ESM2Encoder` (frozen esm2_t33_650M, features cached per chain) and `OlmoEncoder` (OLMo-2-1124-7B with LoRA)
feed `fold3_model.StructureHead`. OLMo is causal, so `read_twice` takes the states of a second copy of the
residue block, which have seen the whole sequence. `TemplateSource` builds the template channel from the hit
tables."""

from __future__ import annotations

import csv
import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from . import finetune as ft
from . import fold3_model as fm

ESM_ID = "facebook/esm2_t33_650M_UR50D"
OLMO_ID = "allenai/OLMo-2-1124-7B"
AA20 = "ACDEFGHIKLMNPQRSTVWY"
PREFIX = "Protein sequence:"
AGAIN = "\nAgain:"
MAX_EVALUE = 1e-3  # a hit is a relative iff E <= 1e-3 and it covers at least half of the query
MIN_COVERAGE = 0.5
DONOR_LENGTH_SHARE = 0.2  # a shuffled-template donor is within 20% of the query length when possible


class FeatureError(Exception):
    """A problem with the inputs or the tokenizer, reported in one line."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_sha256(paths: Sequence[str | Path]) -> str:
    """One hash over the source files that define a run (order fixed by the caller)."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).name.encode())
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def check_sequence(seq: str) -> str:
    if not isinstance(seq, str) or not seq or set(seq) - set(AA20):
        raise FeatureError(
            f"a sequence must be a non-empty string of the 20 amino-acid letters, got {seq[:20]!r}"
        )
    return seq


def _bos(tokenizer: Any) -> list[int]:
    return [] if getattr(tokenizer, "bos_token_id", None) is None else [int(tokenizer.bos_token_id)]


def _pad_id(tokenizer: Any) -> int:
    for value in (getattr(tokenizer, "pad_token_id", None), getattr(tokenizer, "eos_token_id", None)):
        if value is not None:
            return int(value)
    return 0


def _encode(tokenizer: Any, text: str) -> list[int]:
    return [int(i) for i in tokenizer(text, add_special_tokens=False)["input_ids"]]


def residue_token_ids(tokenizer: Any) -> dict[str, int]:
    """One token per residue letter, with the leading space the prompt uses (" A"). Asserted: a letter that is two
    tokens, or a token that does not decode back to its text, stops the run."""
    out = {}
    for letter in AA20:
        text = " " + letter
        ids = _encode(tokenizer, text)
        if len(ids) != 1:
            raise FeatureError(
                f"{text!r} is {len(ids)} tokens; the prompt needs exactly one token per residue"
            )
        if tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise FeatureError(f"the token of {text!r} does not decode back to {text!r}")
        out[letter] = ids[0]
    return out


def olmo_text(seq: str, read_twice: bool) -> str:
    """The prompt as text (for the tokenizer check and for the record)."""
    text = PREFIX + "".join(" " + a for a in seq)
    if read_twice:
        text += AGAIN + "".join(" " + a for a in seq)
    return text


def olmo_row(
    tokenizer: Any, letter_ids: Mapping[str, int], seq: str, read_twice: bool
) -> tuple[list[int], list[int]]:
    """Token ids of one prompt and the positions of the residue tokens whose states are the features.
    Built segment by segment (prefix, residues, again, residues), so every residue token is known by position."""
    ids = _bos(tokenizer) + _encode(tokenizer, PREFIX)
    first = []
    for letter in seq:
        first.append(len(ids))
        ids.append(letter_ids[letter])
    if not read_twice:
        return ids, first
    ids += _encode(tokenizer, AGAIN)
    second = []
    for letter in seq:
        second.append(len(ids))
        ids.append(letter_ids[letter])
    return ids, second


def verify_olmo_tokenizer(
    tokenizer: Any, seqs: Sequence[str] = ("ACDEFGHIKLMNPQRSTVWY", "MKTAYIAKQR")
) -> dict:
    """The check of the build: one token per residue letter, and the segment-built ids equal the tokenisation of the
    whole prompt text (no merge across a boundary). Raises FeatureError; returns a short report."""
    letter_ids = residue_token_ids(tokenizer)
    checked = 0
    for seq in seqs:
        for twice in (False, True):
            ids, positions = olmo_row(tokenizer, letter_ids, seq, twice)
            whole = _bos(tokenizer) + _encode(tokenizer, olmo_text(seq, twice))
            if whole != ids:
                raise FeatureError(
                    "the tokenisation of the whole prompt differs from the residue-by-residue ids"
                )
            if [ids[p] for p in positions] != [letter_ids[a] for a in seq]:
                raise FeatureError("feature positions do not point at the residue tokens")
            checked += 1
    return {
        "letters_one_token_each": True,
        "prompts_checked": checked,
        "tokenizer_class": type(tokenizer).__name__,
    }


def length_token_batches(items: Sequence[tuple[str, str]], max_tokens: int) -> list[list[tuple[str, str]]]:
    """Batches of (chain_id, seq), sorted by length, whose padded size (count x longest) stays within max_tokens."""
    batches: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    for item in sorted(items, key=lambda it: len(it[1])):
        longest = len(item[1])
        if current and (len(current) + 1) * longest > max_tokens:
            batches.append(current)
            current = []
        current.append(item)
    if current:
        batches.append(current)
    return batches


def _pad_states(states: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    length = max(s.shape[0] for s in states)
    dim = states[0].shape[1]
    out = torch.zeros(len(states), length, dim, dtype=torch.float32)
    real = torch.zeros(len(states), length, dtype=torch.bool)
    for row, s in enumerate(states):
        out[row, : s.shape[0]] = s.float().cpu()
        real[row, : s.shape[0]] = True
    return out, real


class FrozenFeatures:
    """Per-chain frozen features (ESM-2) served as padded batches. Real positions only; no gradient."""

    def __init__(self, features: Mapping[str, np.ndarray], seqs: Mapping[str, str]):
        self.features = features
        self.seqs = seqs

    def batch(
        self, chain_ids: Sequence[str], device: str | torch.device = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        states = []
        for cid in chain_ids:
            f = self.features[cid]
            if f.shape[0] != len(self.seqs[cid]):
                raise FeatureError(f"{cid}: {f.shape[0]} feature rows for {len(self.seqs[cid])} residues")
            states.append(torch.from_numpy(np.asarray(f, dtype=np.float32)))
        h, real = _pad_states(states)
        return h.to(device), real.to(device)


class ESM2Encoder:
    """Frozen ESM-2: last hidden state of the residue positions (special tokens removed, length asserted)."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str = "cpu",
        cache_dir: str | Path | None = None,
        max_tokens: int = 8192,
    ):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.max_tokens = max_tokens
        self.letter_ids = {a: _encode(tokenizer, a)[0] for a in AA20}
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.eval()

    @classmethod
    def load(
        cls, model_id: str = ESM_ID, device: str = "cuda", cache_dir: str | Path | None = None
    ) -> ESM2Encoder:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
        return cls(model, tokenizer, device, cache_dir)

    def _path(self, chain_id: str, seq: str) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha1(seq.encode()).hexdigest()[:12]
        return self.cache_dir / f"{chain_id}_{key}.npy"

    def features(self, items: Sequence[tuple[str, str]]) -> dict[str, np.ndarray]:
        """chain_id -> (L, d) float16 features, from the cache when present, otherwise computed and cached."""
        out: dict[str, np.ndarray] = {}
        todo = []
        for cid, seq in items:
            check_sequence(seq)
            path = self._path(cid, seq)
            if path is not None and path.exists():
                out[cid] = np.load(path)
            else:
                todo.append((cid, seq))
        for batch in length_token_batches(todo, self.max_tokens):
            for (cid, seq), feat in zip(batch, self._run([s for _, s in batch]), strict=True):
                out[cid] = feat
                path = self._path(cid, seq)
                if path is not None:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_name(
                        f"{path.stem}.{os.getpid()}.tmp.npy"
                    )  # unique per process: two jobs may share the cache
                    np.save(tmp, feat)
                    os.replace(tmp, path)
        return out

    def _run(self, seqs: Sequence[str]) -> list[np.ndarray]:
        enc = self.tokenizer(list(seqs), return_tensors="pt", padding=True, add_special_tokens=True)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        with torch.no_grad():
            hidden = self.model(
                input_ids=ids.to(self.device), attention_mask=mask.to(self.device)
            ).last_hidden_state
        feats = []
        for row, seq in enumerate(seqs):
            n = len(seq)
            if int(mask[row].sum()) != n + 2:
                raise FeatureError(
                    f"ESM-2 gave {int(mask[row].sum())} tokens for {n} residues (expected {n} + 2 special)"
                )
            if ids[row, 1 : 1 + n].tolist() != [self.letter_ids[a] for a in seq]:
                raise FeatureError(
                    "ESM-2 residue tokens do not match the residues (one token per letter is asserted)"
                )
            feats.append(hidden[row, 1 : 1 + n].float().cpu().numpy().astype(np.float16))
        return feats


def olmo_states(
    model: Any,
    tokenizer: Any,
    letter_ids: Mapping[str, int],
    seqs: Sequence[str],
    read_twice: bool,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Last hidden state at the residue tokens for a batch of sequences (right padding, causal attention).
    Returns (h (B, L, d) float, real (B, L) bool). Gradients flow when the model is in training mode."""
    rows, positions = [], []
    for seq in seqs:
        ids, pos = olmo_row(tokenizer, letter_ids, check_sequence(seq), read_twice)
        rows.append(ids)
        positions.append(pos)
    width = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), width), _pad_id(tokenizer), dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for b, ids in enumerate(rows):
        input_ids[b, : len(ids)] = torch.tensor(ids)
        attention[b, : len(ids)] = 1
    out = model(input_ids=input_ids.to(device), attention_mask=attention.to(device)).last_hidden_state
    length = max(len(p) for p in positions)
    index = torch.zeros((len(rows), length), dtype=torch.long)
    real = torch.zeros((len(rows), length), dtype=torch.bool)
    for b, pos in enumerate(positions):
        index[b, : len(pos)] = torch.tensor(pos)
        real[b, : len(pos)] = True
    index = index.to(out.device)
    h = out.gather(1, index[..., None].expand(-1, -1, out.shape[-1]))
    return h, real.to(out.device)


def weights_fingerprint(model: nn.Module) -> str:
    """A hash of the first values of every parameter in name order: identifies the base weights of a run, so that a
    random-initialised base can be checked at prediction time without saving 14 GB."""
    digest = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
        digest.update(name.encode())
        digest.update(param.detach().float().flatten()[:4096].cpu().numpy().tobytes())
    return digest.hexdigest()


class BridgeProjector(nn.Module):
    """The pLM-to-LLM bridge: LayerNorm, Linear (d_plm to d_llm), GELU, Linear (d_llm to d_llm), a
    parameter-free LayerNorm and a learned scalar that starts at the RMS of the LLM's input embeddings, so that a bridge
    vector begins at the scale of an ordinary token embedding (a vector of the wrong scale is the usual way a bridge
    damages a pretrained LLM at step 0)."""

    def __init__(self, d_in: int, d_out: int, scale: float = 1.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in), nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out)
        )
        self.out_norm = nn.LayerNorm(d_out, elementwise_affine=False)
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.net(x)) * self.scale


def embedding_rms(model: Any) -> float:
    """Root mean square of the input-embedding matrix of an LLM (the scale a bridge vector starts at)."""
    return float(model.get_input_embeddings().weight.detach().float().pow(2).mean().sqrt())


def olmo_row_both(
    tokenizer: Any, letter_ids: Mapping[str, int], seq: str, read_twice: bool
) -> tuple[list[int], list[int], list[int]]:
    """`olmo_row` plus the positions of the FIRST copy of the residues: (ids, first positions, feature positions).
    Read once, the two position lists are the same list."""
    ids, last = olmo_row(tokenizer, letter_ids, seq, read_twice)
    if not read_twice:
        return ids, last, last
    start = len(_bos(tokenizer)) + len(_encode(tokenizer, PREFIX))
    return ids, [start + k for k in range(len(seq))], last


def olmo_bridge_states(
    model: Any,
    tokenizer: Any,
    letter_ids: Mapping[str, int],
    projector: nn.Module,
    seqs: Sequence[str],
    feats: torch.Tensor,
    read_twice: bool,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Last hidden state at the residue positions when the residue tokens are REPLACED by the projected pLM vectors.
    `feats` (B, Lmax, d_plm) are the frozen per-residue vectors of the same sequences (padded, real rows first). The prompt
    words ("Protein sequence:", "Again:") keep their token embeddings; every residue position, in both copies when read
    twice, gets the projected vector of that residue, so the letters themselves are never seen by the LLM: whatever it
    knows about the sequence comes through the pLM. Returns (h (B, L, d) float, real (B, L) bool) as `olmo_states` does."""
    if feats.shape[0] != len(seqs) or feats.shape[1] < max(len(s) for s in seqs):
        raise FeatureError(f"features {tuple(feats.shape)} do not cover {len(seqs)} sequences")
    rows, firsts, lasts = [], [], []
    for seq in seqs:
        ids, first, last = olmo_row_both(tokenizer, letter_ids, check_sequence(seq), read_twice)
        rows.append(ids)
        firsts.append(first)
        lasts.append(last)
    width = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), width), _pad_id(tokenizer), dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    for b, ids in enumerate(rows):
        input_ids[b, : len(ids)] = torch.tensor(ids)
        attention[b, : len(ids)] = 1
    embeds = model.get_input_embeddings()(input_ids.to(device)).detach()  # token embeddings are frozen
    proj = projector(feats.to(device).float()).to(embeds.dtype)
    rb, rp, rr = [], [], []
    for b, (first, last) in enumerate(zip(firsts, lasts, strict=True)):
        positions = first if first is last else first + last
        rb += [b] * len(positions)
        rp += positions
        rr += list(range(len(seqs[b]))) * (1 if first is last else 2)
    rb_t, rp_t, rr_t = (torch.tensor(x, device=embeds.device) for x in (rb, rp, rr))
    embeds = embeds.index_put((rb_t, rp_t), proj[rb_t, rr_t])  # out of place: keeps the graph
    out = model(inputs_embeds=embeds, attention_mask=attention.to(device)).last_hidden_state
    length = max(len(p) for p in lasts)
    index = torch.zeros((len(rows), length), dtype=torch.long)
    real = torch.zeros((len(rows), length), dtype=torch.bool)
    for b, pos in enumerate(lasts):
        index[b, : len(pos)] = torch.tensor(pos)
        real[b, : len(pos)] = True
    index = index.to(out.device)
    h = out.gather(1, index[..., None].expand(-1, -1, out.shape[-1]))
    return h, real.to(out.device)


class OlmoEncoder:
    """OLMo-2 (base) with optional LoRA; `forward` returns (h, real) for a list of sequences."""

    def __init__(self, model: Any, tokenizer: Any, read_twice: bool = False, device: str = "cpu"):
        self.model, self.tokenizer = model, tokenizer
        self.read_twice = read_twice
        self.device = device
        self.letter_ids = residue_token_ids(tokenizer)
        self.base_fingerprint: str | None = None

    @classmethod
    def load(
        cls,
        model_id: str = OLMO_ID,
        init: str = "pretrained",
        read_twice: bool = False,
        device: str = "cuda",
        lora: bool = True,
        seed: int = ft.SEED,
        grad_checkpoint: bool = True,
    ) -> OlmoEncoder:
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        if init not in ("pretrained", "random"):
            raise FeatureError("init must be 'pretrained' or 'random'")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        verify_olmo_tokenizer(tokenizer)  # one token per residue, asserted on load
        if init == "pretrained":
            model = AutoModel.from_pretrained(model_id, dtype=torch.bfloat16)
        else:
            # same architecture, re-initialised on the CPU from a fixed seed, then cast: the fingerprint recorded in the
            # run summary lets prediction check that it rebuilds the same base weights
            torch.manual_seed(seed)
            model = AutoModel.from_config(AutoConfig.from_pretrained(model_id)).to(torch.bfloat16)
        model.config.use_cache = False
        if grad_checkpoint:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        model = model.to(device)
        fingerprint = weights_fingerprint(model)  # before LoRA: the base weights only
        if lora:
            model = apply_lora(model)
        enc = cls(model, tokenizer, read_twice, device)
        enc.base_fingerprint = fingerprint
        return enc

    def forward(self, seqs: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        return olmo_states(self.model, self.tokenizer, self.letter_ids, seqs, self.read_twice, self.device)

    def forward_bridge(
        self, seqs: Sequence[str], feats: torch.Tensor, projector: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The same states when the residue tokens are replaced by projected pLM vectors (`olmo_bridge_states`)."""
        return olmo_bridge_states(
            self.model, self.tokenizer, self.letter_ids, projector, seqs, feats, self.read_twice, self.device
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]


def apply_lora(model: nn.Module) -> nn.Module:
    """LoRA with part 2's registered budget (r 32, alpha 64, dropout 0.05, q k v o gate up down)."""
    from peft import LoraConfig, get_peft_model

    return get_peft_model(model, LoraConfig(**ft.LORA))


def build_head(d_in: int) -> fm.StructureHead:
    return fm.StructureHead(d_in)


def predict_chain_maps(
    logits: torch.Tensor, tors: torch.Tensor, length: int
) -> tuple[np.ndarray, np.ndarray]:
    """logits (N_BINS, L, L) and tors (L - 3, N_TORSION) of one chain (padding already cut) -> probabilities
    (L, L, N_BINS) and (L - 3, N_TORSION) as numpy, in the layout `fold3` uses."""
    prob = torch.softmax(logits.float(), dim=0).permute(1, 2, 0).cpu().numpy()
    tprob = torch.softmax(tors.float(), dim=-1).cpu().numpy()
    return prob[:length, :length], tprob[: max(length - 3, 0)]


def read_hits(path: str | Path) -> dict[str, dict[str, str]]:
    """Best relative per query chain from a hit table: E <= 1e-3 and coverage >= 0.5, the lowest E, then the highest bits."""
    best: dict[str, dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row.get("target") or not row.get(
                "evalue"
            ):  # a query without a hit has an empty row (hits_*.csv, train_hits_*.csv)
                continue
            if float(row["evalue"]) > MAX_EVALUE or float(row["qcov"]) < MIN_COVERAGE:
                continue
            cur = best.get(row["chain_id"])
            if cur is None or (float(row["evalue"]), -float(row["bits"])) < (
                float(cur["evalue"]),
                -float(cur["bits"]),
            ):
                best[row["chain_id"]] = row
    return best


class CoordLookup:
    """Coordinates by chain id from one or more .npz files (the reduced pool first, then the unreduced fallback)."""

    def __init__(self, *paths: str | Path):
        self.files = [np.load(p) for p in paths if Path(p).exists()]

    def __contains__(self, key: str) -> bool:
        return any(key in f.files for f in self.files)

    def __getitem__(self, key: str) -> np.ndarray:
        for f in self.files:
            if key in f.files:
                return f[key].astype(np.float32)
        raise KeyError(key)


def choose_donor(
    qlen: int, qc30: str, lengths: np.ndarray, c30s: np.ndarray, rng: np.random.Generator
) -> int:
    """Index of a shuffled-template donor in the pool: another 30% cluster, of a similar length when one exists."""
    other = c30s != qc30
    similar = other & (np.abs(lengths - qlen) <= max(10, DONOR_LENGTH_SHARE * qlen))
    candidates = np.flatnonzero(
        similar if similar.any() else other if other.any() else np.ones(len(lengths), bool)
    )
    return int(rng.choice(candidates))


class TemplateSource:
    """Template channel of a split: the best relative of each chain (hit table), placed by its alignment (work package C)."""

    def __init__(
        self,
        hits_path: str | Path | None,
        coords: CoordLookup | None,
        pdb_of: Mapping[str, str] | None = None,
        tfeat: Any = None,
    ):
        self.hits = read_hits(hits_path) if hits_path is not None else {}
        self.coords = coords
        self.pdb_of = dict(pdb_of or {})
        self._tfeat = tfeat
        self.counts = {"hit": 0, "no_hit": 0, "own_entry_excluded": 0, "target_without_coords": 0}

    def add_hits(self, path: str | Path) -> int:
        """Adds the hits of a second table (the AFDB pool's, when it exists); a query keeps its first table's hit."""
        extra = read_hits(path)
        for key, row in extra.items():
            self.hits.setdefault(key, row)
        return len(extra)

    @property
    def tfeat(self) -> Any:
        if self._tfeat is None:
            from . import fold3_tfeat

            self._tfeat = fold3_tfeat
        return self._tfeat

    def inputs(self, chain_id: str, seq: str, pdb_id: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(tbins (L, L) int16, tscal (2,) float32). No information: all -1 and zeros."""
        length = len(seq)
        empty = (np.full((length, length), -1, dtype=np.int16), np.zeros(2, dtype=np.float32))
        row = self.hits.get(chain_id)
        if row is None:
            self.counts["no_hit"] += 1
            return empty
        target = row["target"]
        # the nodate training table names PDB entries as targets; a chain-id target is mapped to its entry when known
        if pdb_id is not None and (target == pdb_id or self.pdb_of.get(target) == pdb_id):
            self.counts["own_entry_excluded"] += 1  # a template from the same PDB entry is never used
            return empty
        if self.coords is None or target not in self.coords:
            self.counts["target_without_coords"] += 1
            return empty
        bins = self.tfeat.template_bins(
            length, int(row["qstart"]), int(row["tstart"]), row["qaln"], row["taln"], self.coords[target]
        )
        scal = self.tfeat.template_scalars(float(row["fident"]), float(row["qcov"]))
        self.counts["hit"] += 1
        return np.asarray(bins, dtype=np.int16), np.asarray(scal, dtype=np.float32)

    def shuffled(
        self,
        chain_id: str,
        bins: np.ndarray,
        qlen: int,
        qc30: str,
        pool: dict[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """The same mask with the content of an unrelated donor chain (its coordinates), seeded. Chains without a
        template stay without one. The scalars are kept (the identity claimed by the real hit), so the switch changes
        only the content."""
        if not (bins >= 0).any():
            return bins
        k = choose_donor(qlen, qc30, pool["length"], pool["c30"], rng)
        donor = pool["ids"][k]
        return np.asarray(self.tfeat.shuffled_bins(bins, self.coords[donor], rng), dtype=np.int16)


def load_chains(folder: str | Path, split: str) -> list[dict[str, Any]]:
    """Chains of one split (chain_id, seq, coords, the CSV columns)."""
    return fm.load_split(folder, split)


def load_afdb(folder: str | Path, subdir: str = "afdb") -> list[dict[str, Any]]:
    """The AlphaFold-database distillation pool (work package A): $E/fold-recall/p3/afdb/chains_afdb.csv + coords_afdb.npz.
    Its chains have no template hits (the hit tables cover the PDB pool only)."""
    root = Path(folder) / subdir
    if not (root / "chains_afdb.csv").exists():
        raise FeatureError(
            f"{root}/chains_afdb.csv does not exist: the AFDB pool is written by work package A"
        )
    coords = np.load(root / "coords_afdb.npz")
    chains = []
    with open(root / "chains_afdb.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            xyz = coords[row["chain_id"]].astype(np.float32)
            if len(xyz) != len(row["seq"]):
                raise FeatureError(
                    f"{row['chain_id']}: {len(xyz)} coordinates for {len(row['seq'])} residues"
                )
            chains.append({**row, "coords": xyz, "source": "afdb"})
    return chains


def pool_arrays(chains: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "ids": [c["chain_id"] for c in chains],
        "length": np.array([len(c["seq"]) for c in chains]),
        "c30": np.array([str(c.get("c30", "")) for c in chains]),
    }
