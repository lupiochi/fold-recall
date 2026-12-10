"""Part 4 trunk (LMFold): an LLM that reads frozen ESM-2 vectors and folds them into backbone frames.

Entry points: LMFoldTrunk (bridge + LLM + frame head) and ScratchTrunk (no-LLM control with the same
interface). Residue vectors replace the residue token embeddings, the LLM runs bidirectionally (4D additive
mask) for two passes with one recycling gate, and a linear frame head gives a frame per residue. Only the
sequence enters: no MSA, template or retrieved structure."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from foldrecall import finetune as ft
from foldrecall import fold3_llm as fl
from foldrecall.lmfold import LinearFrameHead

LORA_P4 = {
    **ft.LORA,
    "r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.0,
}  # dropout 0: the two passes see the same weights


def bidirectional_mask(attention: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """(B, W) 0/1 -> additive (B, 1, W, W): every query may attend to every real token; padding is never a key."""
    allow = attention.bool()[:, None, None, :].expand(-1, 1, attention.shape[1], -1)
    mask = torch.zeros(allow.shape, dtype=dtype, device=attention.device)
    return mask.masked_fill(~allow, torch.finfo(dtype).min)


class LMFoldTrunk(nn.Module):
    """Bridge + LLM (bidirectional, two passes) + frame head.

    `model` is the LLM body (an `AutoModel`, optionally wrapped by peft); `prompt_ids` are the token ids that precede the
    residues (BOS and the prompt words); the residue positions follow the prompt, one position per residue."""

    def __init__(
        self,
        model: Any,
        prompt_ids: Sequence[int],
        d_plm: int,
        pad_id: int,
        position_scale: float = 10.0,
        recycle: bool = True,
    ) -> None:
        super().__init__()
        self.model = model
        self.prompt_ids = list(prompt_ids)
        self.pad_id = int(pad_id)
        self.recycle = recycle
        d = (
            int(model.config.hidden_size)
            if hasattr(model, "config")
            else int(model.base_model.config.hidden_size)
        )
        self.d_llm = d
        self.register_buffer("lam", torch.tensor(fl.embedding_rms(model)), persistent=False)
        self.bridge = fl.BridgeProjector(d_plm, d, float(self.lam))
        self.gate = nn.Parameter(torch.zeros(d))
        self.head = LinearFrameHead(d, position_scale)

    def _inputs(self, feats: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Embeddings (B, P + L, d) and the 0/1 attention (B, P + L): prompt tokens, then the bridged residues."""
        batch, length, _ = feats.shape
        width = len(self.prompt_ids)
        ids = torch.full((batch, width + length), self.pad_id, dtype=torch.long, device=feats.device)
        ids[:, :width] = torch.tensor(self.prompt_ids, device=feats.device)
        attention = torch.zeros((batch, width + length), dtype=torch.long, device=feats.device)
        attention[:, :width] = 1
        attention[:, width:] = real.long()
        with torch.no_grad():
            base = self.model.get_input_embeddings()(ids)  # token embeddings are frozen
        bridged = self.bridge(feats.float()).to(base.dtype)
        residues = torch.where(real[..., None], bridged, base[:, width:])
        return torch.cat([base[:, :width], residues], dim=1), attention

    def _states(self, embeds: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        mask = bidirectional_mask(attention, embeds.dtype)
        return self.model(inputs_embeds=embeds, attention_mask=mask).last_hidden_state

    def forward(
        self, feats: torch.Tensor, real: torch.Tensor, recycle: bool | None = None
    ) -> dict[str, torch.Tensor]:
        """feats (B, L, d_plm) padded frozen vectors, real (B, L) bool -> {"h", "R", "t", "bb"} (h: pass-2 states at the
        residues, (B, L, d) in the LLM dtype)."""
        embeds, attention = self._inputs(feats, real)
        width = len(self.prompt_ids)
        if self.recycle if recycle is None else recycle:
            with torch.no_grad():
                s1 = self._states(embeds, attention)[:, width:]
            add = self.lam * torch.tanh(self.gate) * F.layer_norm(s1.float(), (s1.shape[-1],))
            add = (add * real[..., None]).to(embeds.dtype)
            embeds = torch.cat([embeds[:, :width], embeds[:, width:] + add], dim=1)
        s2 = self._states(embeds, attention)[:, width:]
        return {"h": s2, **self.head(s2, real)}

    def trainable_state(self) -> dict[str, Any]:
        lora = {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}
        return {
            "lora": lora,
            "bridge": self.bridge.state_dict(),
            "gate": self.gate.detach().cpu(),
            "head": self.head.state_dict(),
        }

    def load_trainable_state(self, state: dict[str, Any]) -> None:
        named = dict(self.model.named_parameters())
        for name, tensor in state["lora"].items():
            named[name].data.copy_(tensor.to(named[name].device))
        self.bridge.load_state_dict(state["bridge"])
        self.gate.data.copy_(state["gate"].to(self.gate.device))
        self.head.load_state_dict(state["head"])

    def parameter_groups(self, lr_llm: float, lr_new: float, weight_decay_new: float) -> list[dict[str, Any]]:
        """LoRA at `lr_llm` without weight decay; bridge, gate and head at `lr_new` with weight decay."""
        lora = [p for p in self.model.parameters() if p.requires_grad]
        new = list(self.bridge.parameters()) + [self.gate] + list(self.head.parameters())
        groups = [{"params": new, "lr": lr_new, "base": lr_new, "weight_decay": weight_decay_new}]
        if lora:
            groups.insert(0, {"params": lora, "lr": lr_llm, "base": lr_llm, "weight_decay": 0.0})
        return groups


def build_trunk(
    olmo_id: str,
    d_plm: int,
    init: str = "pretrained",
    device: str = "cuda",
    seed: int = ft.SEED,
    grad_checkpoint: bool = True,
    lora: bool = True,
) -> tuple[LMFoldTrunk, str]:
    """The trunk on `device` and the fingerprint of the base weights. init 'random' re-initialises the same architecture
    from `seed` (the text-pretraining control); the LoRA budget and everything else are identical."""
    enc = fl.OlmoEncoder.load(
        olmo_id,
        init=init,
        read_twice=False,
        device=device,
        lora=False,
        seed=seed,
        grad_checkpoint=grad_checkpoint,
    )
    model = enc.model
    if lora:
        from peft import LoraConfig, get_peft_model

        torch.manual_seed(seed)
        model = get_peft_model(model, LoraConfig(**LORA_P4))
    prompt = fl._bos(enc.tokenizer) + fl._encode(enc.tokenizer, fl.PREFIX)
    trunk = LMFoldTrunk(model, prompt, d_plm, fl._pad_id(enc.tokenizer))
    return trunk.to(device), str(enc.base_fingerprint)


class ScratchTrunk(nn.Module):
    """The no-LLM control: the same bridge idea, the same two passes with one recycling gate, the same frame head, but the
    body is a transformer trained from scratch on the frozen ESM-2 vectors (absolute sinusoidal positions, pre-LN,
    bidirectional). Same interface as LMFoldTrunk."""

    def __init__(
        self,
        d_plm: int,
        d_model: int = 1024,
        n_layers: int = 12,
        n_heads: int = 16,
        d_ff: int = 4096,
        position_scale: float = 10.0,
        recycle: bool = True,
        max_len: int = 1024,
    ) -> None:
        super().__init__()
        self.recycle = recycle
        self.d_llm = d_model
        self.proj = nn.Sequential(nn.LayerNorm(d_plm), nn.Linear(d_plm, d_model))
        pos = torch.arange(max_len)[:, None] / (10000.0 ** (torch.arange(0, d_model, 2) / d_model))[None, :]
        table = torch.zeros(max_len, d_model)
        table[:, 0::2], table[:, 1::2] = torch.sin(pos), torch.cos(pos)
        self.register_buffer("pos", table, persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.gate = nn.Parameter(torch.zeros(d_model))
        self.head = LinearFrameHead(d_model, position_scale)

    def _run(self, x: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        return self.final_norm(self.body(x, src_key_padding_mask=~real))

    def forward(
        self, feats: torch.Tensor, real: torch.Tensor, recycle: bool | None = None
    ) -> dict[str, torch.Tensor]:
        x0 = self.proj(feats.float()) + self.pos[: feats.shape[1]]
        if self.recycle if recycle is None else recycle:
            with torch.no_grad():
                s1 = self._run(x0, real)
            x0 = x0 + torch.tanh(self.gate) * F.layer_norm(s1, (s1.shape[-1],)) * real[..., None]
        s2 = self._run(x0, real)
        return {"h": s2, **self.head(s2, real)}

    def trainable_state(self) -> dict[str, Any]:
        return {"state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()}}

    def load_trainable_state(self, state: dict[str, Any]) -> None:
        self.load_state_dict(state["state_dict"])

    def parameter_groups(self, lr_llm: float, lr_new: float, weight_decay_new: float) -> list[dict[str, Any]]:
        return [
            {
                "params": list(self.parameters()),
                "lr": lr_new,
                "base": lr_new,
                "weight_decay": weight_decay_new,
            }
        ]


def assert_bidirectional(
    trunk: torch.nn.Module, d_plm: int, device: str | torch.device, length: int = 6
) -> float:
    """Guard for every run: a change in the LAST residue must change the state of the FIRST one. A causal LLM cannot do that,
    so this fails loudly if the 4D mask is ignored by the installed transformers version. Returns the size of the change."""
    gen = torch.Generator().manual_seed(0)
    feats = torch.randn(1, length, d_plm, generator=gen).to(device)
    real = torch.ones(1, length, dtype=torch.bool, device=device)
    was_training = trunk.training
    trunk.eval()
    with torch.no_grad():
        first = trunk(feats, real, recycle=False)["h"][0, 0].float()
        moved = feats.clone()
        moved[0, -1] += torch.randn(d_plm, generator=gen).to(device)
        second = trunk(moved, real, recycle=False)["h"][0, 0].float()
    trunk.train(was_training)
    delta = float((first - second).abs().max())
    if not delta > 0.0:
        raise RuntimeError(
            "the first residue's state did not change when the last residue changed: the LLM reads causally"
        )
    return delta
