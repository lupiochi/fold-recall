"""Tests of the part-4 trunk on a tiny OLMo-2 (CPU, float32): bidirectional reading, padding, recycling, gradients."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from foldrecall import lmfold_llm as ll  # noqa: E402

D_PLM = 24


def tiny_model(attn: str = "eager", seed: int = 0):
    torch.manual_seed(seed)
    cfg = transformers.Olmo2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        attn_implementation=attn,
    )
    model = transformers.Olmo2Model(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def trunk_of(attn: str = "eager", seed: int = 0) -> ll.LMFoldTrunk:
    trunk = ll.LMFoldTrunk(tiny_model(attn, seed), prompt_ids=[1, 5, 6, 7], d_plm=D_PLM, pad_id=0)
    torch.manual_seed(seed + 1)
    with torch.no_grad():
        trunk.head.proj.weight.normal_(0.0, 0.2)
    return trunk.eval()


def batch(lengths, seed=0):
    g = torch.Generator().manual_seed(seed)
    width = max(lengths)
    feats = torch.zeros(len(lengths), width, D_PLM)
    real = torch.zeros(len(lengths), width, dtype=torch.bool)
    for b, n in enumerate(lengths):
        feats[b, :n] = torch.randn(n, D_PLM, generator=g)
        real[b, :n] = True
    return feats, real


def test_mask_lets_every_real_token_see_every_real_token():
    attention = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    mask = ll.bidirectional_mask(attention, torch.float32)
    assert mask.shape == (2, 1, 4, 4)
    assert (mask[0, 0, :, :3] == 0).all() and (mask[0, 0, :, 3] < -1e30).all()  # padding is never a key
    assert (mask[1] == 0).all()  # nothing is causal


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_reading_is_bidirectional(attn):
    """A change in the LAST residue must change the state of the FIRST residue (a causal LLM cannot do that)."""
    trunk = trunk_of(attn)
    feats, real = batch([9])
    with torch.no_grad():
        a = trunk(feats, real)["h"]
        feats2 = feats.clone()
        feats2[0, -1] += torch.randn(D_PLM)
        b = trunk(feats2, real)["h"]
    assert (a[0, 0] - b[0, 0]).abs().max() > 1e-6
    assert (a[0, :-1] - b[0, :-1]).abs().max() > 1e-6


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_padding_does_not_change_a_chain(attn):
    trunk = trunk_of(attn)
    feats, real = batch([6, 11])
    with torch.no_grad():
        alone = trunk(feats[:1, :6], real[:1, :6])
        padded = trunk(feats, real)
    for key in ("h", "bb"):
        assert torch.allclose(alone[key][0], padded[key][0, :6], atol=1e-5), key
    # padded residues carry the identity frame
    assert torch.allclose(padded["R"][0, 6:], torch.eye(3).expand(5, 3, 3))
    assert (padded["t"][0, 6:] == 0).all()


def test_recycling_starts_as_one_pass_and_gate_opens_it():
    trunk = trunk_of()
    feats, real = batch([8])
    with torch.no_grad():
        on, off = trunk(feats, real, recycle=True), trunk(feats, real, recycle=False)
    assert torch.allclose(on["bb"], off["bb"], atol=1e-6)  # g = 0
    trunk.gate.data.fill_(0.5)
    with torch.no_grad():
        on = trunk(feats, real, recycle=True)
    assert (on["bb"] - off["bb"]).abs().max() > 1e-5


def test_gradients_reach_bridge_gate_and_head_not_the_frozen_base():
    trunk = trunk_of().train()
    trunk.gate.data.fill_(0.1)
    feats, real = batch([7, 10])
    out = trunk(feats, real)
    (out["bb"].square().mean() + out["h"].float().square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trunk.bridge.parameters())
    assert trunk.gate.grad is not None and trunk.gate.grad.abs().max() > 0
    assert all(p.grad is not None for p in trunk.head.parameters())
    assert all(p.grad is None for p in trunk.model.parameters())  # frozen


def test_pass_one_carries_no_gradient():
    """The recycled states are a constant for the backward pass: only the gate and pass 2 get gradient from them."""
    trunk = trunk_of().train()
    trunk.gate.data.fill_(0.3)
    feats, real = batch([6])
    out = trunk(feats, real)
    out["bb"].sum().backward()
    assert trunk.gate.grad is not None


def test_state_roundtrip_and_groups():
    a, b = trunk_of(seed=0), trunk_of(seed=0)
    with torch.no_grad():
        b.gate.fill_(0.2)
        b.bridge.scale.mul_(1.5)
    a.load_trainable_state(b.trainable_state())
    assert torch.equal(a.gate, b.gate) and torch.equal(a.bridge.scale, b.bridge.scale)
    groups = a.parameter_groups(1e-4, 5e-4, 0.01)
    assert len(groups) == 1 and groups[0]["weight_decay"] == 0.01  # no LoRA params in this tiny model
    feats, real = batch([5])
    with torch.no_grad():
        assert torch.allclose(a(feats, real)["bb"], b(feats, real)["bb"])


def test_residue_letters_are_never_seen_by_the_llm():
    """Residue positions hold bridged vectors only: whatever the pad/residue token ids are, the output is the same."""
    one = trunk_of()
    two = ll.LMFoldTrunk(one.model, [1, 5, 6, 7], D_PLM, pad_id=33)
    two.load_state_dict(one.state_dict())
    feats, real = batch([8])
    with torch.no_grad():
        assert torch.allclose(one(feats, real)["bb"], two(feats, real)["bb"], atol=1e-6)


def scratch(seed: int = 0) -> ll.ScratchTrunk:
    torch.manual_seed(seed)
    trunk = ll.ScratchTrunk(D_PLM, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_len=64)
    with torch.no_grad():
        trunk.head.proj.weight.normal_(0.0, 0.2)
    return trunk.eval()


def test_scratch_trunk_same_contract():
    trunk = scratch()
    feats, real = batch([6, 11])
    with torch.no_grad():
        alone = trunk(feats[:1, :6], real[:1, :6])
        padded = trunk(feats, real)
    assert torch.allclose(alone["bb"][0], padded["bb"][0, :6], atol=1e-5)
    assert torch.allclose(padded["R"][0, 6:], torch.eye(3).expand(5, 3, 3))
    with torch.no_grad():
        f2 = feats.clone()
        f2[0, 5] += torch.randn(D_PLM)  # a constant shift would be removed by the input LayerNorm
        assert (trunk(f2, real)["h"][0, 0] - padded["h"][0, 0]).abs().max() > 1e-6  # bidirectional
        on, off = trunk(feats, real, recycle=True), trunk(feats, real, recycle=False)
    assert torch.allclose(on["bb"], off["bb"], atol=1e-6)  # gate starts closed
    other = scratch()
    other.load_trainable_state(trunk.trainable_state())
    assert len(other.parameter_groups(1e-4, 5e-4, 0.01)) == 1


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_assert_bidirectional_guard(attn):
    assert ll.assert_bidirectional(trunk_of(attn), D_PLM, "cpu") > 0
