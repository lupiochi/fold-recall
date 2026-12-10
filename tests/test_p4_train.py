"""Part 4 trainer: the resumable loop end to end on CPU with synthetic chains and a tiny trunk (no GPU, no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "steps"))
sys.path.insert(0, str(REPO / "src"))

import p4_train as pt  # noqa: E402

from foldrecall import lmfold_llm as ll  # noqa: E402

D_PLM = 16


class DictSource:
    """Stands in for DiskFeatures: a fixed random vector per residue, a function of the chain id."""

    def batch(self, chain_ids, device="cpu"):
        feats = []
        for cid in chain_ids:
            g = np.random.default_rng(abs(hash(cid)) % (2**32))
            feats.append(torch.from_numpy(g.normal(size=(self.lengths[cid], D_PLM)).astype(np.float32)))
        from foldrecall import fold3_llm as fl

        h, real = fl._pad_states(feats)
        return h, real

    lengths: dict = {}


def helix(n: int, seed: int) -> np.ndarray:
    """A noisy helix-like N, CA, C backbone with ~1.46/1.52/1.33 A bonds, enough for the loss to be meaningful."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 1.7
    ca = np.stack([2.3 * np.cos(t), 2.3 * np.sin(t), 1.5 * np.arange(n)], 1) + rng.normal(0, 0.05, (n, 3))
    n_at = ca + np.array([-1.0, 0.8, -0.5])
    c_at = ca + np.array([1.0, 0.7, 0.6])
    return np.stack([n_at, ca, c_at], 1).astype(np.float32)


def chains(count: int, seed: int) -> list[dict]:
    out = []
    for k in range(count):
        n = 14 + 3 * (k % 4)
        out.append(
            {"chain_id": f"c{seed}_{k}", "seq": "A" * n, "bb": helix(n, seed * 100 + k), "c30": f"x{k}"}
        )
    return out


def tiny() -> ll.ScratchTrunk:
    torch.manual_seed(0)
    return ll.ScratchTrunk(D_PLM, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_len=64)


def test_train_resume_and_validate(tmp_path, monkeypatch):
    monkeypatch.setitem(pt.RECIPE, "batch_chains", 4)
    train, val = chains(12, 1), chains(5, 2)
    src = DictSource()
    src.lengths = {c["chain_id"]: len(c["seq"]) for c in train + val}
    out = tmp_path / "run"
    s1 = pt.run_core(tiny(), train, val, src, src, out, 1, 7, 5e-4, "cpu", {"arm": "toy"})
    assert s1["status"] == "done" and (out / "epoch_01" / "DONE").exists()
    losses = [json.loads(line)["loss"] for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert len(losses) == s1["steps_per_epoch"] and all(np.isfinite(losses))
    s2 = pt.run_core(
        tiny(), train, val, src, src, out, 2, 7, 5e-4, "cpu", {"arm": "toy"}
    )  # resumes after epoch 1
    assert [e["epoch"] for e in s2["curve"]] == [1, 2]
    assert 0.0 <= s2["best_val_tm_full"] <= 1.0
    assert s2["curve"][0]["n_chains"] == 5


def test_loss_goes_down_on_a_fixed_structure(monkeypatch):
    """The same helix over and over: the loop must be able to fit it (a wiring check of loss, mask and optimiser)."""
    monkeypatch.setitem(pt.RECIPE, "batch_chains", 4)
    train = [{"chain_id": f"h{k}", "seq": "A" * 20, "bb": helix(20, 3), "c30": ""} for k in range(8)]
    src = DictSource()
    src.lengths = {c["chain_id"]: 20 for c in train}
    trunk = tiny().train()
    groups = trunk.parameter_groups(1e-4, 2e-3, 0.0)
    opt = torch.optim.AdamW(groups)
    params = [p for g in groups for p in g["params"]]
    first = last = None
    for step in range(60):
        loss, _, _ = pt.train_step(trunk, opt, params, src, train, [0, 1, 2, 3], "cpu", min(step, 99), 100)
        first = loss if first is None else first
        last = loss
    assert last < 0.7 * first


def test_attach_backbone_checks_lengths_and_ca():
    base = [{"chain_id": "a", "seq": "AAAA", "coords": np.zeros((4, 3), np.float32)}]
    ok = np.zeros((4, 3, 3), np.float32)
    assert pt.attach_backbone(base, {"a": ok})[0]["bb"].shape == (4, 3, 3)
    with pytest.raises(ValueError, match="rows"):
        pt.attach_backbone(base, {"a": np.zeros((5, 3, 3), np.float32)})
    bad = ok.copy()
    bad[:, 1] += 1.0
    with pytest.raises(ValueError, match="differs"):
        pt.attach_backbone(base, {"a": bad})


def test_pad_bb_uses_nan_for_padding():
    cs = chains(2, 5)
    x = pt.pad_bb(cs, [0, 1])
    n0, n1 = len(cs[0]["seq"]), len(cs[1]["seq"])
    assert x.shape == (2, max(n0, n1), 3, 3)
    if n0 < n1:
        assert torch.isnan(x[0, n0:]).all()


def test_pseudo_epochs_cover_the_pool_without_repeats_then_wrap():
    a = pt.epoch_indices(10, 1, 4, 0) + pt.epoch_indices(10, 2, 4, 0)
    assert len(set(a)) == 8
    third = pt.epoch_indices(10, 3, 4, 0)
    assert (
        len(third) == 4 and set(third[:2]).isdisjoint(set(a)) and set(third[2:]) <= set(a)
    )  # 2 new chains, then wrap
    assert pt.epoch_indices(10, 1, 0, 0) == list(range(10)) and pt.epoch_indices(10, 2, 99, 0) == list(
        range(10)
    )
    assert pt.epoch_indices(10, 2, 4, 0) == pt.epoch_indices(10, 2, 4, 0)


def test_fixed_chains_are_in_every_pseudo_epoch_and_the_rest_rotates_without_repeats():
    fixed = (0, 1, 2)
    e = [pt.epoch_indices(23, k, 8, 0, fixed) for k in (1, 2, 3, 4)]
    assert all(len(x) == 8 and set(fixed) <= set(x) for x in e)
    rest = [i for x in e[:4] for i in x if i not in fixed]
    assert len(rest) == 20 and len(set(rest)) == 20  # 4 epochs x 5 = the 20 other chains, each once
    assert pt.epoch_indices(23, 5, 8, 0, fixed)[3:] == e[0][3:]  # then it wraps
    assert pt.epoch_indices(23, 1, 0, 0, fixed) == list(range(23))  # epoch_chains 0: a full pass as before


def test_run_core_with_pseudo_epochs(tmp_path, monkeypatch):
    monkeypatch.setitem(pt.RECIPE, "batch_chains", 2)
    train, val = chains(12, 1), chains(5, 2)
    src = DictSource()
    src.lengths = {c["chain_id"]: len(c["seq"]) for c in train + val}
    s = pt.run_core(
        tiny(), train, val, src, src, tmp_path / "run", 3, 7, 5e-4, "cpu", {"arm": "toy"}, epoch_chains=4
    )
    assert (
        s["steps_per_epoch"] == 2 and s["total_steps"] == 6 and [e["epoch"] for e in s["curve"]] == [1, 2, 3]
    )
