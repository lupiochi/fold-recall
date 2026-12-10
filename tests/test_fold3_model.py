"""Part 3: the learned head (padding, labels-hidden mask, targets, loss) and the TM-score against a brute-force optimum."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from foldrecall import fold3  # noqa: E402
from foldrecall import fold3_model as fm  # noqa: E402

DATA = Path(__file__).parent / "data"


def head(d_in: int = 24) -> fm.StructureHead:
    torch.manual_seed(0)
    return fm.StructureHead(d_in).eval()


def test_head_shapes_and_symmetry():
    h = torch.randn(2, 20, 24)
    logits, tors = head()(h, torch.ones(2, 20, dtype=torch.bool))
    assert logits.shape == (2, fold3.N_BINS, 20, 20)
    assert tors.shape == (2, 17, fold3.N_TORSION)
    assert torch.allclose(logits, logits.transpose(2, 3), atol=1e-6)


def test_padding_does_not_change_real_positions():
    """A chain predicted alone and the same chain inside a longer padded batch give the same distogram."""
    m = head()
    h = torch.randn(1, 12, 24)
    alone, _ = m(h, torch.ones(1, 12, dtype=torch.bool))
    padded = torch.cat([h, torch.randn(1, 8, 24)], dim=1)  # garbage in the padding positions
    mask = torch.zeros(1, 20, dtype=torch.bool)
    mask[:, :12] = True
    batch, _ = m(padded, mask)
    assert torch.allclose(alone[0], batch[0, :, :12, :12], atol=1e-4)


def test_labels_hidden_the_head_has_no_input_for_unresolved_residues():
    """The head's mask is the padding mask only: the resolved pattern of the labels cannot reach it. The signature has no
    other mask argument (the template inputs are separate, optional and carry no label information), and the output for a real chain is identical whatever the labels look like."""
    import inspect

    assert list(inspect.signature(fm.StructureHead.forward).parameters) == [
        "self",
        "h",
        "real_mask",
        "tbins",
        "tscal",
    ]
    assert not any(
        "resolved" in name or "label" in name
        for name in inspect.signature(fm.StructureHead.forward).parameters
    )
    m = head()
    h = torch.randn(1, 15, 24)
    mask = torch.ones(1, 15, dtype=torch.bool)
    first, _ = m(h, mask)
    coords_a = torch.randn(1, 15, 3) * 5
    coords_b = coords_a.clone()
    coords_b[0, 3:7] = float("nan")  # unresolved residues in the labels only
    second, _ = m(h, mask)
    assert torch.equal(first, second)
    assert fm.targets(coords_b)["pair_ok"].sum() < fm.targets(coords_a)["pair_ok"].sum()


def test_targets_ignore_unresolved_and_loss_is_finite():
    xyz = np.load(DATA / "ca_1ubq.npy").astype(np.float32)
    coords = torch.from_numpy(xyz)[None].clone()
    coords[0, 10:14] = float("nan")
    t = fm.targets(coords)
    assert not t["pair_ok"][0, 10:14].any() and not t["pair_ok"][0, :, 10:14].any()
    assert not t["pair_ok"][0].diagonal().any()
    assert not t["tors_ok"][0, 7:14].any()
    logits, tors = head()(torch.randn(1, len(xyz), 24), torch.ones(1, len(xyz), dtype=torch.bool))
    loss, parts = fm.structure_loss(logits, tors, coords)
    assert torch.isfinite(loss) and parts["distogram"] > 0


def test_one_step_reduces_loss_on_a_single_chain():
    xyz = torch.from_numpy(np.load(DATA / "ca_1pga.npy").astype(np.float32))[None]
    m = head()
    m.train()
    h = torch.randn(1, xyz.shape[1], 24)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    mask = torch.ones(1, xyz.shape[1], dtype=torch.bool)
    first = None
    for _ in range(40):
        logits, tors = m(h, mask)
        loss, _ = fm.structure_loss(logits, tors, xyz)
        first = float(loss) if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.8 * first  # it can memorise one chain: the plumbing works


def test_scramble_never_assigns_own_structure_when_group_has_two_or_more():
    rng = np.random.default_rng(0)
    chains = [
        {"seq": "A" * n, "coords": rng.normal(size=(n, 3)).astype(np.float32)}
        for n in (30, 30, 30, 40, 40, 50)
    ]
    out = fm.scramble_structures(chains, seed=1)
    for i in range(5):
        assert not np.array_equal(out[i]["coords"], chains[i]["coords"])
    assert np.array_equal(
        out[5]["coords"], chains[5]["coords"]
    )  # the unique length keeps its own, as registered


@pytest.mark.parametrize("name", ["1ubq", "1pga", "2lzm"])
def test_tm_score_matches_a_brute_force_optimum_for_a_fixed_correspondence(name):
    """Our TM-score search must reach (within 0.005) the best score over many random rotations, so it is not biased low.
    (TM-align is not the reference: it also re-aligns residues, which a fixed correspondence forbids.)"""
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation as Rot

    rng = np.random.default_rng(3)
    ca = np.load(DATA / f"ca_{name}.npy")
    pred = ca + rng.normal(0, 2.0, ca.shape)
    pred = pred @ Rot.random(random_state=1).as_matrix() + 5
    n, d0 = len(ca), fold3.tm_d0(len(ca))

    def neg(x):
        moved = (pred - pred.mean(0)) @ Rot.from_rotvec(x[:3]).as_matrix().T + x[3:]
        return -float((1 / (1 + ((moved - ca) ** 2).sum(1) / d0**2)).sum() / n)

    best = max(
        -minimize(
            neg, np.concatenate([Rot.random(random_state=s).as_rotvec(), ca.mean(0)]), method="L-BFGS-B"
        ).fun
        for s in range(40)
    )
    ours = fold3.tm_score(pred, ca)
    assert ours >= best - 0.005
    assert ours <= best + 1e-6 + 0.005  # and not above the optimum
