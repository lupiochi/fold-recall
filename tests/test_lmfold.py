"""Tests for the LMFold frame head and FAPE loss (foldrecall.lmfold).

Synthetic chains are built from IDEAL_BACKBONE with random rotations and a 3.8 A random walk whose non-adjacent
CA atoms stay at least 7 A apart, so no atoms clash in the truth.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from foldrecall.lmfold import (  # noqa: E402
    IDEAL_BACKBONE,
    LinearFrameHead,
    backbone_from_frames,
    ca_trace,
    fold_loss,
    frames_from_backbone,
    gram_schmidt_frames,
)


def _rotations(shape: tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
    """Random proper rotations (..., 3, 3) in float64 from a QR decomposition."""
    q, r = torch.linalg.qr(torch.randn(*shape, 3, 3, generator=gen, dtype=torch.float64))
    q = q * torch.diagonal(r, dim1=-2, dim2=-1).sign()[..., None, :]
    det = torch.linalg.det(q)
    q[..., :, 0] = q[..., :, 0] * det[..., None]
    return q


def _chain(n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A clash-free synthetic chain of n residues: (R (n,3,3), t (n,3), bb (n,3,3)), float64."""
    ca = [torch.zeros(3, dtype=torch.float64)]
    while len(ca) < n:
        for _ in range(2000):
            step = torch.randn(3, generator=gen, dtype=torch.float64)
            cand = ca[-1] + 3.8 * step / step.norm()
            if all(float((cand - p).norm()) >= 7.0 for p in ca[:-1]):
                ca.append(cand)
                break
        else:
            raise RuntimeError("random walk got stuck")
    t = torch.stack(ca)
    R = _rotations((n,), gen)
    return R, t, backbone_from_frames(R, t)


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_ideal_backbone_bond_lengths() -> None:
    assert float((IDEAL_BACKBONE[0] - IDEAL_BACKBONE[1]).norm()) == pytest.approx(1.4606, abs=1e-3)
    assert float((IDEAL_BACKBONE[2] - IDEAL_BACKBONE[1]).norm()) == pytest.approx(1.5246, abs=1e-4)


def test_frames_from_backbone_recovers_known_frame() -> None:
    R, t, bb = _chain(12, _gen(0))
    R2, t2 = frames_from_backbone(bb)
    assert torch.allclose(R2, R, atol=1e-6)
    assert torch.allclose(t2, t, atol=1e-6)
    eye = torch.eye(3, dtype=R2.dtype).expand_as(R2)
    assert torch.allclose(R2.transpose(-1, -2) @ R2, eye, atol=1e-6)
    assert torch.allclose(torch.linalg.det(R2), torch.ones(12, dtype=R2.dtype), atol=1e-6)


def test_frames_of_ideal_backbone_is_identity() -> None:
    R, t = frames_from_backbone(IDEAL_BACKBONE)
    assert torch.allclose(R, torch.eye(3), atol=1e-6)
    assert torch.allclose(t, torch.zeros(3), atol=1e-6)


def test_frames_nan_in_nan_out() -> None:
    _, _, bb = _chain(4, _gen(1))
    ca = bb[2, 1].clone()
    bb = bb.clone()
    bb[2, 0] = float("nan")  # N of residue 2 missing: its y axis is NaN, the origin (CA) is still finite
    R, t = frames_from_backbone(bb)
    assert torch.isfinite(R[2][:, 0]).all() and torch.isnan(R[2][:, 1:]).all()  # x from C - CA; y, z need N
    assert torch.equal(t[2], ca)
    assert torch.isfinite(R[0]).all()
    bb[3, 1] = float("nan")  # CA missing: the origin is NaN, so the whole frame is NaN
    R, t = frames_from_backbone(bb)
    assert torch.isnan(t[3]).all() and torch.isnan(R[3]).all()


def test_backbone_frames_round_trip() -> None:
    R, t, bb = _chain(10, _gen(2))
    assert torch.allclose(backbone_from_frames(*frames_from_backbone(bb)), bb, atol=1e-6)
    assert torch.allclose(backbone_from_frames(R, t), bb, atol=1e-12)


def test_round_trip_float64_identities() -> None:
    R, t, bb = _chain(10, _gen(3))
    R2, t2 = frames_from_backbone(bb)
    assert torch.allclose(R2, R, atol=1e-10)
    assert torch.allclose(t2, t, atol=1e-10)
    assert bb.dtype == torch.float64


def test_gram_schmidt_recovers_frame() -> None:
    R, t, _ = _chain(9, _gen(4))
    scale = 10.0
    v = torch.cat([t / scale, R[..., :, 0], R[..., :, 1]], dim=-1)
    R2, t2 = gram_schmidt_frames(v.float(), scale)
    assert torch.allclose(R2.double(), R, atol=1e-5)
    assert torch.allclose(t2.double(), t, atol=1e-5)
    # non-unit e1 and an e2 with a component along e1 are normalised and orthogonalised
    v = torch.cat([t / scale, 3.0 * R[..., :, 0], R[..., :, 1] + 0.7 * R[..., :, 0]], dim=-1)
    R3, _ = gram_schmidt_frames(v.float(), scale)
    assert torch.allclose(R3.double(), R, atol=1e-5)


def test_gram_schmidt_degenerate_inputs_are_finite_proper_rotations() -> None:
    zeros = torch.zeros(4, 9)
    collinear = torch.zeros(4, 9)
    collinear[:, 3] = 2.0
    collinear[:, 6] = 5.0
    only_e2 = torch.zeros(4, 9)
    only_e2[:, 6] = -3.0
    for v in (zeros, collinear, only_e2):
        R, t = gram_schmidt_frames(v, 10.0)
        assert torch.isfinite(R).all() and torch.isfinite(t).all()
        assert torch.allclose(torch.linalg.det(R), torch.ones(4), atol=1e-5)
        assert torch.allclose(R.transpose(-1, -2) @ R, torch.eye(3).expand(4, 3, 3), atol=1e-5)


def test_ca_trace_is_ca_slice() -> None:
    _, _, bb = _chain(5, _gen(5))
    stacked = torch.stack([bb, bb])
    assert torch.equal(ca_trace(stacked), stacked[..., 1, :])
    assert ca_trace(stacked).shape == (2, 5, 3)


def test_loss_is_zero_for_perfect_prediction() -> None:
    R, t, bb = _chain(15, _gen(6))
    real = torch.ones(1, 15, dtype=torch.bool)
    loss, parts = fold_loss(R[None], t[None], bb[None], real)
    assert parts["frame"] < 1e-4
    assert parts["bond"] == pytest.approx(0.0, abs=1e-5)
    assert parts["clash"] == 0.0
    assert float(loss) < 1e-4


def test_global_rigid_motion_leaves_frame_term_unchanged() -> None:
    R, t, bb = _chain(12, _gen(7))
    real = torch.ones(1, 12, dtype=torch.bool)
    Q = _rotations((), _gen(8))
    shift = torch.tensor([3.0, -7.0, 11.0], dtype=torch.float64)
    # a wrong prediction, so the frame term is not zero, then the same prediction moved as a rigid body
    pred_R = (R @ _rotations((12,), _gen(9)))[None]
    p0 = fold_loss(pred_R, t[None], bb[None], real)[1]["frame"]
    p1 = fold_loss(Q @ pred_R, t[None] @ Q.T + shift, bb[None], real)[1]["frame"]
    assert p0 > 0.1
    assert abs(p0 - p1) < 1e-3


def test_mirror_image_is_penalised_and_rotation_is_not() -> None:
    R, t, bb = _chain(25, _gen(10))
    real = torch.ones(1, 25, dtype=torch.bool)
    mirror = bb * torch.tensor([-1.0, 1.0, 1.0], dtype=bb.dtype)
    frame_mirror = fold_loss(R[None], t[None], mirror[None], real)[1]["frame"]
    assert frame_mirror > 1.0
    # a proper rotation of the whole structure (prediction and truth together) is not penalised
    Q = _rotations((), _gen(11))
    frame_rot = fold_loss((Q @ R)[None], (t @ Q.T)[None], (bb @ Q.T)[None], real)[1]["frame"]
    assert frame_rot < 1e-3


def test_clamp_and_tail_on_a_distant_residue() -> None:
    R, t, bb = _chain(2, _gen(12))
    real = torch.ones(1, 2, dtype=torch.bool)
    shift = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    for D in (5.0, 30.0):
        pred_t = t.clone()
        pred_t[1] = pred_t[1] + D * shift  # residue 1 displaced rigidly by D along x
        parts = fold_loss(R[None], pred_t[None], bb[None], real)[1]
        # 6 of the 12 (i, j, a) entries sit at distance D, the other 6 at 0; each D entry costs f(D)
        f = D if D <= 10.0 else 10.0 + 0.1 * (D - 10.0)
        assert parts["frame"] == pytest.approx(6 * f / 12, abs=1e-3)


def test_nan_residues_and_padding_are_masked_and_differentiable() -> None:
    R, t, bb = _chain(6, _gen(13))
    chain_bb = torch.cat([bb, torch.full((2, 3, 3), float("nan"), dtype=bb.dtype)])
    chain_bb[0] = float("nan")  # residue 0 unresolved
    chain_bb[2, 0] = float("nan")  # residue 2: N missing only
    chain_bb[3, 2] = float("nan")  # residue 3: C missing only
    real = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    head = LinearFrameHead(8)
    h = torch.randn(1, 8, 8, generator=_gen(14), requires_grad=True)
    out = head(h, real)
    out["t"].retain_grad()
    loss, parts = fold_loss(out["R"], out["t"], chain_bb[None], real)
    assert torch.isfinite(loss)
    assert all(math.isfinite(v) for v in parts.values())
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters())
    assert torch.isfinite(h.grad).all()
    unresolved = [0, 2, 3, 6, 7]
    assert torch.equal(out["t"].grad[0, unresolved], torch.zeros(5, 3))


def test_padding_does_not_change_the_loss() -> None:
    A = _chain(5, _gen(15))
    C = _chain(7, _gen(16))
    jitter = _gen(17)
    pred_A = (
        A[0] + 0.2 * torch.randn(5, 3, 3, generator=jitter, dtype=torch.float64),
        A[1] + 0.5 * torch.randn(5, 3, generator=jitter, dtype=torch.float64),
        A[2],
    )
    pred_C = (C[0], C[1] + 0.5 * torch.randn(7, 3, generator=jitter, dtype=torch.float64), C[2])
    alone_A = fold_loss(pred_A[0][None], pred_A[1][None], A[2][None], torch.ones(1, 5, dtype=torch.bool))[1]
    alone_C = fold_loss(pred_C[0][None], pred_C[1][None], C[2][None], torch.ones(1, 7, dtype=torch.bool))[1]
    # padding A to 7 residues with garbage predicted frames, and batching it with the longer chain C
    garbage_R = 100.0 * torch.randn(2, 3, 3, generator=jitter, dtype=torch.float64)
    garbage_t = 100.0 * torch.randn(2, 3, generator=jitter, dtype=torch.float64)
    R_batch = torch.stack([torch.cat([pred_A[0], garbage_R]), pred_C[0]])
    t_batch = torch.stack([torch.cat([pred_A[1], garbage_t]), pred_C[1]])
    bb_batch = torch.stack(
        [torch.cat([A[2], torch.full((2, 3, 3), float("nan"), dtype=torch.float64)]), C[2]]
    )
    real = torch.stack([torch.arange(7) < 5, torch.ones(7, dtype=torch.bool)])
    batch = fold_loss(R_batch, t_batch, bb_batch, real)[1]
    for key in ("frame", "bond", "clash"):
        assert batch[key] == pytest.approx(0.5 * (alone_A[key] + alone_C[key]), abs=1e-5)


def test_bond_term_from_a_stretched_bond() -> None:
    R, t, bb = _chain(6, _gen(18))
    real = torch.ones(1, 6, dtype=torch.bool)
    # shift residues 3..5 rigidly by 0.5 A along C2 -> N3, so only the bond C2-N3 is stretched by 0.5 A
    direction = (bb[3, 0] - bb[2, 2]) / (bb[3, 0] - bb[2, 2]).norm()
    pred_t = t.clone()
    pred_t[3:] = pred_t[3:] + 0.5 * direction
    parts = fold_loss(R[None], pred_t[None], bb[None], real)[1]
    assert parts["bond"] > 0.0
    assert parts["bond"] == pytest.approx(0.5 / 5, abs=1e-4)  # 5 consecutive pairs, one stretched by 0.5


def test_clash_term_hand_value() -> None:
    eye = torch.eye(3, dtype=torch.float64)
    R = eye.expand(3, 3, 3).clone()
    t = torch.tensor([[0.0, 0.0, 0.0], [0.0, 50.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    bb = backbone_from_frames(R, t)
    real = torch.ones(1, 3, dtype=torch.bool)
    parts = fold_loss(R[None], t[None], bb[None], real)[1]
    # only residues 0 and 2 are non-adjacent and close: atom b of residue 2 sits at IDEAL[b] + (1, 0, 0)
    ideal = IDEAL_BACKBONE.double()
    expected = 0.0
    for a in range(3):
        for b in range(3):
            d = float((ideal[b] + torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64) - ideal[a]).norm())
            expected += max(0.0, 1.5 - d)
    assert parts["clash"] == pytest.approx(expected / 3, abs=1e-4)
    assert parts["clash"] > 0.0


def test_clash_zero_for_spread_chain() -> None:
    R, t, bb = _chain(20, _gen(19))
    real = torch.ones(1, 20, dtype=torch.bool)
    assert fold_loss(R[None], t[None], bb[None], real)[1]["clash"] == 0.0


def test_head_shapes_dtypes_and_parameter_count() -> None:
    d = 8
    head = LinearFrameHead(d)
    assert sum(p.numel() for p in head.parameters()) == d * 9 + 9 + 2 * d
    h = torch.randn(2, 5, d).to(torch.bfloat16)
    real = torch.ones(2, 5, dtype=torch.bool)
    out = head(h, real)
    assert out["R"].shape == (2, 5, 3, 3) and out["R"].dtype == torch.float32
    assert out["t"].shape == (2, 5, 3) and out["t"].dtype == torch.float32
    assert out["bb"].shape == (2, 5, 3, 3) and out["bb"].dtype == torch.float32


def test_head_initial_frames_near_identity_and_finite_for_zero_input() -> None:
    head = LinearFrameHead(32)
    real = torch.ones(1, 6, dtype=torch.bool)
    out = head(torch.randn(1, 6, 32), real)
    eye = torch.eye(3).expand(1, 6, 3, 3)
    assert (out["R"] - eye).abs().max() < 0.5
    zero_out = head(torch.zeros(1, 6, 32), real)
    assert torch.isfinite(zero_out["R"]).all() and torch.isfinite(zero_out["bb"]).all()
    assert torch.allclose(zero_out["R"], eye, atol=1e-6)
    assert torch.allclose(zero_out["t"], torch.zeros(1, 6, 3), atol=1e-6)


def test_head_padding_does_not_change_real_positions() -> None:
    head = LinearFrameHead(16)
    real = torch.tensor([[True, True, True, False]])
    h = torch.randn(1, 4, 16)
    h_pad = h.clone()
    h_pad[0, 3] = 1e3 * torch.randn(16)
    a, b = head(h, real), head(h_pad, real)
    assert torch.allclose(a["R"][0, :3], b["R"][0, :3], atol=1e-6)
    assert torch.allclose(a["t"][0, :3], b["t"][0, :3], atol=1e-6)


def test_head_learns_frames_end_to_end() -> None:
    """A student head learns the frames of a random teacher head from the same features.

    Target frames are the teacher's output (a valid chain by construction), so the task is exactly representable.
    The features cannot be a plain linear map of the true frames: LayerNorm removes each residue's overall scale,
    and a linear readout of LayerNorm(features) reaches only about 3.7 A on such features (measured).
    """
    gen = _gen(20)
    teacher = LinearFrameHead(32)
    with torch.no_grad():
        teacher.proj.weight.copy_(0.1 * torch.randn(9, 32, generator=gen))
    real = torch.ones(2, 20, dtype=torch.bool)
    h = torch.randn(2, 20, 32, generator=gen)
    with torch.no_grad():
        bb = teacher(h, real)["bb"]
    torch.manual_seed(0)
    head = LinearFrameHead(32)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    start = fold_loss(torch.eye(3).expand(2, 20, 3, 3), torch.zeros(2, 20, 3), bb, real)[1]["frame"]
    assert start > 5.0
    for _ in range(200):
        opt.zero_grad()
        out = head(h, real)
        loss, _ = fold_loss(out["R"], out["t"], bb, real)
        loss.backward()
        opt.step()
    with torch.no_grad():
        out = head(h, real)
        final = fold_loss(out["R"], out["t"], bb, real)[1]["frame"]
    assert final < 1.0
