"""Rigid-frame structure head and FAPE loss for LMFold, after RumiFold (arXiv 2611.29444).

One linear layer gives a frame (t_i, R_i) per residue; N, CA, C are placed from it, and the loss is
AlphaFold2's FAPE (Eq. 5-6, appendix A.2) plus bond-length and clash terms. A frame (R, t) has R with its
COLUMNS as the local axes and t as the origin: a local point u maps to R u + t, a global point x to R^T (x -
t), written T^-1 x below."""

import torch
from torch import nn

# Ideal N, CA, C in the local frame of a residue (AlphaFold2 rigid-group coordinates): N-CA = 1.461 A,
# CA-C = 1.525 A, all atoms in the plane z = 0.
IDEAL_BACKBONE = torch.tensor(
    [[-0.5250, 1.3629, 0.0], [0.0, 0.0, 0.0], [1.5246, 0.0, 0.0]], dtype=torch.float32
)

_SQRT_EPS = 1e-12  # inside every sqrt: finite gradient at zero distance; floors a distance at 1e-6 A
_DEGENERATE = 1e-6  # below this norm a Gram-Schmidt input is replaced by a fallback direction


def _unit(x: torch.Tensor) -> torch.Tensor:
    """x / |x| over the last axis (NaN stays NaN)."""
    return x / x.norm(dim=-1, keepdim=True)


def _safe_unit(x: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """x / |x| where |x| > _DEGENERATE, else the unit vector of `fallback` (finite for zero or NaN input)."""
    ok = x.norm(dim=-1, keepdim=True) > _DEGENERATE
    y = torch.where(ok, x, fallback)
    return y / y.norm(dim=-1, keepdim=True)


def _dist(v: torch.Tensor) -> torch.Tensor:
    """|v| over the last axis, sqrt(sum v^2 + 1e-12): finite gradient at v = 0."""
    return torch.sqrt((v * v).sum(-1) + _SQRT_EPS)


def frames_from_backbone(bb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame of each residue from its N, CA, C atoms.

    bb (..., L, 3, 3) -> R (..., L, 3, 3), t (..., L, 3). Origin t = CA; x = unit(C - CA);
    y = unit((N - CA) - ((N - CA).x) x); z = x cross y; R = [x y z] as columns.
    For bb = backbone_from_frames(R, t) with IDEAL_BACKBONE this returns the same (R, t).
    """
    n, ca, c = bb.unbind(-2)
    x = _unit(c - ca)
    v = n - ca
    y = _unit(v - (v * x).sum(-1, keepdim=True) * x)
    z = torch.cross(x, y, dim=-1)
    return torch.stack((x, y, z), dim=-1), ca


def backbone_from_frames(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Atoms a = R IDEAL_BACKBONE[a] + t: (..., L, 3, 3) and (..., L, 3) -> (..., L, 3, 3), atom index before xyz."""
    ideal = IDEAL_BACKBONE.to(dtype=R.dtype, device=R.device)
    return torch.einsum("...ij,aj->...ai", R, ideal) + t.unsqueeze(-2)


def gram_schmidt_frames(v: torch.Tensor, position_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame from a 9-number head output v (..., L, 9).

    t = position_scale * v[0:3]; e1 = unit(v[3:6]); e2 = unit(v[6:9] - (e1.v[6:9]) e1); e3 = e1 x e2; R = [e1 e2 e3].
    A zero or collinear input uses a fixed fallback axis, so R is always finite with det +1.
    """
    t = position_scale * v[..., 0:3]
    ex = torch.tensor([1.0, 0.0, 0.0], dtype=v.dtype, device=v.device).expand_as(v[..., 0:3])
    ey = torch.tensor([0.0, 1.0, 0.0], dtype=v.dtype, device=v.device).expand_as(v[..., 0:3])
    e1 = _safe_unit(v[..., 3:6], ex)
    u = v[..., 6:9]
    u = u - (e1 * u).sum(-1, keepdim=True) * e1
    # a unit vector orthogonal to e1: cross with the axis e1 is least aligned with (|e1_x| <= 0.9 uses x, else y)
    other = torch.where(e1[..., 0:1].abs() > 0.9, ey, ex)
    e2 = _safe_unit(u, torch.cross(e1, other, dim=-1))
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack((e1, e2, e3), dim=-1), t


class LinearFrameHead(nn.Module):
    """Per-residue frames from the final hidden states: LayerNorm, then one Linear(d_in, 9).

    The head is per residue, so the frame of a real residue never depends on padded positions. Padded positions
    (real False) are given the identity frame so that no padding-dependent value is left in the output.
    Parameters: 9 d_in + 9 for the Linear and 2 d_in for the LayerNorm.
    """

    def __init__(self, d_in: int, position_scale: float = 10.0) -> None:
        super().__init__()
        self.position_scale = position_scale
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, 9)
        with torch.no_grad():
            nn.init.normal_(self.proj.weight, std=0.02)
            # position bias 0; e1 bias (1, 0, 0) and e2 bias (0, 1, 0): the initial rotation is near the identity
            self.proj.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(self, h: torch.Tensor, real: torch.Tensor) -> dict[str, torch.Tensor]:
        """h (B, L, d_in) any float dtype, real (B, L) bool -> {"R": (B, L, 3, 3), "t": (B, L, 3), "bb": (B, L, 3, 3)}."""
        v = self.proj(self.norm(h.float()))
        R, t = gram_schmidt_frames(v, self.position_scale)
        eye = torch.eye(3, dtype=R.dtype, device=R.device).expand_as(R)
        R = torch.where(real[..., None, None], R, eye)
        t = torch.where(real[..., None], t, torch.zeros_like(t))
        return {"R": R, "t": t, "bb": backbone_from_frames(R, t)}


def fold_loss(
    pred_R: torch.Tensor,
    pred_t: torch.Tensor,
    true_bb: torch.Tensor,
    real: torch.Tensor,
    clamp: float = 10.0,
    tail: float = 0.1,
    w_bond: float = 0.5,
    w_clash: float = 0.01,
) -> tuple[torch.Tensor, dict[str, float]]:
    """FAPE + bond + clash loss (RumiFold Eq. 5-6, appendix A.2), in float32; no NaN reaches the loss or gradient.

    pred_R (B, L, 3, 3), pred_t (B, L, 3): predicted frames. true_bb (B, L, 3, 3): true N, CA, C, NaN where unresolved.
    real (B, L): residue is in the chain (not padding). A residue is RESOLVED when real and all 9 numbers are finite.
    frame: per-term min(d, clamp) + tail * max(d - clamp, 0) of the FAPE distance over ordered resolved pairs, mean per
        chain; chains with no such pair are left out of the batch mean.
    bond: C_i-N_{i+1} length error over consecutive resolved pairs; mean per chain (0 if none), then over the batch.
    clash: relu(1.5 - |p_i,a - p_j,b|) over residue pairs with j - i >= 2 (neighbours share bonds), predicted atoms only;
        summed per chain, divided by its resolved residues, then mean over the batch.
    loss = frame + w_bond * bond + w_clash * clash.
    """
    pred_R = pred_R.float()
    pred_t = pred_t.float()
    true_bb = true_bb.float()
    real = real.bool()
    resolved = real & torch.isfinite(true_bb).flatten(-2).all(-1)  # (B, L)
    # unresolved residues get the ideal backbone as a finite placeholder; they are masked everywhere below
    true_bb = torch.where(resolved[..., None, None], true_bb, IDEAL_BACKBONE.to(true_bb))
    pred_atoms = backbone_from_frames(pred_R, pred_t)  # (B, L, 3, 3)
    true_R, true_t = frames_from_backbone(true_bb)

    # frame term: entry [b, i, j, a, :] = T_i^-1 applied to atom a of residue j, for the predicted and the true structure
    local_pred = torch.einsum("bikl,bijak->bijal", pred_R, pred_atoms[:, None] - pred_t[:, :, None, None])
    local_true = torch.einsum("bikl,bijak->bijal", true_R, true_bb[:, None] - true_t[:, :, None, None])
    d = _dist(local_pred - local_true)  # (B, L, L, 3)
    capped = torch.clamp(d, max=clamp) + tail * torch.clamp(d - clamp, min=0.0)
    pair_ok = resolved[:, :, None] & resolved[:, None, :]  # (B, L, L)
    frame_ok = pair_ok[..., None]
    frame_sum = torch.where(frame_ok, capped, torch.zeros_like(capped)).sum((1, 2, 3))
    frame_n = 3 * pair_ok.sum((1, 2))
    has_frame = frame_n > 0
    frame_chain = frame_sum / frame_n.clamp(min=1)
    frame = frame_chain.sum() / has_frame.sum().clamp(min=1)

    # bond term over consecutive residues: C_i to N_{i+1}
    bond_ok = resolved[:, :-1] & resolved[:, 1:]  # (B, L-1)
    bond_err = (
        _dist(pred_atoms[:, :-1, 2] - pred_atoms[:, 1:, 0]) - _dist(true_bb[:, :-1, 2] - true_bb[:, 1:, 0])
    ).abs()
    bond_chain = torch.where(bond_ok, bond_err, torch.zeros_like(bond_err)).sum(-1) / bond_ok.sum(-1).clamp(
        min=1
    )
    bond = bond_chain.mean()

    # clash term over unordered residue pairs with j - i >= 2 and all 3 x 3 predicted atom pairs
    idx = torch.arange(pred_atoms.shape[1], device=pred_atoms.device)
    far = (idx[None, :] - idx[:, None]) >= 2  # (L, L), True for j >= i + 2
    clash_ok = pair_ok & far  # (B, L, L)
    atom_gap = _dist(pred_atoms[:, :, None, :, None] - pred_atoms[:, None, :, None, :])  # (B, L, L, 3, 3)
    hinge = torch.clamp(1.5 - atom_gap, min=0.0)
    clash_sum = torch.where(clash_ok[..., None, None], hinge, torch.zeros_like(hinge)).sum((1, 2, 3, 4))
    clash = (clash_sum / resolved.sum(-1).clamp(min=1)).mean()

    loss = frame + w_bond * bond + w_clash * clash
    parts = {"frame": frame.item(), "bond": bond.item(), "clash": clash.item()}
    return loss, parts


def ca_trace(bb: torch.Tensor) -> torch.Tensor:
    """CA coordinates (..., L, 3) of a backbone (..., L, 3, 3) with atoms N, CA, C."""
    return bb[..., 1, :]
