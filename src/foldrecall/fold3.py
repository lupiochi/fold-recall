"""Numerical pieces of the structure arm (arm S): bins, TM-score, lDDT-CA, contact precision and C-alpha
reconstruction from a predicted distance map and torsions. numpy and scipy only.

Conventions: a structure is an (L, 3) float array of C-alpha coordinates in Angstrom, NaN where a residue has
none. A distogram `prob` is (L, L, N_BINS): the first N_BINS - 1 bins cover 2 to 22 A in equal steps, the last
is "22 A or more". Torsions are the virtual dihedral angles of four consecutive C-alpha atoms, in 36 bins of
10 degrees."""

from __future__ import annotations

import math

import numpy as np

N_BINS = 32  # 31 interior bins of 2 to 22 A, and "22 A or more"
D_MIN, D_MAX = 2.0, 22.0
BIN_WIDTH = (D_MAX - D_MIN) / (N_BINS - 1)
BIN_CENTERS = D_MIN + (np.arange(N_BINS - 1) + 0.5) * BIN_WIDTH
N_TORSION = 36
BOND = 3.8  # C-alpha to C-alpha distance of consecutive residues
CLASH = 3.4  # soft floor for residues that are not neighbours


def ca_distances(coords: np.ndarray) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff**2).sum(-1))


def distance_bins(dist: np.ndarray) -> np.ndarray:
    """Class of each distance: 0 to N_BINS - 2 inside 2 to 22 A (below 2 A is class 0), N_BINS - 1 for 22 A or more."""
    inner = np.floor((np.asarray(dist, dtype=float) - D_MIN) / BIN_WIDTH).astype(int)
    return np.where(np.asarray(dist) >= D_MAX, N_BINS - 1, np.clip(inner, 0, N_BINS - 2))


def virtual_dihedrals(coords: np.ndarray) -> np.ndarray:
    """Dihedral (radians, -pi to pi) of every four consecutive points; NaN where a point is missing. Length L - 3."""
    p0, p1, p2, p3 = coords[:-3], coords[1:-2], coords[2:-1], coords[3:]
    b0, b1, b2 = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    mid = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    return np.arctan2(
        (np.cross(n1, n2) * mid).sum(1), (n1 * n2).sum(1)
    )  # IUPAC sign: a right-handed helix is +50


def torsion_bins(angles: np.ndarray) -> np.ndarray:
    return np.clip(
        np.floor((np.asarray(angles) + math.pi) / (2 * math.pi) * N_TORSION).astype(int), 0, N_TORSION - 1
    )


def kabsch(moving: np.ndarray, fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation `rot` and centres so that (x - mu_moving) @ rot + mu_fixed best fits `fixed` (least squares)."""
    mu_m, mu_f = moving.mean(0), fixed.mean(0)
    h = (moving - mu_m).T @ (fixed - mu_f)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return rot, mu_m, mu_f


def tm_d0(length: int) -> float:
    return max(0.5, 1.24 * (max(length, 19) - 15) ** (1.0 / 3.0) - 1.8)


def tm_score(pred: np.ndarray, true: np.ndarray, norm: str = "resolved") -> float:
    """TM-score of `pred` against `true` over the residues present in both (the standard TMscore procedure: superposition
    seeded from fragments of decreasing length, refined by iterating on the residues within a distance cut). `norm`:
    "resolved" divides by the number of residues of `true` that are present (and takes d0 from that number), "full" by the
    length of the chain, the convention of published benchmarks; unresolved residues then count as errors."""
    if norm not in ("resolved", "full"):
        raise ValueError(f"norm must be 'resolved' or 'full', not {norm!r}")
    present = np.isfinite(true[:, 0])
    ok = present & np.isfinite(pred[:, 0])
    n_norm = int(present.sum()) if norm == "resolved" else len(true)
    if n_norm < 4 or ok.sum() < 4:
        return 0.0
    p, q = pred[ok].astype(float), true[ok].astype(float)
    n = len(q)
    d0 = tm_d0(n_norm)
    d0_search = min(max(d0, 4.5), 8.0)
    best = 0.0

    def score_of(rot, mu_m, mu_f):
        moved = (p - mu_m) @ rot + mu_f
        dist = np.sqrt(((moved - q) ** 2).sum(1))
        return float((1.0 / (1.0 + (dist / d0) ** 2)).sum() / n_norm), dist

    frag_lengths = []
    length = n
    while length >= 4:
        frag_lengths.append(length)
        length //= 2
    if frag_lengths[-1] != 4 and n >= 4:
        frag_lengths.append(4)
    for frag in dict.fromkeys(frag_lengths):
        stride = max(1, frag // 2)
        for start in range(0, n - frag + 1, stride):
            idx = np.arange(start, start + frag)
            rot, mu_m, mu_f = kabsch(p[idx], q[idx])
            previous = None
            for _ in range(20):
                value, dist = score_of(rot, mu_m, mu_f)
                best = max(best, value)
                cut = d0_search
                chosen = np.flatnonzero(dist < cut)
                while len(chosen) < 3 and cut < 1e3:
                    cut += 0.5
                    chosen = np.flatnonzero(dist < cut)
                if previous is not None and len(chosen) == len(previous) and (chosen == previous).all():
                    break
                previous = chosen
                rot, mu_m, mu_f = kabsch(p[chosen], q[chosen])
    return best


def lddt_ca(pred: np.ndarray, true: np.ndarray, radius: float = 15.0) -> float:
    """lDDT on C-alpha atoms: for every residue the share of the reference neighbours within `radius` whose distance is
    kept within 0.5, 1, 2 and 4 A, averaged over thresholds and then over residues that have a neighbour."""
    present = np.isfinite(true[:, 0]) & np.isfinite(pred[:, 0])
    t, p = true[present], pred[present]
    if len(t) < 3:
        return 0.0
    dt, dp = ca_distances(t), ca_distances(p)
    near = (dt < radius) & ~np.eye(len(t), dtype=bool)
    err = np.abs(dt - dp)
    scores = np.mean(
        [((err < thr) & near).sum(1) / np.maximum(near.sum(1), 1) for thr in (0.5, 1.0, 2.0, 4.0)], axis=0
    )
    has = near.sum(1) > 0
    return float(scores[has].mean()) if has.any() else 0.0


def contact_precision(
    prob: np.ndarray, true: np.ndarray, min_sep: int = 12, threshold: float = 8.0, top: str = "L"
) -> float:
    """Precision of the `top` (L, L/2 or L/5) most probable long-range contacts, the probability of a contact being the
    mass of the distogram below `threshold` A (pairs at least `min_sep` apart in sequence)."""
    length = len(true)
    lower = D_MIN + np.arange(N_BINS - 1) * BIN_WIDTH
    share = np.clip(
        (threshold - lower) / BIN_WIDTH, 0.0, 1.0
    )  # the bin that straddles the threshold counts in part
    p_contact = (prob[:, :, : N_BINS - 1] * share).sum(-1)
    p_contact = (p_contact + p_contact.T) / 2
    dt = ca_distances(true)
    i, j = np.triu_indices(length, k=min_sep)
    valid = np.isfinite(dt[i, j])
    i, j = i[valid], j[valid]
    if not len(i):
        return float("nan")
    k = {"L": length, "L/2": length // 2, "L/5": length // 5}[top]
    k = max(1, min(k, len(i)))
    order = np.argsort(-p_contact[i, j], kind="stable")[:k]
    return float((dt[i[order], j[order]] < threshold).mean())


def _energy(
    flat: np.ndarray,
    length: int,
    e: np.ndarray,
    w: np.ndarray,
    far: np.ndarray,
    k_far: float,
    k_bond: float,
    k_clash: float,
    nonnbr: np.ndarray,
) -> tuple[float, np.ndarray]:
    x = flat.reshape(length, 3)
    diff = x[:, None, :] - x[None, :, :]
    d = np.sqrt((diff**2).sum(-1)) + np.eye(length)  # the diagonal is 1 and carries no weight
    unit = diff / d[:, :, None]
    # pairs with a predicted distance below 22 A
    r = d - e
    energy = 0.5 * (w * r**2).sum()
    coef = w * r
    # pairs predicted far (22 A or more): a hinge from below
    gap = np.maximum(0.0, D_MAX - d) * far
    energy += 0.5 * k_far * (gap**2).sum()
    coef += -k_far * gap
    # bonds between consecutive residues
    bond = np.zeros((length, length))
    idx = np.arange(length - 1)
    bond[idx, idx + 1] = d[idx, idx + 1] - BOND
    bond = bond + bond.T
    energy += 0.5 * k_bond * (bond**2).sum()
    coef += k_bond * bond
    # a floor for residues that are not neighbours
    clash = np.maximum(0.0, CLASH - d) * nonnbr
    energy += 0.5 * k_clash * (clash**2).sum()
    coef += -k_clash * clash
    grad = 2 * (coef[:, :, None] * unit).sum(1)
    return float(energy), grad.reshape(-1)


def classical_embedding(dist: np.ndarray) -> np.ndarray:
    dist = np.array(dist, dtype=float)
    np.fill_diagonal(dist, 0.0)
    n = len(dist)
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (dist**2) @ j
    vals, vecs = np.linalg.eigh(b)
    top = np.argsort(vals)[::-1][:3]
    return vecs[:, top] * np.sqrt(np.maximum(vals[top], 1e-6))


def torsion_loglik(coords: np.ndarray, torsion_prob: np.ndarray) -> float:
    bins = torsion_bins(virtual_dihedrals(coords))
    return float(np.log(np.maximum(torsion_prob[np.arange(len(bins)), bins], 1e-9)).sum())


def reconstruct(
    prob: np.ndarray,
    torsion_prob: np.ndarray | None = None,
    seed: int = 0,
    n_random: int = 4,
    maxiter: int = 300,
) -> tuple[np.ndarray, float]:
    """C-alpha coordinates from a distogram `prob` (L, L, N_BINS), minimising the weighted squared distance error plus
    bond, floor and far-pair terms, from the classical embedding and `n_random` seeded random starts; the lowest energy
    is kept and the mirror image is chosen by the torsion distribution (if given). Returns (coords, energy)."""
    from scipy.optimize import minimize

    prob = (prob + prob.transpose(1, 0, 2)) / 2
    length = prob.shape[0]
    inner = prob[:, :, : N_BINS - 1]
    mass = inner.sum(-1)
    safe = np.maximum(mass, 1e-9)
    e = (inner * BIN_CENTERS).sum(-1) / safe
    var = (inner * (BIN_CENTERS - e[:, :, None]) ** 2).sum(-1) / safe
    w = np.where(mass > 0.5, mass / (1.0 + var), 0.0)
    np.fill_diagonal(w, 0.0)
    e = np.where(mass > 0.5, e, D_MAX + 3.0)
    far = (prob[:, :, N_BINS - 1] > 0.5).astype(float)
    np.fill_diagonal(far, 0.0)
    sep = np.abs(np.arange(length)[:, None] - np.arange(length)[None, :])
    nonnbr = (sep >= 2).astype(float)
    args = (length, e, w, far, 0.1, 50.0, 10.0, nonnbr)
    rng = np.random.default_rng(seed)
    starts = [classical_embedding(e)]
    scale = BOND * math.sqrt(length) / 2
    starts += [rng.normal(scale=scale, size=(length, 3)) for _ in range(n_random)]
    best_x, best_e = None, math.inf
    for x0 in starts:
        res = minimize(
            lambda v: _energy(v, *args),
            x0.reshape(-1),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": maxiter},
        )
        if res.fun < best_e:
            best_e, best_x = float(res.fun), res.x.reshape(length, 3)
    if torsion_prob is not None and length >= 4:
        mirror = best_x * np.array([1.0, 1.0, -1.0])
        if torsion_loglik(mirror, torsion_prob) > torsion_loglik(best_x, torsion_prob):
            best_x = mirror
    return best_x - best_x.mean(0), best_e


def onehot_maps(true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distogram and torsion distribution that put all mass on the true bin; pairs or quadruples with a missing
    residue get a uniform distribution. Used to check the reconstruction before any model is read."""
    length = len(true)
    dist = ca_distances(true)
    prob = np.full((length, length, N_BINS), 1.0 / N_BINS)
    finite = np.isfinite(dist)
    cls = distance_bins(np.where(finite, dist, 0.0))
    onehot = np.eye(N_BINS)[cls]
    prob = np.where(finite[:, :, None], onehot, prob)
    tors = np.full((max(length - 3, 0), N_TORSION), 1.0 / N_TORSION)
    if length >= 4:
        angles = virtual_dihedrals(true)
        ok = np.isfinite(angles)
        bins = torsion_bins(np.where(ok, angles, 0.0))
        tors[ok] = np.eye(N_TORSION)[bins[ok]]
    return prob, tors
