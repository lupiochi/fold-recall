"""Part 3 (arm S): the numerical pieces of src/foldrecall/fold3.py on real C-alpha traces (ubiquitin, protein G, T4
lysozyme; tests/data) and on constructed cases of known value. No GPU, no model."""

import math
from pathlib import Path

import numpy as np
import pytest

from foldrecall import fold3

DATA = Path(__file__).parent / "data"


def ca(name):
    return np.load(DATA / f"ca_{name}.npy").astype(float)


def random_rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_distance_bins_cover_two_to_twenty_two_and_the_far_class():
    assert fold3.N_BINS == 32 and len(fold3.BIN_CENTERS) == 31
    cls = fold3.distance_bins(np.array([0.5, 2.0, 2.0 + fold3.BIN_WIDTH * 0.99, 21.99, 22.0, 80.0]))
    assert cls.tolist() == [0, 0, 0, 30, 31, 31]
    assert fold3.distance_bins(fold3.BIN_CENTERS).tolist() == list(range(31))


def test_the_virtual_dihedral_of_a_right_handed_helix_is_positive_and_a_mirror_flips_it():
    theta = np.deg2rad(100.0) * np.arange(30)
    helix = np.stack([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * np.arange(30)], axis=1)
    angles = np.rad2deg(fold3.virtual_dihedrals(helix))
    assert np.allclose(angles, 50.0, atol=3.0)
    assert np.allclose(np.rad2deg(fold3.virtual_dihedrals(helix * [1, 1, -1])), -50.0, atol=3.0)
    assert fold3.torsion_bins(np.array([-math.pi, 0.0, 0.1, math.pi - 1e-9])).tolist() == [0, 18, 18, 35]


def test_tm_score_is_one_for_the_same_structure_in_any_pose_and_falls_with_noise():
    rng = np.random.default_rng(0)
    for name in ("1ubq", "1pga", "2lzm"):
        true = ca(name)
        moved = true @ random_rotation(rng) + rng.normal(size=3) * 30
        assert fold3.tm_score(moved, true) == pytest.approx(1.0, abs=1e-6)
        scores = [fold3.tm_score(true + rng.normal(scale=s, size=true.shape), true) for s in (0.5, 2.0, 5.0)]
        assert scores[0] > scores[1] > scores[2] and scores[0] > 0.8 and scores[2] < 0.5, (name, scores)


def test_tm_score_of_unrelated_chains_is_low_and_uses_only_residues_present_in_both():
    true = ca("2lzm")
    rng = np.random.default_rng(1)
    walk = np.cumsum(rng.normal(size=true.shape), axis=0) * 2.2  # a random chain of the same length
    assert fold3.tm_score(walk, true) < 0.3
    missing = true.copy()
    missing[:20] = np.nan
    assert fold3.tm_score(true.copy(), missing) == pytest.approx(
        1.0, abs=1e-6
    )  # normalised by the present ones
    half = true.copy()
    half[80:] = np.nan  # the prediction lacks residues
    assert fold3.tm_score(half, true) < 0.6
    assert fold3.tm_score(true[:3], true[:3]) == 0.0


def test_tm_score_agrees_with_tmalign_when_the_alignment_is_the_identity():
    tmtools = pytest.importorskip("tmtools")
    rng = np.random.default_rng(2)
    true = ca("2lzm")
    seq = "A" * len(true)
    for sigma in (0.7, 1.5, 3.0):
        pred = true + rng.normal(scale=sigma, size=true.shape)
        reference = tmtools.tm_align(pred, true, seq, seq).tm_norm_chain2
        assert fold3.tm_score(pred, true) == pytest.approx(reference, abs=0.03), sigma


def test_lddt_is_one_for_a_copy_and_decreases_with_distortion():
    true = ca("1ubq")
    assert fold3.lddt_ca(true @ random_rotation(np.random.default_rng(3)), true) == pytest.approx(1.0)
    noisy = true + np.random.default_rng(3).normal(scale=1.5, size=true.shape)
    assert 0.2 < fold3.lddt_ca(noisy, true) < 0.9
    assert fold3.lddt_ca(true * 1.3, true) < fold3.lddt_ca(true * 1.05, true) < 1.0


def test_contact_precision_of_the_true_map_is_the_most_a_protein_allows_and_a_flat_map_does_worse():
    true = ca("2lzm")
    prob, _ = fold3.onehot_maps(true)
    dist = fold3.ca_distances(true)
    i, j = np.triu_indices(len(true), k=12)
    n_contacts = int((dist[i, j] < 8.0).sum())
    top = fold3.contact_precision(prob, true)  # top L pairs; fewer than L true contacts exist
    assert top >= 0.9 * min(1.0, n_contacts / len(true))  # the bin that straddles 8 A is counted in part
    assert fold3.contact_precision(prob, true, top="L/5") == pytest.approx(1.0)
    flat = np.full_like(prob, 1.0 / fold3.N_BINS)
    assert fold3.contact_precision(flat, true) < top  # ties are broken by position, not by information


@pytest.mark.parametrize("name", ["1ubq", "1pga", "2lzm"])
def test_the_pipeline_recovers_a_real_structure_from_its_true_binned_map(name):
    """The registered gate: a binned true distance map and true torsions must come back with TM >= 0.95, mirror included."""
    true = ca(name)
    prob, tors = fold3.onehot_maps(true)
    pred, energy = fold3.reconstruct(prob, tors, seed=0, n_random=2)
    assert fold3.tm_score(pred, true) >= 0.95, (name, fold3.tm_score(pred, true))
    assert math.isfinite(energy)
    assert fold3.lddt_ca(pred, true) > 0.9


def test_the_torsion_head_chooses_the_mirror_image():
    true = ca("1pga")
    prob, tors = fold3.onehot_maps(true)
    flipped_true = true * [1, 1, -1]
    # the distances do not know the hand; only the torsions do
    pred_a, _ = fold3.reconstruct(prob, tors, seed=0, n_random=1)
    _, tors_flipped = fold3.onehot_maps(flipped_true)
    pred_b, _ = fold3.reconstruct(prob, tors_flipped, seed=0, n_random=1)
    assert fold3.tm_score(pred_a, true) >= 0.95 and fold3.tm_score(pred_b, true) < 0.6
    assert fold3.tm_score(pred_b, flipped_true) >= 0.95


def test_missing_residues_in_the_map_do_not_break_the_reconstruction():
    true = ca("1ubq")
    gapped = true.copy()
    gapped[30:36] = np.nan
    prob, tors = fold3.onehot_maps(gapped)
    pred, _ = fold3.reconstruct(prob, tors, seed=0, n_random=2)
    assert fold3.tm_score(pred, gapped) >= 0.9


def test_the_reconstruction_is_deterministic_for_a_seed():
    true = ca("1pga")
    prob, tors = fold3.onehot_maps(true)
    a, _ = fold3.reconstruct(prob, tors, seed=5, n_random=2)
    b, _ = fold3.reconstruct(prob, tors, seed=5, n_random=2)
    assert np.allclose(a, b)


def test_tm_score_full_normalisation_penalises_missing_residues():
    ca = np.load(Path(__file__).parent / "data" / "ca_1ubq.npy")
    hidden = ca.copy()
    hidden[: len(ca) // 4] = np.nan  # a quarter of the chain unresolved
    resolved = fold3.tm_score(ca, hidden, norm="resolved")
    full = fold3.tm_score(ca, hidden, norm="full")
    assert resolved > 0.99  # the resolved part is perfect
    assert 0.65 < full < 0.80  # but a quarter of the chain is missing
    assert fold3.tm_score(ca, ca, norm="full") == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError):
        fold3.tm_score(ca, ca, norm="other")
