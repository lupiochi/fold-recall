"""Part 3: the template channel and the router (src/foldrecall/fold3_templates.py), on constructed cases and a real trace."""

from pathlib import Path

import numpy as np
import pytest

from foldrecall import fold3
from foldrecall import fold3_templates as ft

DATA = Path(__file__).parent / "data"


def ca(name):
    return np.load(DATA / f"ca_{name}.npy").astype(float)


def test_thread_places_aligned_residues_and_leaves_gaps_unplaced():
    template = np.arange(30, dtype=float).reshape(10, 3)
    # query residues A B C D; columns: (A,X) (B,Y) (-,Z) (C,-) (D,W); the template starts at its residue 3 (index 2)
    out = ft.thread(4, 1, 3, "AB-CD", "XYZ-W", template)
    assert np.isfinite(out[:, 0]).tolist() == [True, True, False, True]
    assert (
        np.allclose(out[0], template[2])
        and np.allclose(out[1], template[3])
        and np.allclose(out[3], template[5])
    )


def test_thread_starts_where_the_alignment_starts_and_refuses_an_overrun():
    template = np.arange(60, dtype=float).reshape(20, 3)
    out = ft.thread(10, 4, 11, "AAAA", "BBBB", template)
    assert np.isfinite(out[:, 0]).tolist() == [False] * 3 + [True] * 4 + [False] * 3
    assert np.allclose(out[3], template[10]) and np.allclose(out[6], template[13])
    with pytest.raises(ValueError, match="outside"):
        ft.thread(5, 4, 1, "AAAA", "BBBB", template)
    with pytest.raises(ValueError, match="differ"):
        ft.thread(5, 1, 1, "AAA", "BB", template)


def test_unresolved_template_residues_stay_unplaced():
    template = np.arange(30, dtype=float).reshape(10, 3)
    template[4] = np.nan
    out = ft.thread(5, 1, 1, "AAAAA", "BBBBB", template)
    assert np.isfinite(out[:, 0]).tolist() == [True, True, True, True, False]


def test_interpolation_fills_between_and_beyond_the_placed_residues():
    c = np.full((7, 3), np.nan)
    c[1], c[4] = [0, 0, 0], [3, 0, 0]
    out = ft.fill_by_interpolation(c)
    assert np.allclose(out[:, 0], [0, 0, 1, 2, 3, 3, 3]) and np.isfinite(out).all()
    assert np.isnan(ft.fill_by_interpolation(np.full((4, 3), np.nan))).all()


def test_the_completed_model_keeps_template_residues_and_places_the_rest_with_the_engine():
    true = ca("2lzm")
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    engine = (true + rng.normal(scale=0.3, size=true.shape)) @ (
        q * np.sign(np.linalg.det(q))
    ) + 15.0  # engine in another pose
    placed = np.full_like(true, np.nan)
    placed[:100] = true[:100]  # the template covers the first 100 residues
    done = ft.complete(engine, placed)
    assert np.allclose(done[:100], true[:100])
    assert fold3.tm_score(done, true) > 0.95  # the rest follows the engine into the template's frame
    assert np.allclose(
        ft.complete(engine, np.full_like(true, np.nan)), engine
    )  # no template: the engine's own model


def test_features_have_the_registered_scales():
    x = ft.features(mean_plddt=80.0, identity=0.5, coverage=0.9, evalue=1e-30, length=128, resolved_share=1.0)
    assert x.tolist() == pytest.approx([0.8, 0.5, 0.9, -0.3, 0.5, 1.0])
    assert (
        ft.features(70, 0.3, 0.5, 1e-400, 256, 0.9)[3] == -1.0
        and ft.features(70, 0.3, 0.5, 5.0, 256, 0.9)[3] == 0.0
    )


def test_the_router_recovers_a_linear_rule_and_drops_a_constant_feature():
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(400, 6))
    x[:, 5] = 1.0  # a constant feature
    d = 0.5 * x[:, 1] - 0.4 * x[:, 0] + 0.05 + rng.normal(scale=0.01, size=400)
    router = ft.Router.fit(x, d)
    assert router.dropped == ("resolved_share",)
    assert router.coef[1] == pytest.approx(0.5, abs=0.02) and router.coef[0] == pytest.approx(-0.4, abs=0.02)
    assert router.intercept == pytest.approx(0.05, abs=0.02)
    assert (router.use_template(x) == (d > 0)).mean() > 0.95
    with pytest.raises(ValueError):
        ft.Router.fit(x[:5], d[:5])


def test_isotonic_regression_is_monotone_and_matches_a_simple_case():
    knots, values = ft.isotonic_fit([1, 2, 3, 4, 5], [1, 3, 2, 4, 3.5])
    assert np.all(np.diff(values) >= -1e-12)
    assert knots.tolist() == pytest.approx([1.0, 2.5, 4.5]) and values.tolist() == pytest.approx(
        [1.0, 2.5, 3.75]
    )
    assert ft.isotonic_predict(knots, values, [2.5, 4.5]) == pytest.approx([2.5, 3.75])
    rng = np.random.default_rng(2)
    x = rng.uniform(size=300)
    y = x + rng.normal(scale=0.1, size=300)
    k, v = ft.isotonic_fit(x, y)
    assert np.all(np.diff(ft.isotonic_predict(k, v, np.linspace(0, 1, 50))) >= -1e-12)
