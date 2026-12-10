"""Arm S (WP4, E_subst): tests that run without a GPU, on synthetic tables and synthetic engines."""

from __future__ import annotations

import math
import zlib

import numpy as np
import pandas as pd
import pytest

from foldrecall import baselines
from foldrecall import finetune as ft
from foldrecall import struct_engines as se

AA = "ACDEFGHIKLMNPQRSTVWY"


# ------------------------------------------------------------------------------------------------ synthetic items
def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % (2**31)


def make_base(n_domains: int = 12, seed: int = 1) -> tuple[pd.DataFrame, dict[str, str]]:
    """Wild types, and two pairs per domain. Within a pair the broken and the tolerated variant carry the same new residue
    (as the registered pairs do, so the no-effect null ties), at two different positions of the same wild type."""
    rng = np.random.default_rng(seed)
    rows, wild = [], {}
    for d in range(n_domains):
        dom = f"D{d:03d}.pdb"
        length = int(rng.integers(40, 70))
        seq = "".join(rng.choice(list(AA), size=length))
        wild[dom] = seq
        unit, unit_c = f"c{d}", f"u{d // 2}"
        prov = "natural" if d % 3 else "design"
        rows.append(
            {
                "item_id": f"{dom}-wt",
                "domain": dom,
                "unit": unit,
                "unit_corrected": unit_c,
                "provenance": prov,
                "pair_id": None,
                "kind": "wt",
                "pair": -1,
                "seq": seq,
                "mutation": np.nan,
            }
        )
        for p in range(2):
            positions = rng.choice(np.arange(5, length - 5), size=2, replace=False)
            new = next(a for a in "ALGKV" if a not in {seq[int(x)] for x in positions})
            for kind, pos in zip(("tolerated", "broken"), positions, strict=True):
                mut = f"{seq[pos]}{pos + 1}{new}"
                var_seq = seq[:pos] + new + seq[pos + 1 :]
                rows.append(
                    {
                        "item_id": f"{dom}-p{p}-{kind[0]}",
                        "domain": dom,
                        "unit": unit,
                        "unit_corrected": unit_c,
                        "provenance": prov,
                        "pair_id": f"{dom}#{p}",
                        "kind": kind,
                        "pair": p,
                        "seq": var_seq,
                        "mutation": mut,
                    }
                )
    return pd.DataFrame(rows), wild


def fresh_build(n_domains: int = 12, seed: int = 1):
    base, wild = make_base(n_domains, seed)
    public, private = se.build_items(base, wild)
    return base, wild, public, private


def fake_coords(seq: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(len(seq), 3))
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    return np.cumsum(steps * 3.8, axis=0).astype(np.float32)


def composition_plddt(seq: str) -> np.ndarray:
    """Per-residue pLDDT that depends only on the composition of the sequence (through a per-residue hydropathy value)."""
    kd = np.array([baselines.KYTE_DOOLITTLE.get(r, 0.0) for r in seq])  # X (a masked site) scores 0
    return (70.0 + 0.5 * kd).astype(np.float32)


def synthetic_engine(
    public: pd.DataFrame, private: pd.DataFrame, mode: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """mode 'composition': the CA of every variant equals the WT's (no structural response); pLDDT from composition only.
    mode 'reads': broken variants move the CA of their neighbourhood (+-8 residues), tolerated ones do not."""
    info = private.set_index("item_id")
    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    wt_coords = {}
    for row in public[public["control"] == "wt"].itertuples(index=False):
        wt_coords[row.item_id] = fake_coords(row.seq, _seed(row.item_id))
    for row in public.itertuples(index=False):
        cid, control = row.item_id, row.control
        if control == "wt":
            ca = wt_coords[cid]
        elif control == "shuffle":
            ca = fake_coords(row.seq, _seed(cid))
        else:
            wt_id = info.loc[cid, "wt_item_id"]
            ca = wt_coords[wt_id].copy()
            if mode == "reads" and control == "variant" and info.loc[cid, "kind"] == "broken":
                site = int(info.loc[cid, "position"])
                rng = np.random.default_rng(_seed(cid))
                lo, hi = max(0, site - 8), min(len(ca), site + 9)
                ca[lo:hi] += rng.normal(scale=1.5, size=(hi - lo, 3)).astype(np.float32)
        preds[cid] = (ca.astype(np.float32), composition_plddt(row.seq))
    return preds


# ------------------------------------------------------------------------------------------------ item construction
def test_item_counts_match_the_design():
    _, _, public, private = fresh_build()
    assert (private["control"] == "variant").sum() == 48
    counts = se.control_counts(public)
    assert counts == {"variant": 48, "wt": 12, "mask_site": 48, "mask_control": 144, "shuffle": 144}
    assert public["item_id"].is_unique and len(public) == len(private)


def test_masks_hide_the_site_and_three_controls_at_distance():
    base, wild, public, private = fresh_build()
    seqs = dict(zip(public["item_id"], public["seq"], strict=True))
    variant = private[private["control"] == "variant"].iloc[0]
    site = int(variant["position"])
    vseq = seqs[variant["item_id"]]
    p_seq = seqs[f"{variant['item_id']}-mask-p"]
    assert p_seq[site] == ft.MASK_CHAR and p_seq.count("X") == 1
    controls = [seqs[f"{variant['item_id']}-mask-q{k}"] for k in (1, 2, 3)]
    for c in controls:
        pos = [i for i, ch in enumerate(c) if ch == "X"]
        assert len(pos) == 1 and abs(pos[0] - site) >= 3
        assert len(c) == len(vseq) and all(c[i] == vseq[i] for i in range(len(c)) if i != pos[0])
    masked_at = (
        private.set_index("item_id")
        .loc[[f"{variant['item_id']}-mask-{w}" for w in ("p", "q1", "q2", "q3")], "masked_at"]
        .tolist()
    )
    assert masked_at[0] == site and all(abs(m - site) >= 3 for m in masked_at[1:])
    assert [
        seqs[f"{variant['item_id']}-mask-{w}"][int(m)]
        for w, m in zip(("p", "q1", "q2", "q3"), masked_at, strict=True)
    ] == ["X"] * 4


def test_shuffles_are_permutations_that_differ_enough():
    _, _, public, private = fresh_build()
    seqs = dict(zip(public["item_id"], public["seq"], strict=True))
    for row in private[private["control"] == "shuffle"].itertuples(index=False):
        base_seq = seqs[row.base_item_id]
        s = seqs[row.item_id]
        assert sorted(s) == sorted(base_seq)
        changed = sum(a != b for a, b in zip(s, base_seq, strict=True)) / len(s)
        assert changed >= ft.MIN_CHANGED


def test_build_refuses_a_variant_that_is_not_its_mutation():
    base, wild = make_base()
    bad = base.copy()
    i = bad.index[bad["kind"] == "broken"][0]
    bad.at[i, "seq"] = bad.at[i, "seq"][::-1]
    with pytest.raises(se.StructError):
        se.build_items(bad, wild)


def test_null_outcomes_tie_on_every_pair_and_a_bad_pairing_is_caught():
    _, _, _, private = fresh_build()
    pairs = se.pair_table(private)
    assert np.all(se.null_outcomes(pairs) == 0.5)
    broken = pairs.copy()
    broken.loc[broken.index[0], "mut_brk"] = "A1W"
    with pytest.raises(se.StructError):
        se.null_outcomes(broken)


def test_floor_domains_are_deterministic_and_sorted():
    doms = [f"D{d:03d}.pdb" for d in range(100)]
    a = se.floor_domains(doms)
    assert a == se.floor_domains(list(reversed(doms)))
    assert len(a) == se.N_FLOOR_WT == 20 and a == sorted(a)


# ------------------------------------------------------------------------------------------------ readouts
def test_local_window_is_clipped_at_the_ends():
    plddt = np.arange(10, dtype=float)
    ca = np.zeros((10, 3))
    assert se.variant_readouts(ca, plddt, 0)["local_plddt"] == pytest.approx(plddt[:9].mean())
    assert se.variant_readouts(ca, plddt, 9)["local_plddt"] == pytest.approx(plddt[1:].mean())
    assert "local_plddt" not in se.variant_readouts(ca, plddt, None)


def test_a_masked_residue_is_left_out_whatever_pLDDT_the_engine_gives_it():
    ca = np.zeros((20, 3))
    plddt = np.full(20, 80.0)
    plddt[10] = np.nan  # ESMFold: an X residue has no atoms, so no pLDDT
    assert se.variant_readouts(ca, plddt, 10, masked=10)["local_plddt"] == pytest.approx(80.0)
    plddt[10] = 5.0  # cf-ef2 gives the X a pLDDT; it must not move the readout either
    assert se.variant_readouts(ca, plddt, 10, masked=10)["local_plddt"] == pytest.approx(80.0)
    assert se.variant_readouts(ca, plddt, 10)["local_plddt"] < 80.0
    with pytest.raises(se.StructError):
        se.variant_readouts(ca, np.full(20, np.nan), 10)


def test_wt_response_is_invariant_to_a_rigid_motion_and_zero_for_identical_structures():
    wt = fake_coords("ACDEFGHIKLMNPQRSTV", 3)
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1.0]])
    moved = wt @ rot + np.array([5.0, -3.0, 2.0])
    r = se.wt_relative_readouts(moved.astype(np.float32), wt, site=8)
    assert r["local_disp"] == pytest.approx(0.0, abs=1e-3)
    assert r["tm"] == pytest.approx(1.0, abs=1e-3) and r["lddt"] == pytest.approx(1.0, abs=1e-6)
    same = se.wt_relative_readouts(wt, wt, site=8)
    assert same["global_rmsd"] == pytest.approx(0.0, abs=1e-4)
    bumped = wt.copy()
    bumped[8:] += np.array([2.0, 0.0, 0.0], dtype=np.float32)
    assert se.wt_relative_readouts(bumped, wt, site=8)["local_disp"] > 0.5
    assert se.wt_response_score(se.wt_relative_readouts(bumped, wt, 8)) < 0


def test_pdb_parser_reads_ca_and_scales_plddt():
    def atom(i, x, b):
        return f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00{b:6.2f}           C"

    text = "\n".join([atom(1, 0.0, 0.9), atom(2, 3.8, 0.5), "END"])
    ca, plddt = se.parse_pdb_ca(text, 2)
    assert plddt.tolist() == pytest.approx([90.0, 50.0])
    assert ca[1, 0] == pytest.approx(3.8)
    text_100 = "\n".join([atom(1, 0.0, 90.0), atom(2, 3.8, 50.0)])
    assert se.parse_pdb_ca(text_100, 2)[1].tolist() == pytest.approx([90.0, 50.0])
    with pytest.raises(se.StructError):
        se.parse_pdb_ca(text_100, 3)


def test_consecutive_ca_check_refuses_a_broken_chain():
    ok = fake_coords("ACDEFGHIK", 1)
    assert 3.5 < se.check_consecutive_ca(ok) < 4.1
    with pytest.raises(se.StructError):
        se.check_consecutive_ca(ok * 2)


# ------------------------------------------------------------------------------------------------ pairs and tests
def test_pair_outcome_is_1_half_or_0_and_missing_scores_are_errors():
    _, _, _, private = fresh_build()
    pairs = se.pair_table(private)
    some = {i: 1.0 for i in set(pairs["id_tol"]) | set(pairs["id_brk"])}
    out = se.pair_outcomes(pairs, some)
    assert set(out["outcome"]) == {0.5}
    some.pop(pairs["id_tol"].iloc[0])
    with pytest.raises(se.StructError):
        se.pair_outcomes(pairs, some)


def test_holm_over_the_primary_family_and_the_accuracy_row_are_consistent():
    rows = [{"name": "a", "p": 0.001}, {"name": "b", "p": 0.2}]
    for r, v in zip(rows, se.stats.holm([x["p"] for x in rows]), strict=True):
        r["p_holm"] = float(v)
    assert rows[0]["p_holm"] == pytest.approx(0.002) and rows[1]["p_holm"] == pytest.approx(0.2)
    outcomes = pd.DataFrame(
        {
            "pair_id": [f"p{i}" for i in range(8)],
            "unit_corrected": ["u0"] * 4 + ["u1"] * 4,
            "unit": ["c0"] * 8,
            "outcome": [1, 1, 1, 0.5, 1, 1, 0, 1],
        }
    )
    row = se.accuracy_row(outcomes, "unit_corrected", {"name": "x"}, n_boot=200, seed=0, n_mc=2000)
    assert row["n_units"] == 2 and row["accuracy"] == pytest.approx(np.mean(outcomes["outcome"]))
    assert row["ties"] == 1


# ------------------------------------------------------------------------------------------------ reading rules
def _row(lo, hi, **kw):
    return dict(ci_low=lo, ci_high=hi, **kw)


def test_reading_engines_read_the_substitution():
    verdict = se.reading(
        primary=_row(0.6, 0.8, p_holm=0.001),
        variant_only=_row(0.85, 0.95),
        paired_diff=_row(0.01, 0.2),
        shuffle_delta=_row(-0.3, -0.15),
        shuffle_reading="order is needed",
        masking=_row(0.0, 0.2),
    )
    assert verdict == "engines read the substitution"


def test_reading_engines_do_not_when_the_primary_interval_includes_chance():
    verdict = se.reading(
        primary=_row(0.45, 0.6, p_holm=0.5),
        variant_only=_row(0.85, 0.95),
        paired_diff=_row(-0.4, -0.2),
        shuffle_delta=_row(-0.1, 0.0),
        shuffle_reading="not decided",
        masking=_row(-0.1, 0.1),
    )
    assert verdict == "engines do not"


def test_reading_engines_do_not_when_below_the_variant_only_readout():
    verdict = se.reading(
        primary=_row(0.2, 0.4, p_holm=0.001),
        variant_only=_row(0.85, 0.95),
        paired_diff=_row(-0.6, -0.4),
        shuffle_delta=_row(-0.1, 0.0),
        shuffle_reading="not decided",
        masking=_row(-0.1, 0.1),
    )
    assert verdict == "engines do not"


def test_reading_composition_only_and_not_decided():
    comp = se.reading(
        primary=_row(0.6, 0.8, p_holm=0.001),
        variant_only=_row(0.5, 0.9),
        paired_diff=_row(-0.1, 0.1),
        shuffle_delta=_row(-0.05, 0.02),
        shuffle_reading="composition suffices",
        masking=_row(-0.05, 0.1),
    )
    assert comp == "composition only"
    undecided = se.reading(
        primary=_row(0.6, 0.8, p_holm=0.001),
        variant_only=_row(0.5, 0.9),
        paired_diff=_row(-0.1, 0.1),
        shuffle_delta=_row(-0.05, 0.02),
        shuffle_reading="composition suffices",
        masking=_row(0.1, 0.3),
    )
    assert undecided == "not decided"


def test_composition_margin_is_the_registered_one():
    assert se.COMPOSITION_MARGIN == 0.10 and se.ALPHA == 0.05
    assert se.N_BOOT == 10000 and se.SEED == 0 and se.N_MC == 200000


def test_floor_row_resolved_only_above_the_95th_percentile():
    floor = np.linspace(0.0, 0.1, 20)
    assert se.floor_row(np.full(10, 0.5), floor, {})["reading"] == "resolved"
    assert se.floor_row(np.full(10, 0.01), floor, {})["reading"] == "not resolved"


# ------------------------------------------------------------------------------------------------ end to end
def test_end_to_end_on_a_synthetic_engine_that_ignores_the_substitution():
    _, _, public, private = fresh_build(n_domains=24, seed=5)
    preds = synthetic_engine(public, private, mode="composition")
    wt_ids = set(private.loc[private["control"] == "wt", "item_id"])
    floor = {"repeat": {k: v for k, v in preds.items() if k in wt_ids}}
    tables = se.analyse(private, {"esmfold": preds}, floor=floor, n_boot=500, n_mc=4000)
    acc = tables["struct_accuracy"]
    wt_primary = acc[(acc["name"] == "esmfold_wt_response|unit_corrected")].iloc[0]
    assert wt_primary["accuracy"] == pytest.approx(0.5) and wt_primary["ties"] == wt_primary["n_pairs"]
    verdict = tables["struct_verdict"].iloc[0]
    assert verdict["verdict"] == "engines do not"
    assert tables["struct_null"]["n_ties_at_0.5"].iloc[0] == len(se.pair_table(private))
    assert set(tables["struct_controls"]["test"]) == {"masking", "shuffle accuracy", "shuffle change"}
    assert not tables["struct_floor"].empty


def test_end_to_end_engine_with_structural_response_has_accuracy_above_chance():
    _, _, public, private = fresh_build(n_domains=24, seed=7)
    preds = synthetic_engine(public, private, mode="reads")
    tables = se.analyse(private, {"esmfold": preds}, n_boot=500, n_mc=4000)
    acc = tables["struct_accuracy"]
    wt_primary = acc[(acc["name"] == "esmfold_wt_response|unit_corrected")].iloc[0]
    assert wt_primary["accuracy"] > 0.9
    assert wt_primary["ci_low"] > 0.5
    assert tables["struct_verdict"].iloc[0]["verdict"] in se.VERDICTS


def test_engine_without_controls_is_reported_as_not_decided():
    _, _, public, private = fresh_build(n_domains=24, seed=9)
    preds = synthetic_engine(public, private, mode="composition")
    only_base = {
        k: v
        for k, v in preds.items()
        if k in set(private.loc[private["control"].isin(["variant", "wt"]), "item_id"])
    }
    tables = se.analyse(private, {"cfef2": only_base}, n_boot=300, n_mc=2000)
    verdict = tables["struct_verdict"].iloc[0]
    assert verdict["verdict"] == "not decided" and "not run" in verdict["reason"]
    assert not math.isnan(tables["struct_accuracy"]["accuracy"].iloc[0])


def test_analysis_script_end_to_end_from_files(tmp_path):
    """The script path the cluster uses: a private CSV, prediction npz files (ESMFold and a floor setting), tables written."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "analyze_struct_engines",
        Path(__file__).resolve().parents[1] / "steps" / "analyze_struct_engines.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    _, _, public, private = fresh_build(n_domains=24, seed=11)
    preds = synthetic_engine(public, private, mode="composition")
    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    private_path = tmp_path / "items_struct_private.csv"
    private.to_csv(private_path, index=False)
    arrays = {}
    for cid, (ca, plddt) in preds.items():
        arrays[f"ca_{cid}"] = ca
        arrays[f"plddt_{cid}"] = plddt
    np.savez(pred_dir / "pred_esmfold_default.npz", **arrays)
    wt_ids = set(private.loc[private["control"] == "wt", "item_id"])
    np.savez(
        pred_dir / "pred_esmfold_repeat.npz",
        **{k: v for k, v in arrays.items() if k.split("_", 1)[1] in wt_ids},
    )
    out_dir = tmp_path / "tables"
    code = script.main(
        [
            "--private",
            str(private_path),
            "--pred-dir",
            str(pred_dir),
            "--out-dir",
            str(out_dir),
            "--n-boot",
            "300",
            "--n-mc",
            "2000",
        ]
    )
    assert code == 0
    for name in (
        "struct_accuracy",
        "struct_paired",
        "struct_controls",
        "struct_verdict",
        "struct_floor",
        "struct_null",
        "struct_counts",
        "struct_pairs",
    ):
        assert (out_dir / f"{name}.csv").exists(), name
    verdict = pd.read_csv(out_dir / "struct_verdict.csv")
    assert verdict["verdict"].iloc[0] == "engines do not"
    assert "composition" not in " ".join(verdict["verdict"].astype(str))
