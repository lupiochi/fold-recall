"""Offline tests of the reusable logic of the EXPLORATORY analysis B2 (steps/analyze_b2_burial.py): mutation
parsing, the position mapping and its checks, the burial rule and its bins, the subset difference, the
within-domain statistics, and the solvent-accessible surface on synthetic structures. No network, key, GPU or data."""

import importlib.util
import math
import pathlib

import numpy as np
import pandas as pd
import pytest

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "steps"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b2 = _load("analyze_b2_burial")
AA20 = "ACDEFGHIKLMNPQRSTVWY"


# ------------------------------------------------------------------------------------------- residues
def test_parse_mutation_and_hydrophobic_to_polar():
    assert b2.parse_mutation("L12Y") == ("L", 12, "Y")
    for bad in ("L12", "12Y", "LY", "L1.5Y", "l12y"):
        with pytest.raises(ValueError):
            b2.parse_mutation(bad)
    assert (
        b2.hydrophobic_to_polar("L", "D")
        and b2.hydrophobic_to_polar("A", "K")
        and b2.hydrophobic_to_polar("W", "S")
    )
    assert not b2.hydrophobic_to_polar("L", "A")  # hydrophobic to hydrophobic
    assert not b2.hydrophobic_to_polar("S", "D")  # polar to charged
    assert not b2.hydrophobic_to_polar("G", "D") and not b2.hydrophobic_to_polar(
        "L", "P"
    )  # Gly, Pro: neither


def test_max_asa_is_the_tien_2013_table_of_biopython():
    assert sorted(b2.MAX_ASA) == sorted(AA20)
    dssp = pytest.importorskip("Bio.PDB.DSSP")
    from foldrecall.structure import THREE_TO_ONE

    wilke = {THREE_TO_ONE[k]: v for k, v in dssp.residue_max_acc["Wilke"].items() if k in THREE_TO_ONE}
    assert all(b2.MAX_ASA[a] == pytest.approx(wilke[a]) for a in AA20)


# ------------------------------------------------------------------------------------------- positions
WT = "MKTAYGLLEV"


def test_position_record_exact_structure():
    sasa = np.arange(10) * 10.0
    ss3 = "CHHHHHHHEC"
    r = b2.position_record("A4V", WT, WT, sasa, ss3)
    assert r["status"] == "ok" and r["struct_residue"] == "A" and r["ss3"] == "H" and not r["h2p"]
    assert b2.position_record("A4Y", WT, WT, sasa, ss3)["h2p"]  # Y is polar in the A5 classes
    assert r["sasa"] == 30.0 and r["rsa"] == pytest.approx(30.0 / 129.0)
    r = b2.position_record("L7D", WT, WT, sasa, ss3)
    assert r["status"] == "ok" and r["h2p"] and r["rsa"] == pytest.approx(60.0 / 201.0)
    r = b2.position_record("V10K", WT, WT, sasa, ss3)
    assert r["ss3"] == "C" and r["rsa"] == pytest.approx(90.0 / 174.0)


def test_position_record_reports_every_failure_with_a_reason():
    sasa, ss3 = np.ones(10), "C" * 10
    assert (
        b2.position_record("K4Y", WT, WT, sasa, ss3)["status"]
        == "mutation names a residue that is not the wild type's"
    )
    assert (
        b2.position_record("A11Y", WT, WT, sasa, ss3)["status"] == "position outside the wild-type sequence"
    )
    changed = WT[:4] + "F" + WT[5:]  # the structure carries F where the wild type has Y
    r = b2.position_record("Y5A", WT, changed, sasa, ss3)
    assert r["status"] == "structure residue differs from the wild-type residue" and math.isnan(r["rsa"])
    assert r["struct_residue"] == "F"


def test_position_record_shorter_and_longer_structures():
    # structure covers wild-type positions 3-8 only (load_backbone: wt_offset 2)
    chain = WT[2:8]
    sasa = np.array([5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    assert (
        b2.position_record("M1A", WT, chain, sasa, "C" * 6, wt_offset=2)["status"]
        == "position not covered by the structure"
    )
    assert (
        b2.position_record("E9A", WT, chain, sasa, "C" * 6, wt_offset=2)["status"]
        == "position not covered by the structure"
    )
    r = b2.position_record("T3A", WT, chain, sasa, "C" * 6, wt_offset=2)
    assert r["status"] == "ok" and r["sasa"] == 5.0
    # structure has two extra residues in front (load_backbone: cropped_from 2, ss3 of the cropped backbone)
    chain = "GS" + WT
    sasa = np.arange(12) * 1.0
    r = b2.position_record("K2A", WT, chain, sasa, "C" * 10, cropped_from=2)
    assert r["status"] == "ok" and r["struct_residue"] == "K" and r["sasa"] == 3.0


# ------------------------------------------------------------------------------------------- pairs
def test_burial_rule_scores_status_and_pattern():
    t = [0.5, 0.1, 0.3, np.nan, 0.0]
    b = [0.1, 0.5, 0.3, 0.2, 0.0]
    assert b2.burial_rule_scores(t, b).tolist() == [1.0, 0.0, 0.5, 0.5, 0.5]
    gap = np.array(t) - np.array(b)
    assert b2.rule_status(gap).tolist() == ["right", "wrong", "tie", "unscorable", "tie"]
    pat = b2.h2p_pattern([True, True, False, False], [True, False, True, False])
    assert pat.tolist() == ["both", "broken only", "tolerated only", "neither"]


def test_gap_tertiles():
    lab, cuts = b2.gap_tertiles([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan])
    assert lab.tolist() == ["low", "low", "mid", "mid", "high", "high", "unscorable"]
    assert cuts == pytest.approx(np.quantile([1, 2, 3, 4, 5, 6], [1 / 3, 2 / 3]).tolist())
    lab, cuts = b2.gap_tertiles([np.nan, np.nan])
    assert lab.tolist() == ["unscorable", "unscorable"] and all(math.isnan(c) for c in cuts)


# ------------------------------------------------------------------------------------------- statistics
def test_subset_difference_unit_weighting_and_degenerate_interval():
    # unit a: two pairs inside (1, 1) and one outside (0); unit b: one inside (0), one outside (0); unit c only outside
    values = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    units = np.array(["a", "a", "a", "b", "b", "c"])
    mask = np.array([True, True, False, True, False, False])
    d = b2.subset_difference(values, units, mask, n_boot=500)
    assert d["mean_in"] == pytest.approx((1.0 + 0.0) / 2)  # units a and b, one value each
    assert d["mean_out"] == pytest.approx((0.0 + 0.0 + 1.0) / 3)  # units a, b, c
    assert d["diff"] == pytest.approx(0.5 - 1 / 3)
    assert d["n_units_in"] == 2 and d["n_units_out"] == 3
    assert d["ci_low"] <= d["diff"] <= d["ci_high"]
    assert b2.subset_difference(values, units, mask, n_boot=500) == d  # seeded, deterministic
    same = b2.subset_difference(
        np.tile([1.0, 0.0], 4), np.repeat(["u1", "u2", "u3", "u4"], 2), np.tile([True, False], 4), n_boot=200
    )
    assert (same["diff"], same["ci_low"], same["ci_high"]) == (1.0, 1.0, 1.0)


def test_subset_difference_counts_resamples_without_one_kind():
    values = np.array([1.0, 0.0, 0.0])
    units = np.array(["a", "b", "c"])
    d = b2.subset_difference(values, units, np.array([True, False, False]), n_boot=400)
    assert d["n_boot_empty"] > 0 and np.isfinite(d["ci_low"])  # about (2/3)^3 of draws miss unit a
    e = b2.subset_difference(values, units, np.zeros(3, bool), n_boot=10)
    assert math.isnan(e["diff"]) and e["n_units_in"] == 0


def test_spearman_spread_and_empty_summary():
    assert b2.spearman([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert b2.spearman([1, 2, 3, np.nan], [3, 2, 1, 0]) == pytest.approx(-1.0)  # missing pair dropped
    assert math.isnan(b2.spearman([1, 1, 1, 1], [1, 2, 3, 4]))  # constant
    assert math.isnan(b2.spearman([1, 2, np.nan], [1, 2, 3]))  # fewer than 3 values
    s = b2.spread([4.0, 1.0, 3.0, 2.0, np.nan])
    assert s["n"] == 4 and s["median"] == 2.5 and s["min"] == 1.0 and s["max"] == 4.0
    assert b2.spread([])["n"] == 0
    e = b2.summary_or_empty(np.array([]), np.array([]))
    assert e["n_pairs"] == 0 and e["n_units"] == 0 and math.isnan(e["mean"])
    from foldrecall import stats

    v, u = np.array([1.0, 0.0, 1.0, 1.0]), np.array(["a", "a", "b", "c"])
    assert b2.summary_or_empty(v, u) == stats.summary_row(v, u)


def test_same_label_concordance():
    f = pd.DataFrame(
        {
            "domain": ["D"] * 4 + ["E"] * 4 + ["F"],
            "unit": ["u"] * 4 + ["v"] * 4 + ["w"],
            "kind": ["broken", "broken", "tolerated", "tolerated"] * 2 + ["broken"],
            "rsa": [0.1, 0.3, 0.5, 0.9, 0.2, 0.2, 0.4, 0.6, 0.1],
            "score": [0.2, 0.4, 0.9, 0.7, 0.1, 0.5, np.nan, 0.6, 0.5],
        }
    )
    c = b2.same_label_concordance(f, "score").set_index(["domain", "kind"])["concordant"]
    assert c[("D", "broken")] == 1.0  # more exposed broken variant rated higher
    assert c[("D", "tolerated")] == 0.0  # more exposed tolerated variant rated lower
    assert c[("E", "broken")] == 0.5  # RSA tie
    assert c[("E", "tolerated")] == 0.5  # missing score
    assert ("F", "broken") not in c.index  # a single item has nothing to compare


# ------------------------------------------------------------------------------------- surface (Biopython)
# One alanine in a local frame (Angstrom): N, CA, C, O, CB and one hydrogen on N.
ALA = {
    "N": (-1.2, 0.6, 0.0),
    "CA": (0.0, 0.0, 0.0),
    "C": (1.2, 0.7, 0.0),
    "O": (1.3, 1.9, 0.0),
    "CB": (0.0, -0.8, 1.3),
}
H_ON_N = ("H", (-1.9, 0.0, 0.0))


def _write_ala_chain(path, centres, with_h=False):
    lines, serial = [], 1
    for k, x0 in enumerate(centres):
        atoms = list(ALA.items()) + ([H_ON_N] if with_h else [])
        for name, (x, y, z) in atoms:
            lines.append(
                f"ATOM  {serial:5d}  {name:<3s} ALA A{k + 1:4d}    "
                f"{x + x0:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {name[0]}"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def test_chain_sasa_isolated_residues_hydrogens_and_burial(tmp_path):
    pytest.importorskip("Bio.PDB.SASA")
    from foldrecall import structure

    far = tmp_path / "far.pdb"
    _write_ala_chain(far, [0.0, 40.0, 80.0])
    seq, sasa = b2.chain_sasa(far)
    assert seq == "AAA" == structure.load_backbone(far).seq
    assert np.allclose(sasa, sasa[0]) and sasa[0] > 50.0  # identical isolated residues, all exposed
    far_h = tmp_path / "far_h.pdb"
    _write_ala_chain(far_h, [0.0, 40.0, 80.0], with_h=True)
    assert np.allclose(b2.chain_sasa(far_h)[1], sasa)  # hydrogens are removed before the surface
    packed = tmp_path / "packed.pdb"
    _write_ala_chain(packed, [0.0, 3.8, 7.6])
    _, s2 = b2.chain_sasa(packed)
    assert s2[1] < s2[0] and s2[1] < s2[2] and s2[1] < 0.8 * sasa[1]  # the middle residue is the most buried
    r = b2.position_record("A2D", "AAA", seq, s2, "CCC")
    assert r["status"] == "ok" and r["h2p"] and r["rsa"] == pytest.approx(s2[1] / 129.0)
