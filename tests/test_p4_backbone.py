"""Tests for steps/p4_build_backbone.py: synthetic mmCIF and PDB strings, gemmi as the parser, no network, no cluster."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import gemmi
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "steps" / "p4_build_backbone.py"
spec = importlib.util.spec_from_file_location("p4_build_backbone", SCRIPT)
bb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bb)

ENTITY = """data_TEST
loop_
_entity.id
_entity.type
1 polymer
loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.pdbx_seq_one_letter_code
1 'polypeptide(L)' 'AG'
"""

CIF_HEAD = """loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
"""


def cif_chain(atoms) -> gemmi.Chain:
    """atoms: (atom name, altloc or '.', residue name, label_seq_id, (x, y, z)). Returns the one chain of the model."""
    lines = []
    for serial, (name, alt, comp, seq, (x, y, z)) in enumerate(atoms, start=1):
        element = name[0]
        lines.append(
            f"ATOM {serial} {element} {name} {alt} {comp} A 1 {seq} {seq} ? {x} {y} {z} 1.00 50.00 1"
        )
    doc = gemmi.cif.read_string(ENTITY + CIF_HEAD + "\n".join(lines) + "\n")
    structure = gemmi.make_structure_from_block(doc.sole_block())
    return structure[0][0]


def residue_atoms(seq: int, comp: str, base: float, alt: str = ".") -> list:
    return [
        ("N", alt, comp, seq, (base, 0.0, 0.0)),
        ("CA", alt, comp, seq, (base, 1.0, 0.0)),
        ("C", alt, comp, seq, (base, 2.0, 0.0)),
    ]


def test_full_residues_keep_n_ca_c_in_order():
    atoms = residue_atoms(1, "ALA", 1.0) + residue_atoms(2, "GLY", 2.0)
    coords, orphans = bb.backbone_of_chain(cif_chain(atoms), "AG")
    assert coords.shape == (2, 3, 3) and coords.dtype == np.float32
    np.testing.assert_allclose(coords[0], [[1, 0, 0], [1, 1, 0], [1, 2, 0]])
    np.testing.assert_allclose(coords[1], [[2, 0, 0], [2, 1, 0], [2, 2, 0]])
    assert orphans == 0


def test_ca_altloc_rule_takes_blank_or_a_and_not_b():
    atoms = [
        ("N", ".", "ALA", 1, (1, 0, 0)),
        ("CA", "A", "ALA", 1, (1, 1, 0)),
        ("CA", "B", "ALA", 1, (9, 9, 9)),
        ("C", "B", "ALA", 1, (1, 2, 0)),
    ]
    coords, _ = bb.backbone_of_chain(cif_chain(atoms), "A")
    np.testing.assert_allclose(coords[0, 1], [1, 1, 0])  # altloc A, not B
    assert np.isnan(coords[0, 2]).all()  # C only in altloc B: not kept, as for CA


def test_missing_n_stays_nan_and_ca_is_kept():
    atoms = [("CA", ".", "ALA", 1, (1, 1, 0)), ("C", ".", "ALA", 1, (1, 2, 0))]
    coords, orphans = bb.backbone_of_chain(cif_chain(atoms), "A")
    assert np.isnan(coords[0, 0]).all()
    np.testing.assert_allclose(coords[0, 1], [1, 1, 0])
    np.testing.assert_allclose(coords[0, 2], [1, 2, 0])
    assert orphans == 0
    summary = bb.summary({"c": coords})
    assert summary["CA_without_N"] == 1 and summary["CA_without_C"] == 0 and summary["CA_without_N_or_C"] == 1


def test_residue_without_ca_is_fully_nan_and_counted_as_orphan():
    atoms = [("N", ".", "ALA", 1, (1, 0, 0)), ("C", ".", "ALA", 1, (1, 2, 0))] + residue_atoms(2, "GLY", 2.0)
    coords, orphans = bb.backbone_of_chain(cif_chain(atoms), "AG")
    assert np.isnan(coords[0]).all()
    np.testing.assert_allclose(coords[1, 1], [2, 1, 0])
    assert orphans == 1
    summary = bb.summary({"c": coords})
    assert summary["residues_without_CA"] == 1 and summary["NC_present_without_CA"] == 0


def test_residue_index_comes_from_label_seq_id_minus_one():
    atoms = residue_atoms(2, "GLY", 2.0)  # label_seq 2 is the second residue
    coords, _ = bb.backbone_of_chain(cif_chain(atoms), "AG")
    assert np.isnan(coords[0]).all()
    np.testing.assert_allclose(coords[1, 1], [2, 1, 0])


def test_microheterogeneity_is_rejected():
    atoms = residue_atoms(1, "SER", 1.0) + residue_atoms(1, "THR", 5.0, alt=".")
    with pytest.raises(bb.ChainRejected, match="microheterogeneity"):
        bb.backbone_of_chain(cif_chain(atoms), "S")


def test_read_pdb_entry_like_helpers_reject_bad_input():
    with pytest.raises(bb.ChainRejected, match="nonstandard"):
        bb.afdb_model(pdb_text([("CA", "UNK", 1, (1.0, 1.0, 0.0), 80.0)]))


def pdb_text(atoms) -> str:
    """atoms: (atom name, residue name, residue number, (x, y, z), B-factor) tuples, written as PDB ATOM records."""
    return "".join(
        f"ATOM  {serial:5d} {name:<4s} {comp:>3s} A{num:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{b:6.2f}"
        f"          {name[0]:>2s}\n"
        for serial, (name, comp, num, (x, y, z), b) in enumerate(atoms, start=1)
    )


def test_afdb_model_masks_all_three_atoms_below_plddt():
    text = pdb_text(
        [
            ("N", "ALA", 1, (1.0, 0.0, 0.0), 90.0),
            ("CA", "ALA", 1, (1.0, 1.0, 0.0), 90.0),
            ("C", "ALA", 1, (1.0, 2.0, 0.0), 90.0),
            ("N", "GLY", 2, (2.0, 0.0, 0.0), 40.0),
            ("CA", "GLY", 2, (2.0, 1.0, 0.0), 40.0),
            ("C", "GLY", 2, (2.0, 2.0, 0.0), 40.0),
        ]
    )
    seq, backbone, plddt = bb.afdb_model(text)
    assert seq == "AG"
    np.testing.assert_allclose(backbone[0], [[1, 0, 0], [1, 1, 0], [1, 2, 0]], atol=1e-3)
    assert np.isnan(backbone[1]).all()  # residue 2 below 70: N, CA, C all NaN
    np.testing.assert_allclose(plddt, [90.0, 40.0], atol=1e-4)


def test_afdb_model_rejects_residue_without_ca():
    text = pdb_text([("N", "ALA", 1, (1.0, 0.0, 0.0), 90.0), ("C", "ALA", 1, (1.0, 2.0, 0.0), 90.0)])
    with pytest.raises(bb.ChainRejected, match="no_CA"):
        bb.afdb_model(text)


def test_afdb_member_name_selects_fragment_and_version():
    assert bb.parse_member_name("AF-A0A023FDY8-F1-model_v6.pdb.gz") == ("A0A023FDY8", 1, 6)
    assert bb.parse_member_name("some/dir/AF-P12345-F2-model_v4.pdb") == ("P12345", 2, 4)
    assert bb.parse_member_name("README.txt") is None


def test_compare_ca_flags_nan_and_value_mismatches_and_passes_within_tolerance():
    old = np.array([[1.0, 1.0, 1.0], [np.nan, np.nan, np.nan], [2.0, 2.0, 2.0]], dtype=np.float32)
    new = np.full((3, 3, 3), np.nan, dtype=np.float32)
    new[0, 1] = [1.0, 1.0, 1.0 + 1e-4]  # within tolerance
    new[2, 1] = [2.0, 2.0, 2.0 + 1e-2]  # beyond 1e-3 A
    result = bb.compare_ca(old, new)
    assert result["nan_mismatch"] == 0  # NaN pattern agrees everywhere
    assert result["value_mismatch"] == 1
    assert result["compared"] == 6
    assert result["max_abs_diff"] == pytest.approx(1e-2, rel=1e-3)
    clean = bb.compare_ca(old, np.stack([np.stack([r, r, r]) for r in old]))
    assert clean["nan_mismatch"] == 0 and clean["value_mismatch"] == 0


def test_compare_ca_counts_a_finite_ca_where_old_is_nan():
    old = np.array([[np.nan, np.nan, np.nan]], dtype=np.float32)
    new = np.array([[[0, 0, 0], [1, 1, 1], [2, 2, 2]]], dtype=np.float32)
    assert bb.compare_ca(old, new)["nan_mismatch"] == 3


def test_afdb_outputs_keep_default_names_and_tag_other_pools():
    assert bb.afdb_outputs("afdb") == ("coords_bb_afdb.npz", "manifest.json")
    assert bb.afdb_outputs("afdb_big") == ("coords_bb_afdb_big.npz", "manifest_afdb_big.json")
    with pytest.raises(SystemExit):
        bb.afdb_outputs("../afdb")


def test_verify_on_a_named_afdb_pool_writes_its_own_manifest(tmp_path):
    import json

    p3, out = tmp_path / "p3", tmp_path / "bb"
    (p3 / "afdb_big").mkdir(parents=True)
    out.mkdir()
    (p3 / "afdb_big" / "chains_afdb.csv").write_text(
        "chain_id,uniprot,length,mean_plddt,resolved_share,c50,seq\nafdbB000000,P12345,2,90.0,1.0,1,AG\n"
    )
    ca = np.array([[1, 1, 0], [2, 1, 0]], dtype=np.float32)
    np.savez(p3 / "afdb_big" / "coords_afdb.npz", afdbB000000=ca)
    backbone = np.array(
        [[[1, 0, 0], [1, 1, 0], [1, 2, 0]], [[2, 0, 0], [2, 1, 0], [2, 2, 0]]], dtype=np.float32
    )
    np.savez(out / "coords_bb_afdb_big.npz", afdbB000000=backbone)
    assert bb.main(["verify", "--p3", str(p3), "--out", str(out), "--afdb-dir", "afdb_big"]) == 0
    manifest = json.loads((out / "manifest_afdb_big.json").read_text())
    verify = manifest["steps"]["verify"]
    assert verify["total_mismatches"] == 0 and set(verify["result"]) == {"afdb"}
    assert not (out / "manifest.json").exists()
