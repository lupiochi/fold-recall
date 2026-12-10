"""Tests for steps/build_p3_afdb.py: pure functions only, no network, no GPU, no mmseqs."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_p3_afdb", ROOT / "steps" / "build_p3_afdb.py")
afdb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(afdb)


def test_parse_member_name_accepts_afdb_names_and_rejects_others():
    assert afdb.parse_member_name("AF-P12345-F1-model_v6.pdb") == ("P12345", 1, 6)
    assert afdb.parse_member_name("some/dir/AF-A0A0B4-F2-model_v6.pdb") == ("A0A0B4", 2, 6)
    assert afdb.parse_member_name("AF-P12345-F1-model_v6.cif") is None
    assert afdb.parse_member_name("readme.txt") is None


def test_mask_plddt_sets_nan_only_below_threshold_and_keeps_input():
    ca = np.arange(12, dtype=np.float32).reshape(4, 3)
    plddt = np.array([90.0, 69.99, 70.0, 10.0])
    out = afdb.mask_plddt(ca, plddt)
    assert out.dtype == np.float32
    assert np.array_equal(out[0], ca[0]) and np.array_equal(out[2], ca[2])
    assert np.isnan(out[1]).all() and np.isnan(out[3]).all()
    assert not np.isnan(ca).any(), "input must not be modified"


def test_resolved_share_counts_residues_at_or_above_threshold():
    assert afdb.resolved_share([70.0, 69.9, 95.0, 50.0]) == pytest.approx(0.5)
    assert afdb.resolved_share([]) == 0.0


@pytest.mark.parametrize("length,expected", [(29, "length"), (30, "kept"), (256, "kept"), (257, "length")])
def test_length_bounds_are_inclusive_30_to_256(length, expected):
    seq = "A" * length
    assert afdb.chain_verdict(seq, [90.0] * length) == expected


def test_chain_verdict_rejects_nonstandard_and_low_mean_plddt():
    assert afdb.chain_verdict("A" * 39 + "X", [90.0] * 40) == "nonstandard"
    assert afdb.chain_verdict("A" * 40, [69.0] * 40) == "mean_plddt"
    # mean >= 70 is kept even if many residues are below 70 (they are masked, not dropped)
    plddt = [95.0] * 30 + [40.0] * 10
    assert afdb.chain_verdict("A" * 40, plddt) == "kept"
    assert afdb.resolved_share(plddt) == pytest.approx(0.75)


def test_counted_relative_rule_is_evalue_and_either_coverage():
    assert afdb.is_counted_relative(1e-3, 0.5, 0.0)  # 50% of the query
    assert afdb.is_counted_relative(1e-5, 0.1, 0.5)  # 50% of the candidate
    assert not afdb.is_counted_relative(1.1e-3, 0.9, 0.9)  # E too large
    assert not afdb.is_counted_relative(1e-10, 0.49, 0.49)  # both coverages below 50%


def test_removed_from_m8_keeps_only_counted_hits_and_best_row_per_target():
    rows = [
        {
            "query": "val1",
            "target": "P1",
            "evalue": "1e-4",
            "qcov": "0.2",
            "tcov": "0.6",
            "pident": "40",
            "split": "val",
        },
        {
            "query": "test1",
            "target": "P1",
            "evalue": "1e-8",
            "qcov": "0.9",
            "tcov": "0.9",
            "pident": "80",
            "split": "test",
        },
        {
            "query": "test2",
            "target": "P2",
            "evalue": "0.5",
            "qcov": "0.9",
            "tcov": "0.9",
            "pident": "30",
            "split": "test",
        },
        {
            "query": "val2",
            "target": "P3",
            "evalue": "1e-6",
            "qcov": "0.1",
            "tcov": "0.2",
            "pident": "35",
            "split": "val",
        },
    ]
    best = afdb.removed_from_m8(rows)
    assert set(best) == {"P1"}
    assert best["P1"]["query"] == "test1"


def test_cluster_reps_counts_members_including_the_representative():
    pairs = [("A", "A"), ("A", "B"), ("A", "C"), ("D", "D")]
    assert afdb.cluster_reps(pairs) == {"A": 3, "D": 1}


def test_chain_id_is_zero_padded_and_length_quantiles():
    assert afdb.chain_id(0) == "afdb00000"
    assert afdb.chain_id(123456) == "afdb123456"
    q = afdb.length_quantiles([10, 20, 30, 40, 50])
    assert q["median"] == 30 and q["min"] == 10 and q["max"] == 50 and q["n"] == 5
    assert afdb.length_quantiles([]) == {}


def test_sha256_text_is_stable():
    assert afdb.sha256_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


PDB_TEXT = """\
ATOM      1  N   MET A   1      11.104  13.207  10.000  1.00 90.50           N
ATOM      2  CA  MET A   1      12.000  13.000  10.000  1.00 90.50           C
ATOM      3  CA  GLY A   2      13.000  14.000  10.500  1.00 50.25           C
END
"""


def test_read_model_extracts_sequence_ca_and_plddt_from_pdb_text():
    pytest.importorskip("gemmi")
    got = afdb.read_model(PDB_TEXT)
    assert isinstance(got, tuple)
    seq, ca, pl = got
    assert seq == "MG"
    assert ca.shape == (2, 3) and ca.dtype == np.float32
    assert np.allclose(pl, [90.5, 50.25], atol=1e-3)


def test_member_name_accepts_gzipped_pdb_as_shipped_by_ebi():
    assert afdb.parse_member_name("AF-A0A009IHW8-F1-model_v6.pdb.gz") == ("A0A009IHW8", 1, 6)


def test_parse_member_reads_gzipped_pdb_text():
    pytest.importorskip("gemmi")
    import gzip

    payload = gzip.compress(PDB_TEXT.encode())
    reason, acc, rec = afdb.parse_member(("AF-P00004-F1-model_v6.pdb.gz", payload))
    assert (reason, acc) == ("length", "P00004") and rec is None


def test_parse_member_drops_fragments_without_reading_them():
    reason, acc, rec = afdb.parse_member(("AF-P00001-F2-model_v6.pdb", b"not a pdb"))
    assert (reason, acc, rec) == ("fragment", "P00001", None)


def test_parse_member_rejects_bad_name_and_keeps_a_good_chain():
    pytest.importorskip("gemmi")
    reason, acc, rec = afdb.parse_member(("weird.pdb", b""))
    assert reason == "bad_name" and rec is None
    # 2-residue chain is below the 30-residue minimum
    reason, acc, rec = afdb.parse_member(("AF-P00002-F1-model_v6.pdb", PDB_TEXT.encode()))
    assert (reason, acc) == ("length", "P00002") and rec is None


def test_parse_member_keeps_long_confident_chain_with_masking():
    pytest.importorskip("gemmi")
    lines = []
    for i in range(1, 41):
        b = 95.0 if i <= 30 else 60.0
        lines.append(
            f"ATOM  {i:5d}  CA  ALA A{i:4d}    {i * 3.8:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00{b:6.2f}           C"
        )
    reason, acc, rec = afdb.parse_member(
        ("AF-P00003-F1-model_v6.pdb", ("\n".join(lines) + "\nEND\n").encode())
    )
    assert reason == "kept" and acc == "P00003"
    assert rec["length"] == 40 and rec["seq"] == "A" * 40
    assert rec["resolved_share"] == pytest.approx(0.75)
    assert not np.isnan(rec["ca"][:30]).any()
    assert np.isnan(rec["ca"][30:]).all()
    assert math.isclose(rec["mean_plddt"], (95 * 30 + 60 * 10) / 40, abs_tol=0.01)
