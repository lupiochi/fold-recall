"""Strict 30%-identity check: parsing, the two rules, unit-level flags (pure functions, no mmseqs)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "steps"))

import p4_strict30 as ps  # noqa: E402


def line(q, t, fident, alnlen, qcov, evalue=1e-10, qlen=200, tlen=180):
    return "\t".join(map(str, [q, t, fident, alnlen, qcov, 0.5, evalue, 100.0, qlen, tlen]))


def test_partial_domain_relative_fails_the_strict_rule_but_not_the_part3_rule():
    hits = ps.parse_m8([line("a", "PDBTRAIN__x", 0.62, 80, 0.30)])[
        "a"
    ]  # 62% identical over only 30% of the query
    s = ps.summarize(hits)
    assert s["le30_part3"] is True and s["le30_strict"] is False
    assert s["max_fident_any"] == 0.62 and s["max_fident_cov50"] == 0.0 and s["best_source"] == "pdb"


def test_no_hit_and_weak_hits_pass():
    assert ps.summarize([])["le30_strict"] is True
    weak = ps.parse_m8([line("a", "AFDB__P1", 0.25, 120, 0.9), line("a", "AFDB__P2", 0.55, 20, 0.1)])[
        "a"
    ]  # second one too short
    s = ps.summarize(weak)
    assert s["le30_strict"] is True and s["n_hits_ge30"] == 0 and s["max_fident_any"] == 0.25


def test_threshold_is_inclusive_and_e_value_is_applied():
    assert ps.summarize(ps.parse_m8([line("a", "PDBTRAIN__x", 0.30, 100, 0.8)])["a"])["le30_strict"] is False
    assert (
        ps.summarize(ps.parse_m8([line("a", "PDBTRAIN__x", 0.90, 100, 0.8, evalue=0.5)])["a"])["le30_strict"]
        is True
    )


def test_unit_passes_only_if_every_member_passes():
    rows = [{"c30": "u1", "k": True}, {"c30": "u1", "k": False}, {"c30": "u2", "k": True}]
    assert ps.unit_flags(rows, "k") == {"u1": False, "u2": True}


def test_fasta_round_trip(tmp_path):
    recs = [("a", "ACDE"), ("PDBTRAIN__b", "KLMN")]
    ps.write_fasta(tmp_path / "x.fa", recs)
    assert ps.read_fasta(tmp_path / "x.fa") == recs


def test_pdb_only_flag_and_afdb_relatives_are_separate():
    hits = ps.parse_m8(
        [line("a", "AFDB__P12345", 0.45, 90, 0.5), line("a", "PDBTRAIN__1abc_A", 0.2, 90, 0.5)]
    )["a"]
    s = ps.summarize(hits)
    assert s["le30_strict"] is False and s["le30_strict_pdbonly"] is True and s["afdb_relatives"] == "P12345"


def test_prefixes_survive_mmseqs_header_parsing_rules():
    # mmseqs2 turns `pdb|ID` / `sp|ID|name` into `ID`; our prefixes must not look like such database tags
    assert "|" not in ps.PDB_PREFIX and "|" not in ps.AFDB_PREFIX
