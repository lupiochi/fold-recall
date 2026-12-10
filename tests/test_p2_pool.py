"""The relatedness filter behind the part-2 training pool (steps/analyze_p2_pool.py), on synthetic sequences."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "steps" / "analyze_p2_pool.py"
WT = "SISSRVKSKRIQLGLNQAELAQKVGTTQQSIEQLENGKTKRPRFLPELDSALGVSVDWLLN"
OTHER = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVK"


@pytest.fixture(scope="module")
def pool():
    pytest.importorskip("Bio")
    spec = importlib.util.spec_from_file_location("analyze_p2_pool", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_identical_and_a_point_mutated_copy_are_related_by_both_rules(pool):
    mutated = WT[:48] + "D" + WT[49:]
    for query in (WT, mutated):
        identity, coverage, evalue = pool.similarity(query, WT, 5600)
        assert identity >= 0.95 and coverage >= 0.95 and evalue < 1e-10


def test_the_evalue_rule_is_silent_on_shuffles_where_the_identity_rule_is_not(pool):
    """The reason the pool is defined by the E-value: at this length 'identity >= 30% over >= 50%' fires on
    composition-preserving shuffles, the E-value does not."""
    rng = np.random.default_rng(7)
    shuffles = [pool.shuffled(WT, rng) for _ in range(12)]
    # The real pool is scanned against 108 held-out wild types and keeps the best of them, so chance has many tries,
    # and proteins of one composition (here: shuffles of one protein) match each other at about a third identity.
    partners = [(f"p{i}", pool.shuffled(WT, rng)) for i in range(60)]
    scan = pool.scan([(f"s{i}", s) for i, s in enumerate(shuffles)], partners, 5600)
    assert not scan["related_by_evalue"].any()
    assert scan["related_by_identity"].sum() >= 6  # chance alone passes the identity rule
    assert (scan["max_identity_cov50"] < 1.0).all()


def test_scan_names_the_partner_and_flags_a_real_relative(pool):
    scan = pool.scan([("copy", WT), ("unrelated", OTHER)], [("wt", WT)], 5600)
    row = scan.set_index("domain")
    assert row.loc["copy", "evalue_partner"] == "wt" and bool(row.loc["copy", "related"])
    assert not bool(row.loc["unrelated", "related_by_evalue"])


def test_shuffle_keeps_composition_and_is_seeded(pool):
    first = pool.shuffled(WT, np.random.default_rng(1))
    again = pool.shuffled(WT, np.random.default_rng(1))
    assert first == again and first != WT and sorted(first) == sorted(WT)
