"""Epoch selection on the <=30% validation subset: subset definition and the tie rule (no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import p4_select_epoch as pse  # noqa: E402


def test_subset_uses_the_unit_stratum_not_the_chain_stratum():
    rows = [
        {"chain_id": "a", "stratum": "novel", "unit_stratum": "novel"},
        {
            "chain_id": "b",
            "stratum": "novel",
            "unit_stratum": ">=90%",
        },  # alone it has no relative, its unit mate does
        {"chain_id": "c", "stratum": "<30%", "unit_stratum": "<30%"},
        {"chain_id": "d", "stratum": ">=90%", "unit_stratum": ">=90%"},
    ]
    assert pse.subset_ids(rows) == {"a", "c"}


def test_choice_follows_the_subset_and_ties_go_to_the_earlier_epoch():
    table = [
        {"epoch": 1, "tm_full_le30": 0.30, "tm_full_all": 0.40},
        {"epoch": 2, "tm_full_le30": 0.35, "tm_full_all": 0.45},
        {"epoch": 3, "tm_full_le30": 0.35, "tm_full_all": 0.50},
        {"epoch": 4, "tm_full_le30": 0.33, "tm_full_all": 0.60},
    ]
    assert pse.choose_epoch(table) == 2  # the all-chain optimum (4) is not chosen
    assert pse.choose_epoch(table, "tm_full_all") == 4
