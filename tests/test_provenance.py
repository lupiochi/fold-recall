"""Provenance of the benchmark domains, with the real names of the frozen set (offline, no data files)."""

import pathlib

import pandas as pd
import pytest

from foldrecall import data, provenance

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "strata_domains.csv"


def _fixture() -> pd.DataFrame:
    return pd.read_csv(FIXTURE, dtype=str)


@pytest.mark.parametrize(
    "domain, cls",
    [
        ("v2_2HDZ.pdb", "natural_construct"),
        ("v2R14S|R16S_2L3X.pdb", "natural_construct"),
        ("v2R31S|R32S_2N5D.pdb", "natural_construct"),
        ("v2K43S_2KVV.pdb", "natural_construct"),
        ("v2_2M5A.pdb", "natural_construct"),
        ("5UYO.pdb", "design_pdb"),
        ("5UP5.pdb", "design_pdb"),
        ("7BPM.pdb", "design_pdb"),
        ("5UBS.pdb", "natural_construct"),
        ("1TUD.pdb", "natural_construct"),
        ("2B88.pdb", "natural_construct"),
        ("HEEH_rd4_0097.pdb", "design"),
        ("EHEE_rd1_0284.pdb", "design"),
        ("HHH_rd1_0142.pdb", "design"),
        ("HEEH_KT_rd6_0280.pdb", "design"),
        ("r4_43_TrROS_Hall.pdb", "design"),
        ("XX|run8_1098_0003.pdb", "design"),
        ("EA|run2_0325_0005.pdb", "design"),
        ("2JWT.pdb", "natural"),
        ("1YRF.pdb", "natural"),
        ("2RJV.pdb", "natural"),
        ("3ZGK.pdb", "natural"),
        ("1R69.pdb", "natural"),
    ],
)
def test_provenance_of_real_names(domain, cls):
    assert provenance.provenance(domain) == cls


@pytest.mark.parametrize(
    "domain, entry",
    [
        ("v2_2HDZ.pdb", "2HDZ"),
        ("v2R14S|R16S_2L3X.pdb", "2L3X"),
        ("v2R31S|R32S_2N5D.pdb", "2N5D"),
        ("v2K43S_2KVV.pdb", "2KVV"),
        ("5UYO.pdb", "5UYO"),
        ("5UP5.pdb", "5UP5"),
        ("2B88.pdb", "2B88"),
        ("HEEH_rd4_0097.pdb", "5UYO"),
        ("HHH_rd1_0142.pdb", "5UOI"),
        ("EHEE_rd2_0487.pdb", None),
        ("r4_43_TrROS_Hall.pdb", None),
    ],
)
def test_pdb_entry_is_own_parent_or_deposited_design(domain, entry):
    assert provenance.pdb_entry(domain) == entry


@pytest.mark.parametrize("bad", ["des_1", "1ABC.pdb_F60A", "2B88.pdb_pross1", "", "v2_2HDZ"])
def test_unknown_names_are_an_error_not_a_guess(bad):
    with pytest.raises(ValueError):
        provenance.provenance(bad)
    with pytest.raises(ValueError):
        provenance.pdb_entry(bad)


def test_every_benchmark_domain_has_a_provenance_and_the_counts_are_known():
    f = _fixture()
    assert len(f) == 108 and f["domain"].is_unique
    f["prov"] = f["domain"].map(provenance.provenance)
    assert set(f["prov"]) <= set(provenance.PROVENANCE_CLASSES)
    test = f[f["split"] == "test"]["prov"].value_counts().to_dict()
    assert test == {"natural": 45, "design": 44, "natural_construct": 8, "design_pdb": 3}
    dev = f[f["split"] == "dev"]["prov"].value_counts().to_dict()
    assert dev == {"natural": 3, "natural_construct": 3, "design": 2}
    # the registered label is the name rule of data.py, and the fixture follows it
    assert (
        f["domain"].map(lambda d: bool(data.PDB_ID.match(d))) == (f["registered_stratum"] == "natural")
    ).all()
    # registered "designed" = 44 designs + 6 v2 constructs; registered "natural" = 45 + 2 engineered + 3 designs
    t = f[f["split"] == "test"]
    assert t[t["registered_stratum"] == "designed"]["prov"].value_counts().to_dict() == {
        "design": 44,
        "natural_construct": 6,
    }
    assert t[t["registered_stratum"] == "natural"]["prov"].value_counts().to_dict() == {
        "natural": 45,
        "design_pdb": 3,
        "natural_construct": 2,
    }


def test_every_pdb_backed_domain_was_checked_against_the_pdb_record():
    for d in _fixture()["domain"]:
        text, verified = provenance.evidence(d)
        assert isinstance(text, str) and text
        if provenance.pdb_entry(d) is not None:
            assert verified, d
        else:
            assert provenance.provenance(d) == "design" and not verified


def test_design_tables_agree_with_the_pdb_titles():
    for name, code in provenance.DESIGN_ENTRY.items():
        assert name[: -len(".pdb")] in provenance.PDB_TITLES[code]
        assert "DE NOVO PROTEIN" in provenance.PDB_TITLES[code]
    for code in provenance.DESIGN_PDB:
        assert "de novo" in provenance.PDB_TITLES[code].lower()
    assert provenance.ROCKLIN_DESIGN_ENTRIES == {"5UOI", "5UP1", "5UP5", "5UYO"}
    assert not set(provenance.DESIGN_PDB) & set(provenance.ENGINEERED_PDB)


MINI = [  # the three pairs that share a unit across the registered strata, plus an unrelated design
    ("3ZGK.pdb", "16"),
    ("v2_2LC2.pdb", "16"),
    ("2RJV.pdb", "139"),
    ("v2R14S|R16S_2L3X.pdb", "139"),
    ("5UYO.pdb", "208"),
    ("HEEH_rd4_0097.pdb", "HEEH"),
    ("EHEE_rd2_0487.pdb", "EHEE"),
]


def test_merged_units_on_the_three_shared_pairs():
    doms, cl = zip(*MINI, strict=True)
    none = provenance.merged_units(doms, cl, same_protein=())
    assert len(set(none.values())) == 5  # clusters merge the two v2 constructs only
    u = provenance.merged_units(doms, cl, same_protein=provenance.SAME_PROTEIN_CROSS_STRATA)
    assert len(set(u.values())) == 4
    assert u["3ZGK.pdb"] == u["v2_2LC2.pdb"] == "c16"
    assert u["2RJV.pdb"] == u["v2R14S|R16S_2L3X.pdb"] == "c139"
    assert u["5UYO.pdb"] == u["HEEH_rd4_0097.pdb"] == "c208"
    assert u["EHEE_rd2_0487.pdb"] == "EHEE_rd2_0487.pdb"


def test_merged_units_on_the_frozen_test_set():
    f = _fixture()
    t = f[f["split"] == "test"]
    registered = [
        f"c{c}" if s == "natural" else d
        for d, s, c in zip(t["domain"], t["registered_stratum"], t["wt_cluster"], strict=True)
    ]
    assert len(set(registered)) == 100
    assert len(set(provenance.merged_units(t["domain"], t["wt_cluster"], same_protein=()).values())) == 98
    review = provenance.merged_units(
        t["domain"], t["wt_cluster"], same_protein=provenance.SAME_PROTEIN_CROSS_STRATA
    )
    assert len(set(review.values())) == 97
    corrected = provenance.merged_units(t["domain"], t["wt_cluster"])
    assert len(set(corrected.values())) == 96
    assert corrected["1YRF.pdb"] == corrected["2RJV.pdb"] == corrected["v2R14S|R16S_2L3X.pdb"] == "c139"
    # dev and test together: v2_2M5A (test) shares cluster 71 with 2B88 (dev)
    both = provenance.merged_units(f["domain"], f["wt_cluster"])
    assert both["v2_2M5A.pdb"] == both["2B88.pdb"] == "c71"


def test_merged_units_ignores_pairs_not_present_and_checks_lengths():
    u = provenance.merged_units(["1YRF.pdb"], ["97"])
    assert u == {"1YRF.pdb": "c97"}
    with pytest.raises(ValueError):
        provenance.merged_units(["a.pdb", "b.pdb"], ["1"])
