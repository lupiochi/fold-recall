"""Part 3: the template-channel inputs and the training template selection (no GPU, no mmseqs)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from foldrecall import fold3
from foldrecall.fold3_tfeat import (
    load_template_table,
    shuffled_bins,
    template_bins,
    template_scalars,
)

ROOT = Path(__file__).resolve().parents[1]


def line_template(n: int, step: float = 3.8) -> np.ndarray:
    """C-alpha on a straight line, consecutive residues `step` apart: distance |i - j| * step."""
    coords = np.zeros((n, 3))
    coords[:, 0] = np.arange(n) * step
    return coords


def expected_class(distance: float) -> int:
    return int(fold3.distance_bins(np.array([distance]))[0])


def test_identity_alignment_gives_template_distances():
    tcoords = line_template(10)
    out = template_bins(10, 1, 1, "ACDEFGHIKL", "ACDEFGHIKL", tcoords)
    assert out.dtype == np.int16 and out.shape == (10, 10)
    for i in range(10):
        for j in range(10):
            if i == j:
                assert out[i, j] == -1
            else:
                assert out[i, j] == expected_class(3.8 * abs(i - j))


def test_offsets_shift_the_placement():
    tcoords = line_template(20)
    # query residues 3..6 (1-based) aligned to template residues 5..8
    out = template_bins(8, 3, 5, "ACDE", "ACDE", tcoords)
    # query index 2 is template index 4; query index 4 is template index 6
    assert out[2, 4] == expected_class(2 * 3.8)
    assert out[2, 3] == expected_class(3.8)
    # the unaligned query residues 0, 1, 6, 7 carry no class
    for k in (0, 1, 6, 7):
        assert np.all(out[k] == -1) and np.all(out[:, k] == -1)


def test_gaps_leave_query_residues_unplaced():
    tcoords = line_template(5)
    # column 1: query residue 1 against a template gap; column 2: template residue 1 against a query gap
    out = template_bins(4, 1, 1, "AB-C", "A-BC", tcoords)
    assert out[0, 2] == expected_class(2 * 3.8)  # query 0 -> template 0, query 2 -> template 2
    assert np.all(out[1] == -1) and np.all(out[:, 1] == -1)  # query 1 unplaced
    assert np.all(out[3] == -1) and np.all(out[:, 3] == -1)  # query 3 beyond the alignment
    assert np.all(np.diagonal(out) == -1)


def test_unresolved_template_residue_is_unplaced():
    tcoords = line_template(6)
    tcoords[2] = np.nan
    out = template_bins(6, 1, 1, "ABCDEF", "ABCDEF", tcoords)
    assert np.all(out[2] == -1) and np.all(out[:, 2] == -1)
    assert out[0, 5] == expected_class(5 * 3.8)
    assert out[1, 3] == expected_class(2 * 3.8)


def test_far_pairs_get_the_last_class_and_the_matrix_is_symmetric():
    tcoords = line_template(12, step=5.0)  # residues 0 and 11 are 55 A apart
    out = template_bins(12, 1, 1, "A" * 12, "A" * 12, tcoords)
    assert out[0, 11] == fold3.N_BINS - 1
    assert np.array_equal(out, out.T)
    assert out.min() >= -1 and out.max() <= fold3.N_BINS - 1


def test_no_placed_residue_gives_all_minus_one():
    out = template_bins(5, 1, 1, "-----", "AAAAA", line_template(5))
    assert np.all(out == -1)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        template_bins(4, 1, 1, "ABC", "ABCD", line_template(5))


def test_template_scalars_are_float32_pairs_and_validated():
    values = template_scalars(0.42, 0.9)
    assert values.dtype == np.float32 and values.shape == (2,)
    assert np.allclose(values, [0.42, 0.9])
    with pytest.raises(ValueError):
        template_scalars(42.0, 0.5)
    with pytest.raises(ValueError):
        template_scalars(0.5, float("nan"))


def donor_walk(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0.0, 1.0, size=(n, 3)) * 2.0, axis=0)


def test_shuffled_bins_keeps_the_mask_and_changes_the_content():
    tcoords = line_template(15)
    bins = template_bins(12, 1, 2, "ACDEFGHIKLMN", "ACDEFGHIKLMN", tcoords)
    donor = donor_walk(40, seed=1)
    shuffled = shuffled_bins(bins, donor, np.random.default_rng(0))
    assert shuffled.dtype == np.int16 and shuffled.shape == bins.shape
    assert np.array_equal(shuffled < 0, bins < 0)
    assert np.all(np.diagonal(shuffled) == -1)
    assert shuffled[bins >= 0].min() >= 0 and shuffled[bins >= 0].max() <= fold3.N_BINS - 1
    assert not np.array_equal(shuffled[bins >= 0], bins[bins >= 0])


def test_shuffled_bins_longer_donor_is_cropped_and_equal_length_is_exact():
    bins = np.full((6, 6), 3, dtype=np.int16)
    np.fill_diagonal(bins, -1)
    donor = donor_walk(6, seed=2)
    shuffled = shuffled_bins(bins, donor, np.random.default_rng(5))
    expected = fold3.distance_bins(fold3.ca_distances(donor)).astype(np.int16)
    mask = bins >= 0
    assert np.array_equal(shuffled[mask], expected[mask])


def test_shuffled_bins_is_deterministic_for_a_seed():
    bins = np.full((8, 8), 1, dtype=np.int16)
    np.fill_diagonal(bins, -1)
    donor = donor_walk(50, seed=3)
    first = shuffled_bins(bins, donor, np.random.default_rng(7))
    again = shuffled_bins(bins, donor, np.random.default_rng(7))
    assert np.array_equal(first, again)
    other = shuffled_bins(bins, donor, np.random.default_rng(8))
    assert not np.array_equal(first, other)


def test_shuffled_bins_tiles_a_shorter_donor_and_fills_unresolved_donor_residues():
    bins = np.full((9, 9), 2, dtype=np.int16)
    np.fill_diagonal(bins, -1)
    donor = donor_walk(4, seed=4)
    donor[1] = np.nan
    shuffled = shuffled_bins(bins, donor, np.random.default_rng(0))
    assert np.array_equal(shuffled < 0, bins < 0)
    assert np.all(shuffled[bins >= 0] >= 0)


def test_shuffled_bins_rejects_an_empty_donor():
    bins = np.zeros((3, 3), dtype=np.int16)
    with pytest.raises(ValueError):
        shuffled_bins(bins, np.full((5, 3), np.nan), np.random.default_rng(0))


def test_load_template_table_converts_numbers_and_keeps_empty_hits(tmp_path):
    path = tmp_path / "hits.csv"
    path.write_text(
        "chain_id,stratum,target,fident,qcov,evalue,bits,qstart,tstart,qaln,taln\n"
        "val00000,>=90%,train05847,1.0000,1.0000,3.91e-111,347.0,1,4,GE,GE\n"
        "val00001,novel,,,,,,,,,\n",
        encoding="utf-8",
    )
    table = load_template_table(path)
    assert set(table) == {"val00000", "val00001"}
    hit = table["val00000"]
    assert hit["fident"] == 1.0 and isinstance(hit["fident"], float)
    assert hit["qstart"] == 1 and isinstance(hit["tstart"], int)
    assert hit["stratum"] == ">=90%" and hit["target"] == "train05847"
    empty = table["val00001"]
    assert empty["fident"] is None and empty["qstart"] is None and empty["target"] == ""


def test_load_template_table_rejects_duplicates(tmp_path):
    path = tmp_path / "dup.csv"
    path.write_text("chain_id,stratum\na,novel\na,novel\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_template_table(path)


def load_retrieval_script():
    spec = importlib.util.spec_from_file_location(
        "p3_train_templates", ROOT / "steps" / "p3_train_templates.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_rule_and_own_entry_in_the_training_selection():
    script = load_retrieval_script()
    pool_release = {"OLD1": "1995-01-01", "SAME": "2010-05-05", "NEW1": "2015-01-01"}
    queries = {
        "q_pdb": {"kind": "pdb", "entry": "SAME", "release": "2010-05-05"},
        "q_afdb": {"kind": "afdb", "entry": None, "release": None},
    }

    def row(query, target, bits):
        return {"query": query, "target": target, "evalue": 1e-50, "qcov": 0.9, "bits": bits, "fident": 0.95}

    rows = [
        row("q_pdb", "SAME", 500.0),  # own entry: never a template
        row("q_pdb", "NEW1", 400.0),  # later release: excluded by the date rule only
        row("q_pdb", "OLD1", 300.0),  # earlier release: the template
        row("q_afdb", "NEW1", 200.0),  # AFDB: no date rule
    ]
    with_rule = script.select(rows, queries, pool_release, date_rule=True)
    assert with_rule["q_pdb"]["target"] == "OLD1"
    assert with_rule["q_afdb"]["target"] == "NEW1"
    free = script.select(rows, queries, pool_release, date_rule=False)
    assert free["q_pdb"]["target"] == "NEW1"
    assert free["q_afdb"]["target"] == "NEW1"


def test_release_rule_is_strict():
    script = load_retrieval_script()
    pool_release = {"SAMEDAY": "2010-05-05"}
    queries = {"q": {"kind": "pdb", "entry": "OTHER", "release": "2010-05-05"}}
    rows = [{"query": "q", "target": "SAMEDAY", "evalue": 1e-50, "qcov": 1.0, "bits": 10.0, "fident": 1.0}]
    assert script.select(rows, queries, pool_release, date_rule=True)["q"] is None


def _write_fake_pool_data(data: Path) -> None:
    """A tiny p3 folder: 3 unreduced pool entries, one training query, empty val/test sets, one AFDB chain."""
    (data / "templates").mkdir(parents=True, exist_ok=True)
    (data / "afdb").mkdir(parents=True, exist_ok=True)
    seq = "ACDEFGHIKL"
    entries = [("OLD1", "1995-01-01"), ("SAME", "2010-05-05"), ("NEW1", "2015-01-01")]
    parsed = np.empty(len(entries), dtype=object)
    rng = np.random.default_rng(0)
    for i, (pid, release) in enumerate(entries):
        parsed[i] = {
            "id": pid,
            "release": release,
            "seq": seq,
            "coords": rng.normal(size=(10, 3)).astype(np.float32),
        }
    np.save(data / "parsed_train.npy", parsed, allow_pickle=True)
    (data / "chains_train.csv").write_text(
        "chain_id,pdb_id,release,resolution,length,resolved,c95,c30,seq\n"
        f"train00000,SAME,2010-05-05,1.50,10,10,1,1,{seq}\n",
        encoding="utf-8",
    )
    (data / "chains_val.csv").write_text("chain_id,pdb_id,release,seq\n", encoding="utf-8")
    (data / "chains_test.csv").write_text("chain_id,pdb_id,release,seq\n", encoding="utf-8")
    (data / "hits_val.csv").write_text("chain_id,stratum\nval00000,novel\n", encoding="utf-8")
    (data / "hits_test.csv").write_text("chain_id,stratum\ntest00000,novel\n", encoding="utf-8")
    (data / "afdb" / "chains_afdb.csv").write_text(f"chain_id,seq\nafdb00000,{seq}\n", encoding="utf-8")


def _fake_mmseqs(tmp_path: Path, table: Path) -> Path:
    """A stand-in for `mmseqs easy-search`: copies a prepared table to the output argument ($4)."""
    script = tmp_path / "fake_mmseqs"
    script.write_text(f'#!/bin/sh\ncp "{table}" "$4"\n', encoding="utf-8")
    script.chmod(0o755)
    return script


def _hit_line(query: str, target: str, bits: float, fident: float = 0.95) -> str:
    seq = "ACDEFGHIKL"
    return "\t".join(
        [query, target, f"{fident:.4f}", "10", "1", "10", "1", "10", "1e-40", f"{bits}", "10", "10", seq, seq]
    )


def test_script_nodate_and_afdb_only_outputs(tmp_path, monkeypatch, capsys):
    script = load_retrieval_script()
    data = tmp_path / "p3"
    _write_fake_pool_data(data)
    table = tmp_path / "raw.tsv"
    table.write_text(
        "\n".join(
            [
                _hit_line("train00000", "SAME", 500.0, fident=1.0),  # own entry: never a template
                _hit_line("train00000", "NEW1", 400.0),  # later release: only without the date rule
                _hit_line("train00000", "OLD1", 300.0),
                _hit_line("afdb00000", "OLD1", 200.0),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mmseqs = _fake_mmseqs(tmp_path, table)

    assert script.main(["--data", str(data), "--mmseqs", str(mmseqs)]) == 0
    default = read_rows(data / "templates" / "train_hits.csv")
    assert {r["chain_id"]: r["target"] for r in default} == {"train00000": "OLD1", "afdb00000": "OLD1"}

    assert script.main(["--data", str(data), "--mmseqs", str(mmseqs), "--no-date-rule", "--reuse-raw"]) == 0
    assert "reusing" in capsys.readouterr().out
    nodate = {r["chain_id"]: r for r in read_rows(data / "templates" / "train_hits_nodate.csv")}
    assert nodate["train00000"]["target"] == "NEW1" and nodate["train00000"]["target_release"] == "2015-01-01"
    assert nodate["afdb00000"]["source"] == "afdb"
    assert (data / "templates" / "coords_train_unreduced_nodate.npz").exists()
    assert (data / "templates" / "strata_templates_nodate.csv").exists()

    assert script.main(["--data", str(data), "--mmseqs", str(mmseqs), "--no-date-rule", "--afdb-only"]) == 0
    only = read_rows(data / "templates" / "train_hits_nodate_afdb.csv")
    assert [r["chain_id"] for r in only] == ["afdb00000"] and only[0]["target"] == "OLD1"
    assert only[0]["stratum"] == ">=90%"
    untouched = {r["chain_id"]: r["target"] for r in read_rows(data / "templates" / "train_hits.csv")}
    assert untouched["train00000"] == "OLD1"  # the default file is not overwritten by the other runs


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_afdb_only_needs_the_afdb_file(tmp_path):
    script = load_retrieval_script()
    data = tmp_path / "p3"
    _write_fake_pool_data(data)
    (data / "afdb" / "chains_afdb.csv").unlink()
    mmseqs = _fake_mmseqs(tmp_path, tmp_path / "raw.tsv")
    with pytest.raises(FileNotFoundError):
        script.main(["--data", str(data), "--mmseqs", str(mmseqs), "--afdb-only"])
