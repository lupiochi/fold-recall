"""Part 3: strata and best-hit selection from mmseqs tables (no mmseqs needed)."""

from __future__ import annotations

from foldrecall import fold3_search as fs


def hit(query, target, fident, evalue, bits, qstart=1, qend=100, qlen=100):
    return {
        "query": query,
        "target": target,
        "fident": fident,
        "evalue": evalue,
        "bits": bits,
        "qstart": qstart,
        "qend": qend,
        "qlen": qlen,
        "qcov": (qend - qstart + 1) / qlen,
    }


def test_stratum_boundaries():
    assert fs.stratum(None) == "novel"
    assert [fs.stratum(x) for x in (0.0, 0.2999, 0.30, 0.4999, 0.50, 0.8999, 0.90, 1.0)] == [
        "<30%",
        "<30%",
        "30-50%",
        "30-50%",
        "50-90%",
        "50-90%",
        ">=90%",
        ">=90%",
    ]


def test_best_hit_requires_evalue_and_coverage():
    rows = [
        hit("q1", "t1", 0.99, 1e-30, 200),  # counted
        hit("q1", "t2", 0.95, 1e-50, 300, qend=40),  # covers only 40% of q1: not counted
        hit("q2", "t3", 0.40, 5e-2, 60),  # E too large: not counted
        hit("q3", "t9", 0.50, 1e-10, 90),
        hit("q3", "t4", 0.55, 1e-10, 90),
    ]  # tie on bits: the smaller target id
    best = fs.best_hits(rows, ["q1", "q2", "q3", "q4"])
    assert best["q1"]["target"] == "t1"
    assert best["q2"] is None and best["q4"] is None
    assert best["q3"]["target"] == "t4"


def test_unknown_queries_are_ignored():
    assert fs.best_hits([hit("zz", "t1", 0.9, 1e-9, 50)], ["q1"]) == {"q1": None}


def test_unit_takes_the_most_related_member():
    chain_stratum = {"a": "novel", "b": ">=90%", "c": "30-50%", "d": "novel"}
    unit = {"a": 1, "b": 1, "c": 2, "d": 3}
    assert fs.unit_strata(chain_stratum, unit) == {1: ">=90%", 2: "30-50%", 3: "novel"}
