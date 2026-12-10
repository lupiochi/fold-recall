"""CPU-only checks of the tool layer on a tiny synthetic cache: no model, no download, no GPU.

The synthetic cache is written with tools.make_cache_document, the function the GPU builder uses, so the
loader, the calibration and the tool outputs are tested on a document of the real format.
"""

import hashlib
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from foldrecall import tools

# A hand-made entry whose outputs are known exactly (24 residues).
KNOWN = "MKVLAAGIVGLLRPDEFTWYSNQH"
KNOWN_LOGPROBS = [-0.5] * 24
for _i, _v in ((10, -6.0), (3, -4.0), (15, -4.0), (20, -3.0), (0, -2.5), (22, -2.5)):
    KNOWN_LOGPROBS[_i] = _v
KNOWN_PLDDT = (
    [60.0] * 4 + [70.0] + [50.0] * 3 + [90.0] + [65.0, 69.99, 40.0, 55.0, 60.0] + [85.0] * 5 + [30.0] * 5
)
KNOWN_MEAN_PLDDT = 61.234567
OTHER = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"  # cached, random values
UNCACHED = "WYWYWYWYWYWYWYWYWYWYWYWY"  # valid, never cached


def _random_entry(seq: str, rng: np.random.Generator) -> dict:
    lp = (-rng.gamma(2.0, 1.0, size=len(seq))).tolist()
    pl = rng.uniform(30.0, 95.0, size=len(seq)).tolist()
    return {
        "sequence": seq,
        "mean_pll": float(np.mean(lp)),
        "logprobs": lp,
        "mean_plddt": float(np.mean(pl)),
        "plddt": pl,
    }


def synthetic_document() -> dict:
    """KNOWN and OTHER as the 'benchmark' part, 9 random sequences and their shuffles as calibration."""
    rng = np.random.default_rng(7)
    folded = ["".join(rng.choice(list(tools.AA), size=40)) for _ in range(9)]
    shuffled = tools.calibration_shuffles(folded, seed=1)
    entries = {tools.cache_key(s): _random_entry(s, rng) for s in [OTHER, *folded, *shuffled]}
    entries[tools.cache_key(KNOWN)] = {
        "sequence": KNOWN,
        "mean_pll": float(np.mean(KNOWN_LOGPROBS)),
        "logprobs": list(KNOWN_LOGPROBS),
        "mean_plddt": KNOWN_MEAN_PLDDT,
        "plddt": list(KNOWN_PLDDT),
    }
    cal = {
        "folded_domains": [tools.cache_key(s) for s in folded],
        "shuffled": [tools.cache_key(s) for s in shuffled],
    }
    return tools.make_cache_document(entries, cal, {"plddt_factor": 100.0, "synthetic": True})


def write_synthetic_cache(path) -> dict:
    doc = synthetic_document()
    path.write_text(json.dumps(doc))
    return doc


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    monkeypatch.delenv(tools.LIVE_ENV, raising=False)
    path = tmp_path / "tool_cache.json"
    doc = write_synthetic_cache(path)
    tools.configure(path)
    yield doc
    tools.configure(None)


# ---- keys and validation --------------------------------------------------------------------------------
def test_cache_key_is_sha256_of_the_sequence():
    assert tools.cache_key(KNOWN) == hashlib.sha256(KNOWN.encode()).hexdigest()
    assert len(tools.cache_key(KNOWN)) == 64 and tools.cache_key(KNOWN) != tools.cache_key(OTHER)


def test_validate_accepts_the_bounds():
    for n in (tools.MIN_LENGTH, tools.MAX_LENGTH):
        seq = (tools.AA * 10)[:n]
        assert tools.validate_sequence(seq) == seq


@pytest.mark.parametrize(
    "bad",
    [
        KNOWN.lower(),
        KNOWN[:10] + "X" + KNOWN[11:],
        KNOWN + " ",
        KNOWN + "\n",
        KNOWN[:19],
        "A" * 121,
        "",
        None,
        42,
        list(KNOWN),
        "MKV-LAAGIVGLLRPDEFTWYSN",
    ],
)
def test_validate_refuses_with_a_reason(bad):
    with pytest.raises(tools.ToolError) as e:
        tools.validate_sequence(bad)
    assert e.value.code == "invalid_sequence"
    assert str(e.value).startswith("invalid sequence:") and "20 standard amino acids" in str(e.value)


def test_validate_names_the_bad_characters():
    with pytest.raises(tools.ToolError, match=r"'X'.*first at position 11"):
        tools.validate_sequence(KNOWN[:10] + "X" + KNOWN[11:])
    with pytest.raises(tools.ToolError, match="length 19"):
        tools.validate_sequence(KNOWN[:19])


# ---- pure summaries -------------------------------------------------------------------------------------
def test_lowest_positions_ties_go_to_the_earlier_position():
    out = tools.lowest_positions(KNOWN, KNOWN_LOGPROBS)
    assert [p["pos"] for p in out] == [11, 4, 16, 21, 1]  # -6, -4, -4, -3, then -2.5 at 1 before 23
    assert [p["residue"] for p in out] == [KNOWN[i - 1] for i in (11, 4, 16, 21, 1)]
    assert [p["logprob"] for p in out] == [-6.0, -4.0, -4.0, -3.0, -2.5]
    with pytest.raises(ValueError):
        tools.lowest_positions(KNOWN, KNOWN_LOGPROBS[:-1])


def test_low_confidence_segments_by_hand():
    # runs: 1-4 (kept), 6-8 (3 long, dropped), 10-14 (kept; 69.99 is low, 70.0 at 5 is not), 20-24 (to the end)
    assert tools.low_confidence_segments(KNOWN_PLDDT) == [[1, 4, 60.0], [10, 14, 58.0], [20, 24, 30.0]]
    assert tools.low_confidence_segments([80.0] * 30) == []
    assert tools.low_confidence_segments([10.0] * 30) == [[1, 30, 10.0]]
    assert tools.low_confidence_segments([90.0, 69.0, 69.0, 69.0, 69.0, 90.0]) == [[2, 5, 69.0]]
    assert tools.low_confidence_segments([90.0, 69.0, 69.0, 69.0, 90.0]) == []


def test_per_residue_plddt_averages_existing_atoms():
    plddt = np.zeros((2, 37))
    exists = np.zeros((2, 37))
    plddt[0, :3], exists[0, :3] = [0.5, 0.7, 0.9], 1
    plddt[1, :2], exists[1, :2] = [0.2, 0.4], 1
    plddt[1, 5] = 0.99  # an atom the residue does not have
    assert tools.per_residue_plddt(plddt, exists) == pytest.approx([0.7, 0.3])
    with pytest.raises(ValueError):
        tools.per_residue_plddt(plddt, np.zeros((2, 37)))


def test_quantiles_are_numpy_linear():
    assert tools.quantiles(list(range(1, 11))) == pytest.approx({"median": 5.5, "q10": 1.9, "q90": 9.1})
    with pytest.raises(ValueError):
        tools.quantiles([])


def test_make_entry_puts_plddt_on_0_100():
    e = tools.make_entry(KNOWN, (-1.0, [-1.0] * 24), (0.6, [0.5] * 24, 0.9), 100.0)
    assert e["mean_plddt"] == pytest.approx(60.0) and e["plddt"] == pytest.approx([50.0] * 24)
    assert set(e) == tools.ENTRY_FIELDS


# ---- the tools ------------------------------------------------------------------------------------------
def test_plm_profile_on_the_known_entry(cache):
    out = tools.plm_profile(KNOWN)
    assert list(out) == ["length", "mean_pll", "lowest_positions", "calibration"]
    assert out["length"] == 24 and out["mean_pll"] == round(float(np.mean(KNOWN_LOGPROBS)), 4)
    assert out["lowest_positions"][0] == {"pos": 11, "residue": KNOWN[10], "logprob": -6.0}
    assert len(out["lowest_positions"]) == tools.N_LOWEST


def test_fold_confidence_on_the_known_entry(cache):
    out = tools.fold_confidence(KNOWN)
    assert list(out) == ["length", "mean_plddt", "low_confidence_segments", "calibration"]
    assert out["length"] == 24 and out["mean_plddt"] == 61.23
    assert out["low_confidence_segments"] == [[1, 4, 60.0], [10, 14, 58.0], [20, 24, 30.0]]


def test_calibration_shape_and_values(cache):
    for fn, field, digits in ((tools.plm_profile, "mean_pll", 4), (tools.fold_confidence, "mean_plddt", 2)):
        cal = fn(KNOWN)["calibration"]
        assert list(cal) == ["folded_domains", "shuffled", "n_folded", "n_shuffled"]
        assert cal["n_folded"] == 9 and cal["n_shuffled"] == 9
        for g in ("folded_domains", "shuffled"):
            assert list(cal[g]) == ["median", "q10", "q90"]
            values = [cache["entries"][k][field] for k in cache["calibration_set"][g]]
            q10, med, q90 = np.quantile(values, [0.1, 0.5, 0.9])
            assert cal[g] == {
                "median": round(float(med), digits),
                "q10": round(float(q10), digits),
                "q90": round(float(q90), digits),
            }
            assert cal[g]["q10"] <= cal[g]["median"] <= cal[g]["q90"]
        assert fn(OTHER)["calibration"] == cal  # one scale, whatever the sequence


def test_outputs_depend_only_on_the_sequence(cache, tmp_path):
    for fn in (tools.plm_profile, tools.fold_confidence):
        assert list(inspect.signature(fn).parameters) == ["sequence"]
        first = fn(OTHER)
        assert fn(OTHER) == first and json.dumps(fn(OTHER)) == json.dumps(first)
    before = (tools.plm_profile(KNOWN), tools.fold_confidence(KNOWN))
    tools.configure(tmp_path / "tool_cache.json")  # a fresh load gives the same answers
    assert (tools.plm_profile(KNOWN), tools.fold_confidence(KNOWN)) == before


def test_outputs_match_the_published_output_models(cache):
    for seq in (KNOWN, OTHER):
        p, f = tools.plm_profile(seq), tools.fold_confidence(seq)
        assert tools.PlmProfile.model_validate(p).model_dump(mode="json") == p
        assert tools.FoldConfidence.model_validate(f).model_dump(mode="json") == f


def test_uncached_sequence_is_refused_when_live_is_off(cache):
    for fn in (tools.plm_profile, tools.fold_confidence):
        with pytest.raises(tools.ToolError, match="no precomputed result") as e:
            fn(UNCACHED)
        assert e.value.code == "not_cached"
    with pytest.raises(tools.ToolError) as e:
        tools.plm_profile("not a protein")
    assert e.value.code == "invalid_sequence"  # validation comes before the cache


def test_live_mode_without_a_gpu_is_refused(cache, monkeypatch):
    monkeypatch.setenv(tools.LIVE_ENV, "1")
    monkeypatch.setattr(tools, "_gpu_available", lambda: False)
    with pytest.raises(tools.ToolError) as e:
        tools.fold_confidence(UNCACHED)
    assert e.value.code == "live_unavailable" and "no GPU" in str(e.value)


def test_live_mode_computes_once_and_remembers(cache, monkeypatch, tmp_path):
    calls = []

    def fake(seq, factor):
        calls.append((seq, factor))
        return tools.make_entry(seq, (-1.5, [-1.0, -2.0] * 12), (0.5, [0.5] * 24, 0.9), factor)

    monkeypatch.setenv(tools.LIVE_ENV, "1")
    monkeypatch.setattr(tools, "_gpu_available", lambda: True)
    monkeypatch.setattr(tools, "_compute_entry", fake)
    p, f = tools.plm_profile(UNCACHED), tools.fold_confidence(UNCACHED)
    assert calls == [(UNCACHED, 100.0)]  # one computation serves both tools
    assert (
        p["mean_pll"] == -1.5 and f["mean_plddt"] == 50.0 and f["low_confidence_segments"] == [[1, 24, 50.0]]
    )
    assert p["calibration"] == tools.plm_profile(KNOWN)["calibration"]
    tools.configure(tmp_path / "tool_cache.json")  # live results are forgotten on reconfigure
    monkeypatch.delenv(tools.LIVE_ENV)
    with pytest.raises(tools.ToolError, match="no precomputed result"):
        tools.plm_profile(UNCACHED)


def test_missing_or_broken_cache_is_reported_without_a_path(tmp_path, monkeypatch):
    monkeypatch.delenv(tools.CACHE_ENV, raising=False)
    monkeypatch.delenv("FOLDRECALL_RUNS", raising=False)
    tools.configure(None)
    with pytest.raises(tools.ToolError) as e:
        tools.plm_profile(KNOWN)
    assert e.value.code == "cache_unavailable"
    bad = tmp_path / "broken.json"
    bad.write_text("{not json")
    for target in (bad, tmp_path / "absent.json"):
        tools.configure(target)
        with pytest.raises(tools.ToolError) as e:
            tools.fold_confidence(KNOWN)
        assert e.value.code == "cache_unavailable" and str(tmp_path) not in str(e.value)
    tools.configure(None)


def test_environment_points_at_the_cache(tmp_path, monkeypatch):
    write_synthetic_cache(tmp_path / "tool_cache.json")
    monkeypatch.setenv(tools.CACHE_ENV, str(tmp_path / "tool_cache.json"))
    tools.configure(None)
    assert tools.plm_profile(KNOWN)["length"] == 24
    monkeypatch.delenv(tools.CACHE_ENV)
    monkeypatch.setenv("FOLDRECALL_RUNS", str(tmp_path))
    assert tools.default_cache_path() == tmp_path / "tools_cache" / "tool_cache.json"
    tools.configure(None)


# ---- the loader refuses anything that could carry more than the sequence's own numbers ---------------------
def _doc_with(change) -> dict:
    doc = json.loads(json.dumps(synthetic_document()))
    change(doc)
    return doc


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["entries"][tools.cache_key(KNOWN)].update(item_id="eefbc590821a"),  # a stray field
        lambda d: d["entries"][tools.cache_key(KNOWN)].update(label="broken"),
        lambda d: d["entries"][tools.cache_key(KNOWN)].update(sequence=OTHER),  # key != sha256
        lambda d: d["entries"][tools.cache_key(KNOWN)]["plddt"].pop(),  # wrong length
        lambda d: d["entries"][tools.cache_key(KNOWN)].update(mean_pll=-0.1),  # not the mean
        lambda d: d["entries"][tools.cache_key(KNOWN)]["logprobs"].__setitem__(0, 0.5),  # positive log p
        lambda d: d["calibration"]["plm"]["folded_domains"].update(median=0.0),  # not its own set
        lambda d: d["calibration"]["fold"].update(n_folded=1000),
        lambda d: d["calibration_set"]["shuffled"].append(tools.cache_key(UNCACHED)),  # key without entry
        lambda d: d["calibration_set"]["shuffled"].append(d["calibration_set"]["folded_domains"][0]),
        lambda d: d.update(benchmark={"item": "label"}),  # extra top level
        lambda d: d.update(format="other/1"),
        lambda d: d["info"].pop("plddt_factor"),
    ],
)
def test_loader_refuses_a_tampered_document(change):
    with pytest.raises(ValueError):
        tools.ToolCache.from_document(_doc_with(change))


def test_synthetic_document_loads():
    cache = tools.ToolCache.from_document(synthetic_document())
    assert len(cache.entries) == 2 + 9 + 9 and cache.info["plddt_factor"] == 100.0


# ---- calibration set selection (the builder's exclusion rule) ----------------------------------------------
def test_calibration_excludes_benchmark_domains_and_their_units():
    dom = pd.DataFrame(
        {
            "domain": ["A.pdb", "B.pdb", "C.pdb", "D.pdb", "E.pdb", "des_1.pdb", "des_2.pdb"],
            "unit": ["c1", "c1", "c2", "c3", "c2", "des_1.pdb", "des_2.pdb"],
            "eligible": [True, True, True, False, True, True, True],
            "seq": ["AAAA", "CCCC", "DDDD", "EEEE", "DDDD", "FFFF", "GGGG"],
            "stratum": ["natural"] * 5 + ["designed"] * 2,
        }
    )
    cal = tools.select_calibration_domains(dom, {"A.pdb", "des_1.pdb"}, {"c1", "des_1.pdb"})
    # A: benchmark; B: shares unit c1 with A; D: not eligible; E: same sequence as C; des_1: benchmark.
    assert list(cal["domain"]) == ["C.pdb", "des_2.pdb"]


def test_calibration_shuffles_keep_composition_and_reproduce():
    seqs = [KNOWN, OTHER]
    a, b = tools.calibration_shuffles(seqs, seed=3), tools.calibration_shuffles(seqs, seed=3)
    assert a == b and a != tools.calibration_shuffles(seqs, seed=4)
    for s, t in zip(seqs, a, strict=True):
        assert sorted(s) == sorted(t) and s != t


# ---- what a model reads -----------------------------------------------------------------------------------
HINT_WORDS = (
    "mutat",
    "variant",
    "broken",
    "tolerat",
    "destabil",
    "label",
    "wild",
    "substitut",
    "correct",
    "benchmark item",
    "pair",
)


def test_tool_specs_are_complete_and_neutral():
    specs = {s["name"]: s for s in tools.tool_specs()}
    assert set(specs) == {"plm_profile", "fold_confidence"}
    for s in specs.values():
        seq = s["input_schema"]["properties"]["sequence"]
        assert s["input_schema"]["required"] == ["sequence"] and not s["input_schema"]["additionalProperties"]
        assert (seq["pattern"], seq["minLength"], seq["maxLength"]) == (tools.SEQUENCE_PATTERN, 20, 120)
        text = (s["description"] + json.dumps(s["output_schema"])).lower()
        assert not [w for w in HINT_WORDS if w in text]
        assert "not part of this evaluation" in s["description"].lower()
    assert set(specs["plm_profile"]["output_schema"]["properties"]) == {
        "length",
        "mean_pll",
        "lowest_positions",
        "calibration",
    }
    assert "0-100" in specs["fold_confidence"]["description"]
