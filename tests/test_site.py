"""The project page (site/) shows only what the repository's tables and demo recordings hold, and loads nothing external."""

import importlib.util
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SITE = ROOT / "site"


def _load_generator():
    spec = importlib.util.spec_from_file_location("make_site_data", ROOT / "steps" / "make_site_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _data() -> dict:
    text = (SITE / "data.js").read_text(encoding="utf-8")
    assert text.startswith("window.FOLDRECALL = ") and text.rstrip().endswith(";")
    return json.loads(text[len("window.FOLDRECALL = ") :].rstrip().rstrip(";"))


def test_data_file_matches_the_tables_and_recordings():
    gen = _load_generator()
    data = _data()
    cache = json.loads((ROOT / "demo" / "tool_cache_demo.json").read_text(encoding="utf-8"))
    assert data["results"] == gen.results()
    assert data["tool_arm"] == gen.tool_arm()
    assert data["rules"] == gen.rules()
    assert data["wildtype_arm"] == gen.wildtype_arm()
    assert data["open_arm"] == gen.open_arm()
    assert data["ladder_arm"] == gen.ladder_arm()
    assert data["part2_arm"] == gen.part2_arm()
    assert data["pair"]["broken"] == gen.episode("broken", cache)
    assert data["pair"]["tolerated"] == gen.episode("tolerated", cache)


def test_open_model_rows_are_well_formed_and_the_page_has_its_tables():
    data = _data()
    arm, ladder = data["open_arm"], data["ladder_arm"]
    assert len(arm["rows"]) == 9 and arm["n_pairs"] == 200 and arm["n_units"] == 96
    for r in arm["rows"]:
        for key in ("answer", "likelihood"):
            assert 0.0 <= r[key]["lo"] <= r[key]["mean"] <= r[key]["hi"] <= 1.0, (r["label"], key)
        for key in ("aware_answer", "aware_likelihood"):
            assert 0.0 <= r[key]["lo"] <= r[key]["mean"] <= r[key]["hi"] <= 1.0, (r["label"], key)
    assert [r["label"] for r in ladder["registered"]][-1].startswith("The wild type")
    assert len(ladder["registered"]) == 4 and len(ladder["wildtype"]) == 7
    for r in ladder["registered"]:
        assert (
            r["lo"] <= r["difference"] <= r["hi"] and abs(r["with"] - r["without"] - r["difference"]) < 1e-9
        )
        assert 0.0 <= r["p_holm"] <= 1.0
    assert sum(r["registered"] for r in ladder["wildtype"]) == 1  # only Qwen3-8B had registered tests
    html = (SITE / "demo.html").read_text(encoding="utf-8")
    for table in ("open-table", "ladder-table", "wild-open-table"):
        assert f'id="{table}"' in html
    assert 'href="#open"' in html


def test_part2_rows_are_well_formed_and_the_page_has_its_tables():
    arm = _data()["part2_arm"]
    assert [r["model"] for r in arm["rows"]] == ["ol7b", "F1", "F0", "F3", "variant_hydropathy_sum"]
    for r in arm["rows"]:
        assert 0.0 <= r["lo"] <= r["mean"] <= r["hi"] <= 1.0, r["label"]
        assert r["n_pairs"] == 200 and r["n_units"] == 96
    assert len(arm["registered"]) == 3
    for r in arm["registered"]:
        assert r["lo"] <= r["difference"] <= r["hi"] and 0.0 <= r["p_holm"] <= 1.0, r["label"]
    m = arm["masking"]
    assert m["lo"] <= m["difference"] <= m["hi"] and 0.0 <= m["p"] <= 1.0 and m["n_units"] == 96
    c = arm["claude_masking"]
    assert c["lo"] <= c["difference"] <= c["hi"] and 0.0 <= c["p"] <= 1.0 and c["n_units"] == 96
    assert 0.0 < c["unmasked_gap"] < 0.1  # tolerated variants get the higher probability
    assert [r["label"] for r in arm["composition"]] == ["F1", "F0", "F3", "Untrained"]
    for r in arm["composition"]:
        assert (
            r["shuffled"]["lo"] <= r["shuffled"]["mean"] <= r["shuffled"]["hi"]
            and r["lo"] <= r["change"] <= r["hi"]
        )
        assert abs(r["shuffled"]["mean"] - r["real"] - r["change"]) < 1e-9 and r["shuffled"]["n_units"] == 96
    html = (SITE / "demo.html").read_text(encoding="utf-8")
    assert 'id="part2-table"' in html and 'id="part2-tests"' in html and 'href="#trained"' in html
    assert 'id="part2-shuffle"' in html


def test_wildtype_arm_rows_are_well_formed():
    arm = _data()["wildtype_arm"]
    assert [r["label"] for r in arm["rows"]] == ["Fable 5.2", "Opus 5.5", "Sonnet 5.5"]
    for r in arm["rows"]:
        assert 0.0 <= r["lo"] <= r["mean"] <= r["hi"] <= 1.0, r["label"]
        assert r["difference_lo"] <= r["difference"] <= r["difference_hi"], r["label"]
        assert abs(r["mean"] - r["variant_only"] - r["difference"]) < 1e-9, r["label"]
    assert arm["n_pairs"] == 200 and len(arm["references"]) == 3


def test_pair_is_a_matched_pair_and_scores_as_the_page_says():
    pair = _data()["pair"]
    b, t = pair["broken"], pair["tolerated"]
    assert b["domain"] == t["domain"] and b["new"] == t["new"] and b["pos"] != t["pos"]
    assert b["label"] == "broken" and t["label"] == "tolerated"
    assert b["dg"] < t["dg"]
    assert len(b["logprob"]) == len(b["sequence"]) == len(b["plddt"])
    assert b["sequence"][b["pos"] - 1] == b["new"]


def test_intervals_are_well_formed():
    for panel in _data()["results"]:
        assert len(panel["rows"]) == 10
        for r in panel["rows"]:
            assert 0.0 <= r["lo"] <= r["mean"] <= r["hi"] <= 1.0, r["id"]
            assert r["n_pairs"] > 0 and r["n_units"] > 0


def test_rule_rows_are_ordered_and_well_formed():
    rows = _data()["rules"]
    assert [r["label"] for r in rows][0] == "Burial rule"
    for r in rows:
        assert 0.0 <= r["lo"] <= r["mean"] <= r["hi"] <= 1.0, r["label"]


# The only external addresses the pages may carry, each as a plain link (<a href>), never as a loaded resource.
ALLOWED_LINKS = (
    "https://creativecommons.org/licenses/by/4.0/",
    "https://github.com/lupiochi/fold-recall",
    "https://doi.org/10.5281/zenodo.25055978",
)
AUTHOR_NAME = "luiz felipe piochi"  # the author's name is the one permitted use of the private string "luiz"


def test_nothing_private_or_external_is_shipped():
    assert {p.name for p in SITE.glob("*.html")} >= {"index.html", "demo.html"}
    for path in SITE.rglob("*"):
        if path.suffix not in {".html", ".css", ".js"}:
            continue
        text = path.read_text(encoding="utf-8").lower().replace(AUTHOR_NAME, "")
        for banned in (
            '"type":"thinking"',
            '"signature"',
            "sk-ant",
            "anthropic_key",
            "/srv/",
            "/users/",
            "@gmail",
            "luiz",
        ):
            assert banned not in text, f"{path.name} contains {banned!r}"
        if path.name in {"index.html", "demo.html", "style.css"}:
            rest = text
            for url in ALLOWED_LINKS:
                link = re.compile(rf'<a\b[^>]*\bhref="{re.escape(url)}"[^>]*>')
                assert url not in rest or link.search(rest), f"{path.name}: {url} is not a plain link"
                rest = link.sub('<a href="">', rest)
            assert "http://" not in rest and "https://" not in rest, (
                f"{path.name} loads or links an external address"
            )
        if path.name == "app.js":
            urls = re.findall(r"https?://[^\s\"'`)]+", text.replace("http://www.w3.org/2000/svg", ""))
            assert not urls, urls
