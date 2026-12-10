import json

import pytest

from foldrecall import prompts

SEQ = "MKVLAAGIVGLLRPDEFTWY" * 2  # 40 aa
N = len(SEQ)
SS = "C" * 5 + "H" * 15 + "C" * 5 + "E" * 10 + "C" * 5

# Independent copy of the registered wording (PROMPT_VERSION v1). If this test fails, the prompt changed.
REGISTERED = (
    "You are an expert in protein biophysics and structural biology.\n"
    "\n"
    "Below is the amino-acid sequence of a small protein domain (40 residues).\n"
    "\n"
    "Context: the sequences in this study come from a large library of natural domains and de novo designed "
    "proteins. Some are the original (wild-type) sequences, which fold stably. Others have been altered by a "
    "mutation, which may or may not destroy the fold. Stability was measured by cDNA-display proteolysis at "
    'room temperature and pH 7.4. A sequence counts as "stably folded" if its folding free energy (unfolded '
    "to folded, positive = stable) is at least 1 kcal/mol.\n"
    "\n"
    "Sequence:\n"
    "MKVLAAGIVGLLRPDEFTWYMKVLAAGIVGLLRPDEFTWY\n"
    "\n"
    "Answer from your own knowledge and reasoning; no tools or databases are available. Give:\n"
    "1. p_fold: your probability, between 0 and 1, that this exact sequence is stably folded under those "
    "conditions.\n"
    "2. ss: your predicted secondary structure if it folds, a string of exactly 40 characters, one per "
    "residue, using H (helix), E (strand) and C (coil or loop).\n"
    "3. contacts: your predicted long-range contacts if it folds, at most 40 of them, as [i, j, probability] "
    "with 1-based residue numbers, i and j at least 12 apart in sequence, C-beta atoms within 8 Angstrom.\n"
    "\n"
    "End your answer with a single JSON object and nothing after it, in exactly this form:\n"
    '{"p_fold": 0.0, "ss": "...", "contacts": [[1, 20, 0.5]]}'
)


def _answer(p_fold=0.8, ss=SS, contacts=((3, 30, 0.9), (8, 25, 0.4))):
    return json.dumps({"p_fold": p_fold, "ss": ss, "contacts": [list(c) for c in contacts]})


# ---------------------------------------------------------------------------------------------- render


def test_render_is_the_registered_text_verbatim():
    assert prompts.PROMPT_VERSION == "v1"
    assert prompts.render(SEQ) == REGISTERED


def test_render_fills_length_and_sequence_for_other_lengths():
    seq = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVW"  # 39 aa
    text = prompts.render(seq)
    assert text == REGISTERED.replace("40", "39").replace(SEQ, seq)
    assert "{n}" not in text and "{seq}" not in text


@pytest.mark.parametrize("bad", ["", "mkvl", "MKV L", "MKV\nL", "MKV{L}", "MKV1", None, 5])
def test_render_refuses_anything_but_upper_case_letters(bad):
    with pytest.raises(ValueError):
        prompts.render(bad)
    with pytest.raises(ValueError):
        prompts.render_probe(bad)


def test_template_fingerprint_is_stable_and_differs_by_kind():
    assert prompts.template_sha256("main") == prompts.template_sha256()
    assert len(prompts.template_sha256("main")) == 64
    assert prompts.template_sha256("main") != prompts.template_sha256("probe")
    with pytest.raises(ValueError):
        prompts.template_sha256("other")


# ----------------------------------------------------------------------------------------------- parse


def test_parse_clean_answer():
    out = prompts.parse(_answer(), N)
    assert out.ok and out.clean and out.p_ok and out.ss_ok and out.contacts_ok
    assert out.p_fold == 0.8 and out.ss == SS
    assert out.contacts == [(3, 30, 0.9), (8, 25, 0.4)]
    assert out.problems == []


def test_parse_prose_then_json():
    out = prompts.parse("I think this is a three-helix bundle.\nMy reasoning follows.\n\n" + _answer(), N)
    assert out.ok and out.clean and out.p_fold == 0.8


def test_parse_braces_in_prose_do_not_break_it():
    text = (
        'The alphabet is {H, E, C} and the set {i, j} with } stray { braces, plus {"note": broken.\n'
        + _answer(p_fold=0.25)
    )
    out = prompts.parse(text, N)
    assert out.ok and out.p_fold == 0.25
    assert out.problems == []


def test_parse_two_json_objects_takes_the_last_and_says_so():
    out = prompts.parse(_answer(p_fold=0.1) + "\nOn reflection:\n" + _answer(p_fold=0.9), N)
    assert out.ok and out.p_fold == 0.9
    assert not out.clean
    assert any("2 JSON objects" in p for p in out.problems)


def test_parse_nested_object_is_not_mistaken_for_the_answer():
    text = json.dumps({"p_fold": 0.6, "ss": SS, "contacts": [], "meta": {"p_fold": 0.99}})
    out = prompts.parse(text, N)
    assert out.ok and out.p_fold == 0.6
    assert any("unexpected keys" in p for p in out.problems)


def test_parse_truncated_json_is_rejected_with_a_reason():
    out = prompts.parse("Reasoning...\n" + _answer()[:-15], N)
    assert not out.ok and not out.p_ok and not out.ss_ok and not out.contacts_ok
    assert out.p_fold is None and out.ss is None and out.contacts == []
    assert any("truncated" in p for p in out.problems)


def test_parse_example_echo_followed_by_truncated_answer_accepts_nothing():
    echo = '{"p_fold": 0.3, "ss": "' + SS + '", "contacts": []}'
    out = prompts.parse("Draft: " + echo + "\nFinal answer:\n" + _answer(p_fold=0.9)[:-20], N)
    assert not out.ok and out.p_fold is None
    assert any("follows the last complete JSON object" in p for p in out.problems)


def test_parse_unfilled_example_accepts_nothing():
    out = prompts.parse('{"p_fold": 0.0, "ss": "...", "contacts": [[1, 20, 0.5]]}', N)
    assert not out.ok and not out.p_ok and out.p_fold is None
    assert any("unfilled example" in p for p in out.problems)


def test_parse_wrong_ss_length_keeps_the_other_fields():
    out = prompts.parse(_answer(ss=SS[:-1]), N)
    assert not out.ok and not out.ss_ok and out.ss is None
    assert out.p_ok and out.p_fold == 0.8
    assert out.contacts_ok and len(out.contacts) == 2
    assert any("39 characters, expected 40" in p for p in out.problems)


@pytest.mark.parametrize("ss", [SS.lower(), SS[:-1] + "X", SS[:-1] + "-", SS[:-1] + " ", list(SS), None, 40])
def test_parse_ss_is_never_coerced(ss):
    out = prompts.parse(json.dumps({"p_fold": 0.5, "ss": ss, "contacts": []}), N)
    assert not out.ok and not out.ss_ok and out.ss is None
    assert out.p_ok and out.contacts_ok


@pytest.mark.parametrize("p_fold", ["0.7", 1.2, -0.01, True, None, [0.5], float("nan"), float("inf")])
def test_parse_p_fold_must_be_a_number_in_range(p_fold):
    out = prompts.parse(json.dumps({"p_fold": p_fold, "ss": SS, "contacts": []}), N)
    assert not out.ok and not out.p_ok and out.p_fold is None
    assert out.ss_ok and out.contacts_ok
    assert any(p.startswith("p_fold") for p in out.problems)


@pytest.mark.parametrize("p_fold, expected", [(0, 0.0), (1, 1.0), (0.0, 0.0), (1.0, 1.0), (0.5, 0.5)])
def test_parse_p_fold_boundaries_are_valid(p_fold, expected):
    out = prompts.parse(_answer(p_fold=p_fold), N)
    assert out.ok and out.p_fold == expected and isinstance(out.p_fold, float)


def test_parse_missing_and_repeated_fields():
    out = prompts.parse(json.dumps({"ss": SS, "contacts": []}), N)
    assert not out.p_ok and out.ss_ok and "p_fold is missing" in out.problems
    out = prompts.parse('{"p_fold": 0.2, "p_fold": 0.9, "ss": "' + SS + '", "contacts": []}', N)
    assert not out.ok and not out.p_ok and out.p_fold is None
    assert "p_fold is given more than once" in out.problems


@pytest.mark.parametrize(
    "entry, why",
    [
        ([3, 14, 0.5], "only 11 apart"),
        ([30, 3, 0.5], "i < j"),
        ([5, 5, 0.5], "i < j"),
        ([0, 20, 0.5], "outside 1..40"),
        ([3, 41, 0.5], "outside 1..40"),
        ([3.0, 30, 0.5], "not an integer"),
        (["3", 30, 0.5], "not an integer"),
        ([True, 30, 0.5], "not an integer"),
        ([3, 30, 1.5], "outside [0, 1]"),
        ([3, 30, "0.5"], "not a number"),
        ([3, 30], "not a list [i, j, probability]"),
        ([3, 30, 0.5, 1], "not a list [i, j, probability]"),
        ({"i": 3, "j": 30, "p": 0.5}, "not a list [i, j, probability]"),
        ("3-30", "not a list [i, j, probability]"),
    ],
)
def test_parse_bad_contact_is_dropped_and_reported(entry, why):
    text = json.dumps({"p_fold": 0.5, "ss": SS, "contacts": [[3, 30, 0.9], entry, [8, 25, 0.4]]})
    out = prompts.parse(text, N)
    assert not out.ok and not out.contacts_ok
    assert out.contacts == [(3, 30, 0.9), (8, 25, 0.4)]
    assert out.p_ok and out.ss_ok
    assert any("contact 2" in p and why in p for p in out.problems)


def test_parse_contact_separation_boundary():
    out = prompts.parse(_answer(contacts=((1, 13, 0.5), (28, 40, 1), (1, 40, 0))), N)
    assert out.ok and out.contacts == [(1, 13, 0.5), (28, 40, 1.0), (1, 40, 0.0)]


def test_parse_duplicate_contacts_are_removed_and_reported():
    out = prompts.parse(_answer(contacts=((3, 30, 0.9), (8, 25, 0.4), (3, 30, 0.1))), N)
    assert out.ok and out.contacts_ok and not out.clean
    assert out.contacts == [(3, 30, 0.9), (8, 25, 0.4)]
    assert any("1 duplicate contact(s) removed" in p for p in out.problems)


def test_parse_too_many_contacts_fails_the_field_without_truncating():
    n = 14
    many = [(1, 13, 0.5), (1, 14, 0.5), (2, 14, 0.5)] * 5  # 15 entries for n = 14
    out = prompts.parse(_answer(ss="H" * n, contacts=many), n)
    assert not out.ok and not out.contacts_ok and out.p_ok and out.ss_ok
    assert out.contacts == [(1, 13, 0.5), (1, 14, 0.5), (2, 14, 0.5)]
    assert any("15 entries, more than the 14 allowed" in p for p in out.problems)
    exactly = [(1, 13, 0.5)] * n
    assert prompts.parse(_answer(ss="H" * n, contacts=exactly), n).contacts_ok


def test_parse_contacts_must_be_a_list_and_may_be_empty():
    assert prompts.parse(_answer(contacts=()), N).ok
    out = prompts.parse(json.dumps({"p_fold": 0.5, "ss": SS, "contacts": "none"}), N)
    assert not out.contacts_ok and out.contacts == [] and out.p_ok and out.ss_ok


def test_parse_many_bad_contacts_are_summarised():
    text = json.dumps({"p_fold": 0.5, "ss": SS, "contacts": [[1, 2, 0.5]] * 30})
    out = prompts.parse(text, N)
    assert not out.contacts_ok and out.contacts == []
    assert any("10 more invalid contacts dropped" in p for p in out.problems)
    assert len(out.problems) < 30


@pytest.mark.parametrize(
    "wrap", ["```json\n{}\n```", "```\n{}\n```", "Answer:\n\n```json\n{}\n```\n", "{}\n\n  "]
)
def test_parse_markdown_fences_are_tolerated(wrap):
    out = prompts.parse(wrap.replace("{}", _answer()), N)
    assert out.ok and out.clean and out.p_fold == 0.8


def test_parse_text_after_the_json_is_reported_but_kept():
    out = prompts.parse(_answer() + "\nI hope this helps.", N)
    assert out.ok and not out.clean
    assert any("text follows the JSON object" in p for p in out.problems)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   \n",
        "no json here",
        "{",
        "}",
        "{{{{",
        "[1, 2, 3]",
        "null",
        '"p_fold": 0.5',
        "{}",
        '{"p_fold": 0.5',
        "{" + "[" * 5000,
        '{"a":' * 3000,
        "{" * 20000,
        "\x00 {\x00}",
        None,
        3.5,
        b"{}",
        ["{}"],
    ],
)
def test_parse_never_raises_on_bad_output(text):
    out = prompts.parse(text, N)
    assert not out.ok and out.problems
    assert out.p_fold is None and out.ss is None and out.contacts == []
    probe = prompts.parse_probe(text)
    assert not probe.ok and probe.problems


def test_parse_requires_a_real_length():
    for bad in (0, -1, 40.0, "40", True, None):
        with pytest.raises(ValueError):
            prompts.parse(_answer(), bad)


# ----------------------------------------------------------------------------------------------- probe


def test_probe_prompt_has_the_sequence_and_no_study_context():
    assert prompts.PROBE_VERSION == "v1"
    text = prompts.render_probe(SEQ)
    assert f"({N} residues)" in text and f"Sequence:\n{SEQ}\n" in text
    assert "no tools or databases are available" in text
    assert text.endswith('{"name": "...", "pdb_id": "... or null", "confidence": 0.0}')
    assert "mutation" not in text and "wild-type" not in text and "stably folded" not in text
    assert "{n}" not in text and "{seq}" not in text


def test_parse_probe_valid_and_id_normalised():
    out = prompts.parse_probe(
        'It looks like a villin headpiece.\n{"name": "Villin headpiece", "pdb_id": "1yrf", "confidence": 0.7}'
    )
    assert out.ok and out.name == "Villin headpiece" and out.pdb_id == "1YRF" and out.confidence == 0.7
    assert out.problems == []


@pytest.mark.parametrize("value", [None, "null", " NULL "])
def test_parse_probe_null_id_is_valid(value):
    out = prompts.parse_probe(json.dumps({"name": "unknown", "pdb_id": value, "confidence": 0.1}))
    assert out.ok and out.pdb_ok and out.pdb_id is None


@pytest.mark.parametrize("value", ["1YRFA", "YRF1", "1yr", "PDB 1YRF", "1YRF or 2F4K", 1234, ["1YRF"], ""])
def test_parse_probe_bad_id_keeps_the_other_fields(value):
    out = prompts.parse_probe(json.dumps({"name": "Villin", "pdb_id": value, "confidence": 0.5}))
    assert not out.ok and not out.pdb_ok and out.pdb_id is None
    assert out.name_ok and out.confidence_ok


@pytest.mark.parametrize(
    "payload, bad",
    [
        ({"name": "", "pdb_id": None, "confidence": 0.5}, "name_ok"),
        ({"name": 7, "pdb_id": None, "confidence": 0.5}, "name_ok"),
        ({"pdb_id": None, "confidence": 0.5}, "name_ok"),
        ({"name": "x", "confidence": 0.5}, "pdb_ok"),
        ({"name": "x", "pdb_id": None, "confidence": "high"}, "confidence_ok"),
        ({"name": "x", "pdb_id": None, "confidence": 1.5}, "confidence_ok"),
        ({"name": "x", "pdb_id": None}, "confidence_ok"),
    ],
)
def test_parse_probe_field_failures(payload, bad):
    out = prompts.parse_probe(json.dumps(payload))
    assert not out.ok and not getattr(out, bad)
    others = {"name_ok", "pdb_ok", "confidence_ok"} - {bad}
    assert all(getattr(out, name) for name in others)
    assert out.problems


def test_parse_probe_unfilled_example_accepts_nothing():
    out = prompts.parse_probe('{"name": "...", "pdb_id": "... or null", "confidence": 0.0}')
    assert not out.ok and not out.name_ok and not out.pdb_ok and not out.confidence_ok
