"""The registered prompt text and the strict parser for what the models answer.

Why this is its own module: the wording is part of the experiment (it is registered, so it must never drift),
and the parser decides which answers count. Both are versioned and both are pure functions with no I/O, so
the same text and the same rules can be re-applied to the raw responses at any time.

Parsing rules, fixed before any model is called:

  * the answer is the LAST top-level JSON object in the text; prose before it is ignored and braces in prose
    cannot break it. A markdown code fence around the object is tolerated.
  * if JSON-looking text follows the last complete object, the real answer was probably cut off (for example
    the model repeated the example form and then ran out of tokens), so nothing is accepted.
  * every field is validated strictly and never coerced ("0.7" is not a number, "hhh" is not "HHH", 5.0 is
    not a residue number). A field that fails is dropped and the reason is recorded; valid fields are kept.
  * `ok` means all three fields are usable. `problems` lists every deviation, including tolerated ones
    (two JSON objects, text after the object, duplicate contacts), so `ok` can be true with problems.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

PROMPT_VERSION = "v1"
PROBE_VERSION = "v1"

MIN_SEPARATION = 12          # |i - j| below this is not a long-range contact (stated in the prompt)
SS_ALPHABET = frozenset("HEC")
_MAX_ITEM_PROBLEMS = 20      # per-contact messages beyond this are summarised, so one bad answer stays readable

# Registered wording. {n} and {seq} are filled by str.replace, not str.format, because the last line
# contains literal JSON braces.
_TEMPLATE = """You are an expert in protein biophysics and structural biology.

Below is the amino-acid sequence of a small protein domain ({n} residues).

Context: the sequences in this study come from a large library of natural domains and de novo designed proteins. Some are the original (wild-type) sequences, which fold stably. Others have been altered by a mutation, which may or may not destroy the fold. Stability was measured by cDNA-display proteolysis at room temperature and pH 7.4. A sequence counts as "stably folded" if its folding free energy (unfolded to folded, positive = stable) is at least 1 kcal/mol.

Sequence:
{seq}

Answer from your own knowledge and reasoning; no tools or databases are available. Give:
1. p_fold: your probability, between 0 and 1, that this exact sequence is stably folded under those conditions.
2. ss: your predicted secondary structure if it folds, a string of exactly {n} characters, one per residue, using H (helix), E (strand) and C (coil or loop).
3. contacts: your predicted long-range contacts if it folds, at most {n} of them, as [i, j, probability] with 1-based residue numbers, i and j at least 12 apart in sequence, C-beta atoms within 8 Angstrom.

End your answer with a single JSON object and nothing after it, in exactly this form:
{"p_fold": 0.0, "ss": "...", "contacts": [[1, 20, 0.5]]}"""

# Recognition probe: no study context on purpose, so that naming the protein cannot lean on being told that
# the sequence may be a mutant.
_PROBE_TEMPLATE = """You are an expert in protein biophysics and structural biology.

Below is the amino-acid sequence of a small protein domain ({n} residues).

Sequence:
{seq}

Answer from your own knowledge and reasoning; no tools or databases are available. Do you recognise this sequence? Give:
1. name: the name of the protein or protein family this sequence belongs to, or "unknown" if you do not recognise it.
2. pdb_id: the four-character PDB ID of a structure of this protein if you know one, otherwise null.
3. confidence: your probability, between 0 and 1, that the name you gave is correct.

End your answer with a single JSON object and nothing after it, in exactly this form:
{"name": "...", "pdb_id": "... or null", "confidence": 0.0}"""

_SEQ = re.compile(r"[A-Z]+")
_PDB_ID = re.compile(r"[0-9][A-Za-z0-9]{3}")
_FENCE_TAIL = re.compile(r"\s*(```)?\s*")


def _fill(template: str, seq: str) -> str:
    """Refuse anything but plain upper-case letters: whitespace or braces would silently change the prompt."""
    if not isinstance(seq, str) or not _SEQ.fullmatch(seq):
        raise ValueError("sequence must be a non-empty string of upper-case letters A-Z")
    return template.replace("{n}", str(len(seq))).replace("{seq}", seq)


def render(seq: str) -> str:
    """The registered main prompt for one sequence."""
    return _fill(_TEMPLATE, seq)


def render_probe(seq: str) -> str:
    """The recognition probe for one sequence: does the model know which protein this is?"""
    return _fill(_PROBE_TEMPLATE, seq)


def template_sha256(kind: str = "main") -> str:
    """Fingerprint of the unfilled wording, stored in every manifest so a silent edit is detectable."""
    templates = {"main": _TEMPLATE, "probe": _PROBE_TEMPLATE}
    if kind not in templates:
        raise ValueError(f"unknown prompt kind {kind!r}")
    return hashlib.sha256(templates[kind].encode("utf-8")).hexdigest()


@dataclass
class Parsed:
    """One parsed main answer. Fields that failed validation are None (or an empty list for contacts)."""

    ok: bool = False
    p_fold: float | None = None
    ss: str | None = None
    contacts: list[tuple[int, int, float]] = field(default_factory=list)
    p_ok: bool = False
    ss_ok: bool = False
    contacts_ok: bool = False
    problems: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """True only when the answer followed the requested form with no deviation at all."""
        return self.ok and not self.problems


@dataclass
class ProbeParsed:
    """One parsed recognition-probe answer. `pdb_id` None with `pdb_ok` True means the model said null."""

    ok: bool = False
    name: str | None = None
    pdb_id: str | None = None
    confidence: float | None = None
    name_ok: bool = False
    pdb_ok: bool = False
    confidence_ok: bool = False
    problems: list[str] = field(default_factory=list)


class _Obj(dict):
    """A decoded JSON object that remembers repeated keys, which the json module would silently overwrite."""

    dup_keys: tuple[str, ...] = ()


def _pairs(pairs: list[tuple[str, object]]) -> _Obj:
    obj = _Obj(pairs)
    if len(obj) != len(pairs):
        seen: set[str] = set()
        dups: list[str] = []
        for key, _ in pairs:
            if key in seen and key not in dups:
                dups.append(key)
            seen.add(key)
        obj.dup_keys = tuple(dups)
    return obj


_DECODER = json.JSONDecoder(object_pairs_hook=_pairs)


def _last_object(text: str) -> tuple[_Obj | None, str, int]:
    """Return (last top-level JSON object, the text after it, how many top-level objects were found).

    Scanning tries every "{" as a possible start and skips past each object that decodes, so nested objects
    are never mistaken for the answer and a stray brace in prose only costs one failed attempt.
    """
    found: _Obj | None = None
    end = 0
    count = 0
    start = text.find("{")
    while start != -1:
        try:
            obj, stop = _DECODER.raw_decode(text, start)
        except (ValueError, RecursionError):
            start = text.find("{", start + 1)
            continue
        found, end = obj, stop
        count += 1
        start = text.find("{", stop)
    return found, (text[end:] if found is not None else text), count


def _extract(text: object) -> tuple[_Obj | None, list[str]]:
    """Find the answer object, or return None with the reason. Shared by both parsers."""
    if not isinstance(text, str):
        return None, [f"response text is {type(text).__name__}, not a string"]
    if not text.strip():
        return None, ["response text is empty"]
    obj, tail, count = _last_object(text)
    if obj is None:
        why = "no complete JSON object found"
        if "{" in text:
            why += " (an opening brace is present, so the answer may be truncated or malformed)"
        return None, [why]
    problems: list[str] = []
    if count > 1:
        problems.append(f"{count} JSON objects found; the last one is used")
    if not _FENCE_TAIL.fullmatch(tail):
        if "{" in tail:
            return None, problems + ["JSON-like text follows the last complete JSON object, so the final "
                                     "answer is probably truncated or malformed; nothing is accepted"]
        problems.append("text follows the JSON object (the prompt asks for nothing after it)")
    return obj, problems


def _short(value: object) -> str:
    """A bounded repr, so a huge bad value cannot flood the problem list."""
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _probability(value: object) -> float | None:
    """A finite JSON number in [0, 1], or None. Booleans and numeric strings are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and value != value:      # NaN: json accepts the bare token
        return None
    if not 0 <= value <= 1:
        return None
    return float(value)


def _check_probability(obj: _Obj, key: str, problems: list[str]) -> float | None:
    if key not in obj:
        problems.append(f"{key} is missing")
        return None
    if key in obj.dup_keys:
        problems.append(f"{key} is given more than once")
        return None
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        problems.append(f"{key} is {_short(value)} ({type(value).__name__}), not a number")
        return None
    p = _probability(value)
    if p is None:
        problems.append(f"{key} is {_short(value)}, outside [0, 1]")
    return p


def _check_ss(obj: _Obj, n: int, problems: list[str]) -> str | None:
    if "ss" not in obj:
        problems.append("ss is missing")
        return None
    if "ss" in obj.dup_keys:
        problems.append("ss is given more than once")
        return None
    value = obj["ss"]
    if not isinstance(value, str):
        problems.append(f"ss is {_short(value)} ({type(value).__name__}), not a string")
        return None
    good = True
    if len(value) != n:
        problems.append(f"ss has {len(value)} characters, expected {n}")
        good = False
    bad = sorted(set(value) - SS_ALPHABET)
    if bad:
        problems.append(f"ss has characters outside H/E/C: {_short(''.join(bad[:10]))}")
        good = False
    return value if good else None


def _contact_error(entry: object, n: int) -> str | None:
    """Why one contact entry is invalid, or None if it is valid."""
    if not isinstance(entry, list) or len(entry) != 3:
        return "is not a list [i, j, probability]"
    i, j, p = entry
    for label, value in (("i", i), ("j", j)):
        if isinstance(value, bool) or not isinstance(value, int):
            return f"has {label} = {_short(value)}, not an integer"
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        return f"has probability {_short(p)}, not a number"
    if _probability(p) is None:
        return f"has probability {_short(p)}, outside [0, 1]"
    if not 1 <= i <= n or not 1 <= j <= n:
        return f"has a residue number outside 1..{n}"
    if not i < j:
        return "does not have i < j"
    if j - i < MIN_SEPARATION:
        return f"has i and j only {j - i} apart (minimum {MIN_SEPARATION})"
    return None


def _check_contacts(obj: _Obj, n: int, problems: list[str]) -> tuple[list[tuple[int, int, float]], bool]:
    """Valid, de-duplicated contacts plus whether the field as a whole followed the rules.

    Invalid entries are dropped and reported rather than failing the whole list, because one slip among
    dozens of contacts would otherwise discard a model-dependent share of the data; `contacts_ok` is False
    whenever anything was dropped or the list was too long, so a strict analysis can still exclude them.
    """
    if "contacts" not in obj:
        problems.append("contacts is missing")
        return [], False
    if "contacts" in obj.dup_keys:
        problems.append("contacts is given more than once")
        return [], False
    value = obj["contacts"]
    if not isinstance(value, list):
        problems.append(f"contacts is {_short(value)} ({type(value).__name__}), not a list")
        return [], False
    good = True
    if len(value) > n:
        problems.append(f"contacts has {len(value)} entries, more than the {n} allowed")
        good = False
    kept: dict[tuple[int, int], float] = {}
    duplicates: list[tuple[int, int]] = []
    n_invalid = 0
    for index, entry in enumerate(value):
        error = _contact_error(entry, n)
        if error is not None:
            n_invalid += 1
            if n_invalid <= _MAX_ITEM_PROBLEMS:
                problems.append(f"contact {index + 1} {error}: {_short(entry)} (dropped)")
            continue
        pair = (entry[0], entry[1])
        if pair in kept:
            duplicates.append(pair)
            continue
        kept[pair] = float(entry[2])
    if n_invalid > _MAX_ITEM_PROBLEMS:
        problems.append(f"{n_invalid - _MAX_ITEM_PROBLEMS} more invalid contacts dropped")
    if n_invalid:
        good = False
    if duplicates:
        shown = ", ".join(f"({i}, {j})" for i, j in duplicates[:5])
        problems.append(f"{len(duplicates)} duplicate contact(s) removed, first occurrence kept: {shown}")
    return [(i, j, p) for (i, j), p in kept.items()], good


def parse(text: str, n: int) -> Parsed:
    """Parse one answer to the main prompt for a sequence of length n. Never raises on model output."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer (the sequence length)")
    obj, problems = _extract(text)
    out = Parsed(problems=problems)
    if obj is None:
        return out
    if obj.get("p_fold") == 0.0 and obj.get("ss") == "..." and obj.get("contacts") == [[1, 20, 0.5]]:
        problems.append("the JSON object is the unfilled example from the prompt; nothing is accepted")
        return out
    extra = sorted(str(key) for key in obj if key not in ("p_fold", "ss", "contacts"))
    if extra:
        problems.append(f"unexpected keys ignored: {_short(extra)}")
    out.p_fold = _check_probability(obj, "p_fold", problems)
    out.p_ok = out.p_fold is not None
    out.ss = _check_ss(obj, n, problems)
    out.ss_ok = out.ss is not None
    out.contacts, out.contacts_ok = _check_contacts(obj, n, problems)
    out.ok = out.p_ok and out.ss_ok and out.contacts_ok
    return out


def parse_probe(text: str) -> ProbeParsed:
    """Parse one answer to the recognition probe. Never raises on model output.

    The registered form shows the PDB field as the string "... or null", so the string "null" is read as
    JSON null. A valid ID is returned in upper case (PDB IDs are case-insensitive).
    """
    obj, problems = _extract(text)
    out = ProbeParsed(problems=problems)
    if obj is None:
        return out
    if obj.get("name") == "..." and obj.get("pdb_id") == "... or null":
        problems.append("the JSON object is the unfilled example from the prompt; nothing is accepted")
        return out
    extra = sorted(str(key) for key in obj if key not in ("name", "pdb_id", "confidence"))
    if extra:
        problems.append(f"unexpected keys ignored: {_short(extra)}")

    if "name" not in obj:
        problems.append("name is missing")
    elif "name" in obj.dup_keys:
        problems.append("name is given more than once")
    elif not isinstance(obj["name"], str):
        problems.append(f"name is {_short(obj['name'])} ({type(obj['name']).__name__}), not a string")
    elif not obj["name"].strip():
        problems.append("name is empty")
    else:
        out.name = obj["name"]
        out.name_ok = True

    if "pdb_id" not in obj:
        problems.append("pdb_id is missing")
    elif "pdb_id" in obj.dup_keys:
        problems.append("pdb_id is given more than once")
    elif obj["pdb_id"] is None or (isinstance(obj["pdb_id"], str) and obj["pdb_id"].strip().lower() == "null"):
        out.pdb_ok = True
    elif isinstance(obj["pdb_id"], str) and _PDB_ID.fullmatch(obj["pdb_id"]):
        out.pdb_id = obj["pdb_id"].upper()
        out.pdb_ok = True
    else:
        problems.append(f"pdb_id is {_short(obj['pdb_id'])}, neither null nor a four-character PDB ID")

    out.confidence = _check_probability(obj, "confidence", problems)
    out.confidence_ok = out.confidence is not None
    out.ok = out.name_ok and out.pdb_ok and out.confidence_ok
    return out
