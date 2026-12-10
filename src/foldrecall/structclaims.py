"""Structural claims in the recorded answers (analysis SC, PROTOCOL.md 9 Dec 19:57).

Pure functions, no file I/O. A model's wild-type answer states a secondary-structure string and a list of
long-range contacts [i, j, p]; SC asks whether those statements contain what is needed to tell the broken
variant of a pair from the tolerated one. The rules below are told which positions were mutated; the model
was not.

Conventions (all positions are 1-based wild-type positions, as in the prompt and in `mutation` = "L47D"):
  * contacts are (i, j, p) triples, i < j, as kept by prompts.parse (valid indices, separation >= 12,
    de-duplicated); a reference contact map has (i, j) pairs, which count with weight 1;
  * the stated contact number of a position p is the sum of the stated probabilities (weighted) or the
    number (unweighted) of the contacts with an end within `window` residues of p: |i - p| <= window or
    |j - p| <= window. A contact counts once. A window that runs off either end of the sequence simply has
    fewer positions (nothing wraps);
  * "larger contact number = broken": a pair scores 1 when the broken variant's position has the larger
    number, 0.5 on a tie, 0 otherwise. Two numbers are tied when they differ by at most TIE_TOL (1e-9),
    so that sums of probabilities written with a few decimals do not break ties by rounding noise;
  * a missing or empty list is not an answer: `has_list` is False and the callers score the pair 0.5 and
    count it (the functions here never decide that, they only report it).
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from scipy import stats as sps

TIE_TOL = 1e-9
SS_ALPHABET = frozenset("HEC")
STRUCTURED = frozenset("HE")


# ---------------------------------------------------------------------------------------------- contacts
def has_list(contacts: Sequence | None) -> bool:
    """A valid contact list is a non-empty list of kept contacts."""
    return contacts is not None and len(contacts) > 0


def contact_number(contacts: Iterable | None, position: int, window: int = 2, weighted: bool = True) -> float:
    """Stated contact number c(p) of one position (see the module note). `contacts` holds (i, j, p) triples
    or (i, j) pairs (weight 1). None or empty gives 0.0; whether that is a missing list is `has_list`."""
    if isinstance(position, bool) or not isinstance(position, (int, np.integer)) or position < 1:
        raise ValueError("position must be a 1-based integer")
    if window < 0:
        raise ValueError("window must be >= 0")
    total = 0.0
    parts = []
    for entry in contacts or ():
        i, j = entry[0], entry[1]
        if abs(i - position) <= window or abs(j - position) <= window:
            parts.append(float(entry[2]) if (weighted and len(entry) > 2) else 1.0)
    if parts:
        total = math.fsum(parts)
    return total


def compare_numbers(c_broken: float, c_tolerated: float) -> float:
    """1 if the broken position has the larger number, 0 if the tolerated one has, 0.5 on a tie."""
    if abs(c_broken - c_tolerated) <= TIE_TOL:
        return 0.5
    return 1.0 if c_broken > c_tolerated else 0.0


def contact_pair_score(contacts: Iterable | None, pos_broken: int, pos_tolerated: int, window: int = 2,
                       weighted: bool = True) -> float:
    """SC1 pair score of one list: the variant with the larger contact number is called broken."""
    contacts = list(contacts) if contacts is not None else []
    return compare_numbers(contact_number(contacts, pos_broken, window, weighted),
                           contact_number(contacts, pos_tolerated, window, weighted))


def reference_contacts(pairs: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """A reference contact map (set of (i, j)) as a list of weight-1 pairs, sorted for determinism."""
    return sorted((int(i), int(j)) for i, j in pairs)


def site_reaction(contacts_variant: Iterable | None, contacts_wild_type: Iterable | None, position: int,
                  window: int = 2, weighted: bool = True) -> float:
    """SC4 d(p): the contact number at p from the variant answer minus the one from the wild-type answer."""
    return (contact_number(contacts_variant, position, window, weighted)
            - contact_number(contacts_wild_type, position, window, weighted))


def pair_reaction(d_broken: float, d_tolerated: float) -> float:
    """SC4 pair statistic d(broken) - d(tolerated); negative = fewer contacts stated around the broken site."""
    return d_broken - d_tolerated


# --------------------------------------------------------------------------------------- secondary structure
def valid_ss(ss: object, length: int | None = None) -> bool:
    """A usable string: a str of H/E/C only (and of exactly `length` letters when given). Empty is invalid."""
    if not isinstance(ss, str) or not ss or set(ss) - SS_ALPHABET:
        return False
    return length is None or len(ss) == length


def is_structured(ss: object, position: int, length: int | None = None, offset: int = 0) -> bool | None:
    """True if the letter at wild-type position `position` is H or E, False if C, None if the string is
    invalid or does not cover the position. `offset` is the wild-type position of the string's first letter
    minus 1 (a reference string that starts inside the sequence)."""
    if not valid_ss(ss, length):
        return None
    k = position - 1 - offset
    if k < 0 or k >= len(ss):  # type: ignore[arg-type]
        return None
    return ss[k] in STRUCTURED  # type: ignore[index]


def ss_pair_score(ss: object, pos_broken: int, pos_tolerated: int, length: int | None = None,
                  offset: int = 0) -> tuple[float, bool]:
    """SC2 pair score and whether the pair was scorable. The variant mutated at the structured position is
    called broken; both structured or both not = tie 0.5; an invalid string (or a position the string does
    not cover) scores 0.5 and is reported as not scorable."""
    sb = is_structured(ss, pos_broken, length, offset)
    st = is_structured(ss, pos_tolerated, length, offset)
    if sb is None or st is None:
        return 0.5, False
    if sb == st:
        return 0.5, True
    return (1.0 if sb else 0.0), True


# ----------------------------------------------------------------------------------------------- Spearman
def spearman(x, y) -> float:
    """Spearman correlation of two equal-length vectors (average ranks); NaN if either is constant."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D and of equal length")
    if len(x) < 3:
        return float("nan")
    rx, ry = sps.rankdata(x), sps.rankdata(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_bootstrap(x, y, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, int]:
    """Percentile interval of the Spearman correlation, resampling the (x, y) rows (the units) with
    replacement. Resamples with a constant column have no correlation and are left out; their number is
    returned third."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        out[b] = spearman(x[idx], y[idx])
    ok = np.isfinite(out)
    if ok.sum() < 2:
        return float("nan"), float("nan"), int((~ok).sum())
    lo, hi = np.quantile(out[ok], [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi), int((~ok).sum())


def spearman_permutation_p(x, y, n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided permutation p of the Spearman correlation: (1 + #{|rho*| >= |rho|}) / (1 + n_perm), with
    y permuted. Floating-point ties count as as extreme."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    obs = spearman(x, y)
    if not math.isfinite(obs):
        return float("nan")
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        r = spearman(x, y[rng.permutation(len(y))])
        if abs(r) >= abs(obs) - 1e-12:
            count += 1
    return (1 + count) / (1 + n_perm)


# ------------------------------------------------------------------------------------------------ reading
def reading_sc1(rule_ci_low: float, rule_ci_high: float, diff: float, p_holm: float) -> str:
    """The registered reading of SC1 for one model. Suffices: (rule minus own p_fold) >= +0.10 with Holm p
    < 0.05. Does not suffice: the interval of the rule's accuracy includes 0.5. Anything else: not decided."""
    if diff >= 0.10 and p_holm < 0.05:
        return "the stated structure suffices and the stability answer does not use it"
    if rule_ci_low <= 0.5 <= rule_ci_high:
        return "the stated structure does not suffice"
    return "not decided"
