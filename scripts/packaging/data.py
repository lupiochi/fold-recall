"""Reads the repository's tables and exposes every number the page and the report show, with its source.

Nothing here computes a statistic; the only derived values are differences, ratios and rounding, each marked "derived".
"""

import csv
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
T = REPO / "results" / "tables"
P4 = T / "p4_final"


def rd(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


p4_summary = rd(P4 / "p4_summary.csv")
p4_tests = rd(P4 / "p4_tests.csv")
p4_b = rd(P4 / "p4_lmfold_b_vs_llm.csv")
p4_cost = rd(P4 / "p4_cost.csv")
b2 = rd(T / "b2_accuracy.csv")
armW_acc = rd(T / "armW_low_accuracy.csv")
armW_diff = rd(T / "armW_low_differences.csv")
p2_acc = rd(T / "p2_arm_f_accuracy.csv")
p2_tests = rd(T / "p2_arm_f_tests.csv")
p2_mask = rd(T / "p2_arm_f_masking.csv")
p2_cmask = rd(T / "p2_claude_mask_masking.csv")
p2_comp_acc = rd(T / "p2_comp_composition_accuracy.csv")
p2_comp_chg = rd(T / "p2_comp_composition_change.csv")
sc1 = rd(T / "sc_1_contact_rule.csv")
sc3 = rd(T / "sc_3_link.csv")
sc4 = rd(T / "sc_4_site_reaction.csv")
p3_tests = rd(REPO / "results" / "p3" / "tests.csv")


def f(x):
    return float(x)


def pick(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(out) == 1, (kw, len(out))
    return out[0]


def num(x, d=3, sign=False):
    """Format with ASCII minus; the renderers turn '-' before a digit into the right minus sign."""
    s = f"{float(x):.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    if sign and not s.startswith("-"):
        s = "+" + s
    return s


def ci(lo, hi, d=3, sign=False):
    return f"[{num(lo, d, sign)}, {num(hi, d, sign)}]"


# ---------------------------------------------------------------- part 4 arms
ARMS = ["P4-LLM", "P4-LLM-R", "P4-SCR-lr1e-4", "P4-LLM-B"]
ARM_LABEL = {
    "P4-LLM": "P4-LLM (pretrained)",
    "P4-LLM-R": "P4-LLM-R (random init)",
    "P4-SCR-lr1e-4": "P4-SCR (from scratch)",
    "P4-LLM-B": "P4-LLM-B (3x pool)",
}
SUBSETS = {"le30": "le30 (primary)", "strict": "strict30", "all": "all"}
STRATA = ["novel", "<30%", "30-50%", "50-90%", ">=90%"]
STRATUM_KEY = {s: f"stratum {s}" for s in STRATA}


def s4(subset_key_or_name, model):
    name = SUBSETS.get(subset_key_or_name, subset_key_or_name)
    return pick(p4_summary, subset=name, model=model)


# validation per-epoch, le30 82 chains: PROTOCOL.md lines 1556-1559 (chain means)
VAL_LE30 = {
    "P4-LLM": [0.4425, 0.5216, 0.5455, 0.5527, 0.5600, 0.5620],
    "P4-LLM-R": [0.2552, 0.4140, 0.4910, 0.5075, 0.5220, 0.5281],
    "P4-LLM-B": [0.4706, 0.5362, 0.5536, 0.5666, 0.5695, 0.5693],
    "P4-SCR-lr1e-4": [0.2611, 0.3509, 0.4320, 0.4642, 0.4749, 0.4837],
}
# validation, all 310 chains, epochs 5 and 6: PROTOCOL.md line 1524 (epoch 5 to 6) and line 1563 (epoch 6)
VAL_ALL_56 = {
    "P4-LLM": (0.7205, 0.7323),
    "P4-LLM-R": (0.6801, 0.6940),
    "P4-LLM-B": (0.7313, 0.7420),
    "P4-SCR-lr1e-4": (0.632, 0.646),
}

# colour-blind-safe categorical palette (Okabe-Ito subset), one fixed colour and one marker per arm
COL = {"P4-LLM": "#0072B2", "P4-LLM-R": "#D55E00", "P4-SCR-lr1e-4": "#009E73", "P4-LLM-B": "#CC79A7"}
MARK = {"P4-LLM": "circle", "P4-LLM-R": "square", "P4-SCR-lr1e-4": "triangle", "P4-LLM-B": "diamond"}
SHORT = {"P4-LLM": "P4-LLM", "P4-LLM-R": "P4-LLM-R", "P4-SCR-lr1e-4": "P4-SCR", "P4-LLM-B": "P4-LLM-B"}
