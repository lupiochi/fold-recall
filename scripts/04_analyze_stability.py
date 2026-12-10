"""Analyses of parts 1-2 (registered, then exploratory), arm comparisons, structure checks and their figures.
Run: python scripts/04_analyze_stability.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = (
    "export_pfold",
    "analyze_arm",
    "analyze_structure",
    "analyze_retest",
    "analyze_check_retest_ties",
    "compare_arms",
    "analyze_claude_mask",
    "analyze_wildtype_arm",
    "analyze_open_arm",
    "analyze_ladder_arm",
    "analyze_tool_arm",
    "analyze_probe",
    "analyze_corpus_exposure",
    "analyze_struct_engines",
    "analyze_p2_pool",
    "analyze_part2",
    "analyze_sc",
    "analyze_strata",
    "analyze_strata_refs",
    "analyze_recall_signature",
    "analyze_explore",
    "analyze_a1_ensemble",
    "analyze_a2_item_level",
    "analyze_a3_added_value",
    "analyze_a4_esm2_sizes",
    "analyze_a5_errors",
    "analyze_b1_shortcuts",
    "analyze_b2_burial",
    "analyze_b3_dependence",
    "check_structures",
    "check_synthetic",
    "plot_exploratory",
    "plot_b",
    "plot_b2",
)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
