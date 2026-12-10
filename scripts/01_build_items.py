"""Stability items and pairs for parts 1-2: unpack the data, build and audit the items, id lists, the part-2
pairs and the masked, shuffled and structure inputs.
Run: python scripts/01_build_items.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = (
    "inspect_data",
    "build_items",
    "audit_labels",
    "make_id_lists",
    "make_subset",
    "build_p2_pairs",
    "build_p2_mask_items",
    "build_p2_shuffle_items",
    "build_claude_mask_items",
    "build_struct_items",
)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
