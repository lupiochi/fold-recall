"""Part 4 data: backbones, frozen ESM-2 features, the training chain lists and the strict 30% identity check.
Run: python scripts/07_build_lmfold_data.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = (
    "p4_build_backbone",
    "p4_features",
    "p4_pool_list",
    "p4_strict30",
)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
