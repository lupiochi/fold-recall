"""Part 4: train one arm of the sequence-only folding trunk (LMFold).
Run: python scripts/08_train_lmfold.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = ("p4_train",)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
