"""Part 4: predict backbones with a trained arm, and choose its epoch on the validation chains.
Run: python scripts/09_predict_lmfold.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = (
    "p4_predict",
    "p4_select_epoch",
)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
