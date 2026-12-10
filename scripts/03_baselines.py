"""ESM-2 and rule baselines, and the trained part-2 model (train and score).
Run: python scripts/03_baselines.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = (
    "run_baselines",
    "report_baselines",
    "train_p2",
    "score_p2",
)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
