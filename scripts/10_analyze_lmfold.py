"""Part 4: the registered tests P1-P3, the amendment readings and the descriptive tables.
Run: python scripts/10_analyze_lmfold.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = ("p4_analyze",)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
