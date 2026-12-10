"""Language-model arms: submit and collect the API runs, run the open-weight arms and the structure engines,
and report spend and pilots.
Run: python scripts/02_run_models.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = (
    "llm_run",
    "run_wildtype_arm",
    "run_open_arm",
    "run_ladder_arm",
    "run_struct_engines",
    "check_open_numerics",
    "pilot_report",
    "spend_report",
)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
