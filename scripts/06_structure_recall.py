"""Part 3: structure data, the AFDB pool, template search, ESMFold, the template-switchable folder, scoring,
the agent router and the registered tests.
Run: python scripts/06_structure_recall.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = (
    "build_p3_data",
    "build_p3_afdb",
    "p3_afdb_big_pool",
    "p3_search",
    "p3_train_templates",
    "p3_esmfold",
    "p3_train",
    "p3_predict",
    "p3_score",
    "p3_agent_eval",
    "p3_analyze_arms",
)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
