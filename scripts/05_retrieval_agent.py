"""Retrieval, the protein tools and the agent: build the corpus and the tool cache, run retrieval and the
agent arm, cut the demo files.
Run: python scripts/05_retrieval_agent.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import main

STEPS = (
    "build_retrieval_corpus",
    "calibrate_corpus_search",
    "run_corpus_search",
    "run_retrieval",
    "build_tool_cache",
    "run_agent_arm",
    "inspect_agent_run",
    "make_demo_cache",
    "make_demo_episode",
)

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS))
