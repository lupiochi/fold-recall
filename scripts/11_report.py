"""Figures, page data, the freeze record, and the page and report build.
Run: python scripts/11_report.py <step> [args...]   (runs steps/<step>.py unchanged; no step lists them)
"""

import sys

from _stage import ROOT, main

STEPS = (
    "make_figures",
    "make_architecture",
    "make_schematic",
    "make_site_data",
    "freeze",
    "build",
)
COMMANDS = {
    "build": (
        ["bash", str(ROOT / "scripts/packaging/build.sh")],
        "Rebuild site/index.html, site/NUMBERS.md and paper/report/fold_recall_report.{tex,pdf}.",
    )
}

if __name__ == "__main__":
    sys.exit(main(__doc__, STEPS, COMMANDS))
