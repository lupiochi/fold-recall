"""Shared by the numbered scripts: list the steps of a stage, or run one as its own process.

A step is steps/<name>.py, run exactly as `python steps/<name>.py ARGS`. Nothing is imported from it.
"""

import ast
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS_DIR = ROOT / "steps"


def _summary(path: Path) -> str:
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    sentence = re.split(r"(?<=[.?!])\s+(?=[A-Z])", " ".join(doc.split("\n\n")[0].split()), maxsplit=1)[0]
    return sentence if len(sentence) <= 110 else sentence[:107].rstrip() + "..."


def main(
    purpose: str, steps: tuple[str, ...], commands: dict[str, tuple[list[str], str]] | None = None
) -> int:
    """Print the help, or replace this process by the step named in argv[1].

    `commands` maps a step that is not a file of steps/ to (argv, one-line description).
    """
    commands = commands or {}
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(purpose.strip())
        print()
        width = max(len(s) for s in steps)
        for s in steps:
            line = commands[s][1] if s in commands else _summary(STEPS_DIR / f"{s}.py")
            print(f"  {s:<{width}}  {line}")
        return 0
    step, rest = args[0], args[1:]
    if step not in steps:
        print(f"no step {step!r}; run without arguments for the list", file=sys.stderr)
        return 2
    argv = (
        [*commands[step][0], *rest]
        if step in commands
        else [sys.executable, str(STEPS_DIR / f"{step}.py"), *rest]
    )
    os.execvp(argv[0], argv)
