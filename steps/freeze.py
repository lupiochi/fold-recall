"""Fingerprint everything the main run depends on, before it is submitted.

    FOLDRECALL_RUNS=<runs> python scripts/freeze.py <items_dir> <baselines_dir>

Writes FREEZE.json next to the item files and refuses to overwrite it, so a later change shows as a different
hash."""

import hashlib
import json
import os
import pathlib
import sys
import time

from foldrecall import prompts

R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
ITEMS = sys.argv[1]  # e.g. items_v3
BASE = sys.argv[2]  # e.g. baselines_v3
ROOT = pathlib.Path(__file__).resolve().parent.parent


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


files = {
    "PROTOCOL.md": ROOT / "PROTOCOL.md",
    "items_public.csv": R / ITEMS / "items_public.csv",
    "items_private.csv": R / ITEMS / "items_private.csv",
    "selection.json": R / ITEMS / "selection.json",
    "baselines.csv": R / BASE / "baselines.csv",
    "src/foldrecall/prompts.py": ROOT / "src" / "foldrecall" / "prompts.py",
    "src/foldrecall/llm.py": ROOT / "src" / "foldrecall" / "llm.py",
    "src/foldrecall/stats.py": ROOT / "src" / "foldrecall" / "stats.py",
}
proto = (ROOT / "PROTOCOL.md").read_text()
registered = proto[: proto.index("## DECISIONS")]  # sections 1-8; DECISIONS and DEVIATIONS are logs that grow
out = {
    "protocol_sections_1_to_8_sha256": hashlib.sha256(registered.encode("utf-8")).hexdigest(),
    "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    "prompt_version": prompts.PROMPT_VERSION,
    "probe_version": prompts.PROBE_VERSION,
    "main_template_sha256": prompts.template_sha256("main"),
    "probe_template_sha256": prompts.template_sha256("probe"),
    "files": {name: sha(p) for name, p in files.items()},
}
dest = R / ITEMS / "FREEZE.json"
if dest.exists():
    raise SystemExit(f"{dest} already exists; a freeze is written once")
dest.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
