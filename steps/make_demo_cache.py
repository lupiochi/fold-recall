"""Cut a small tool table for the demo out of the full one: the reference-scale sequences plus chosen sequences.

Usage: make_demo_cache.py <tool_cache.json> <out.json> <episode.json> [<episode.json> ...]
The output is a valid tools.ToolCache table (calibration recomputed from its own keys): the reference scale (wild
types outside the benchmark and their shuffles) plus the sequences of the given episodes, and no other benchmark sequence.
"""

import json
import pathlib
import sys

from foldrecall import tools

full_path, out_path = sys.argv[1:3]
episode_paths = sys.argv[3:]
doc = json.loads(pathlib.Path(full_path).read_text())
wanted = {
    tools.cache_key(json.loads(pathlib.Path(p).read_text(encoding="utf-8"))["sequence"])
    for p in episode_paths
}
cal = doc["calibration_set"]
keep = set(cal["folded_domains"]) | set(cal["shuffled"]) | wanted
missing = wanted - set(doc["entries"])
if missing:
    raise SystemExit(f"{len(missing)} requested sequence(s) are not in the full table")
entries = {k: v for k, v in doc["entries"].items() if k in keep}
info = {**doc["info"], "note": "demo subset: reference-scale sequences plus the demo item"}
small = tools.make_cache_document(entries, cal, info)
tools.ToolCache.from_document(small)
pathlib.Path(out_path).write_text(json.dumps(small, separators=(",", ":")) + "\n")
print(f"wrote {out_path}: {len(entries)} entries, {pathlib.Path(out_path).stat().st_size / 1e6:.2f} MB")
