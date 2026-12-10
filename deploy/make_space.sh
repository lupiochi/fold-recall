#!/bin/bash
# Usage: deploy/make_space.sh <empty_output_dir>
# Assembles the files of the replayed demo service for a Hugging Face Docker Space (or any Docker host): the
# Dockerfile, the pinned requirements, the package, the demo recordings and a README with the Space's header.
# It copies; it does not push, build or contact anything. No key, no private data and no results are included.
set -euo pipefail
OUT=${1:?usage: make_space.sh <empty_output_dir>}
HERE=$(cd "$(dirname "$0")/.." && pwd)
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  echo "refusing: $OUT exists and is not empty" >&2; exit 2
fi
mkdir -p "$OUT/demo"
cp "$HERE/Dockerfile" "$HERE/requirements-lock.txt" "$HERE/pyproject.toml" "$OUT/"
cp -R "$HERE/src" "$OUT/src"
# Only what serve_demo.py reads: the server, the tool table and the two recorded episodes.
cp "$HERE/demo/serve_demo.py" "$HERE/demo/tool_cache_demo.json" \
   "$HERE/demo/episode_broken.json" "$HERE/demo/episode_tolerated.json" "$OUT/demo/"
cp "$HERE/deploy/huggingface-space/README.md" "$OUT/README.md"
find "$OUT" -name '__pycache__' -prune -exec rm -rf {} +
# The Dockerfile copies README.md (pyproject.toml names it); the Space README above serves that role here.
echo "assembled $(find "$OUT" -type f | wc -l) files in $OUT"
du -sh "$OUT" | cut -f1 | sed 's/^/size: /'
