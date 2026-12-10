#!/bin/bash
# The requests of demo/DEMO.md against a running `python demo/serve_demo.py` (second terminal). No API call is made:
# the model behind /judge is a recording. Needs curl and python3 (only to pretty-print).
set -euo pipefail
URL=${URL:-http://127.0.0.1:8000}
TOKEN=${TOKEN:-demo-token-for-local-use-only}
HERE=$(cd "$(dirname "$0")" && pwd)
seq_of() { python3 -c "import json,sys; print(json.load(open('$HERE/$1'))['sequence'])"; }
BROKEN=$(seq_of episode_broken.json)
TOLERATED=$(seq_of episode_tolerated.json)
# Readable output: long lists and long strings are summarised, nothing else is changed.
pp() {
  python3 -c '
import json, sys
def short(v):
    if isinstance(v, list) and len(v) > 4:
        return f"[{len(v)} items]"
    if isinstance(v, str) and len(v) > 110:
        return v[:110] + "..."
    if isinstance(v, dict):
        return {k: short(x) for k, x in v.items()}
    return v
print(json.dumps(short(json.load(sys.stdin)), indent=2))'
}

echo "# GET /health";  curl -sS "$URL/health" | pp
echo "# POST /profile (ESM-2 and ESMFold evidence for the tolerated variant)"
curl -sS -X POST "$URL/profile" -H 'Content-Type: application/json' -d "{\"sequence\":\"$TOLERATED\"}" | pp
echo "# POST /judge without a token -> 401"
curl -sS -X POST "$URL/judge" -H 'Content-Type: application/json' \
  -d "{\"sequence\":\"$BROKEN\",\"mode\":\"agent\",\"model\":\"claude-opus-5-5\"}" | pp
for S in "$BROKEN" "$TOLERATED"; do
  echo "# POST /judge, agent mode (the model's reply is replayed from a recording)"
  curl -sS -X POST "$URL/judge" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
    -d "{\"sequence\":\"$S\",\"mode\":\"agent\",\"model\":\"claude-opus-5-5\"}" | pp
done
