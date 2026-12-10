"""One line per arm-T episode (and the problems the parser found), for reading a run by eye.

Usage: inspect_agent_run.py <arm_t.jsonl> [--text]
Shows stop reason, calls, cost, parse status and parser problems; --text adds the first 600 characters of the
final answer.
"""

import json
import sys

path = sys.argv[1]
show_text = "--text" in sys.argv[2:]
total = 0.0
for line in open(path, encoding="utf-8"):
    r = json.loads(line)
    t = r["trace"]
    fp = t.get("final_parse") or {}
    total += r.get("cost_usd") or 0.0
    calls = ",".join(f"{c['name']}:{c['status']}" for c in t["tool_calls"]) or "-"
    print(
        f"{r['custom_id']:28s} stop={t['stop']:10s} calls={t['turns']} tools=[{calls}] ${r['cost_usd']:.4f} "
        f"ok={fp.get('ok')} p_ok={fp.get('p_ok')} p_fold={fp.get('p_fold')} out_tokens="
        f"{(r.get('usage') or {}).get('output_tokens')}"
    )
    if fp.get("problems"):
        print("    problems:", "; ".join(fp["problems"])[:400])
    if r.get("problems"):
        print("    record problems:", "; ".join(r["problems"])[:400])
    if t.get("error"):
        print("    error:", json.dumps(t["error"])[:400])
    if show_text:
        print("    text:", (r.get("text") or "")[:600].replace("\n", " | "))
print(f"total ${total:.4f}")
