"""Cut one recorded agent episode out of an arm-T jsonl, for the offline demo (foldrecall.replay).

Usage: make_demo_episode.py <arm_t.jsonl> <custom_id> <items_folder> <out.json> [<what was recorded>]

Keeps the model's replies and the measured stability of the item (shown only for a development item). The
prompt fingerprint uses the number of tools of the run, so replay accepts the recording only with the same
wording."""

import json
import os
import pathlib
import sys

import pandas as pd

from foldrecall import agent, replay

arm_path, custom_id, items_dir, out_path = sys.argv[1:5]
recorded = (
    sys.argv[5]
    if len(sys.argv) > 5
    else "live smoke test of the arm-T agent, 2026-12-08, one development item"
)
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
rec = next(
    json.loads(line)
    for line in open(arm_path, encoding="utf-8")
    if json.loads(line)["custom_id"] == custom_id
)
key = agent.parse_agent_custom_id(custom_id)
items = pd.read_csv(R / items_dir / "items_private.csv").set_index("item_id")
row = items.loc[key.item_id]
assert row["split"] == "dev", "only a development item may be shown with its measured label"
trace = rec["trace"]
replies = []
for entry in trace["turn_log"]:
    calls = [c for c in trace["tool_calls"] if c["turn"] == entry["turn"]]
    blocks = []
    if entry["text"]:
        blocks.append({"type": "text", "text": entry["text"]})
    for c in calls:
        blocks.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]})
    last = entry["stop_reason"] != "tool_use"
    if last:
        blocks = [{"type": "text", "text": rec["text"]}]
    usage = {
        k: v
        for k, v in entry["usage"].items()
        if k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    }
    replies.append({"content": blocks, "stop_reason": entry["stop_reason"], "usage": usage})
episode = {
    "format": replay.FORMAT,
    "model": key.model,
    "sequence": row["seq"],
    "prompt_sha256": replay.prompt_sha256(
        agent.render_agent(row["seq"], trace.get("n_tools", agent.N_TOOLS))
    ),
    "recorded": recorded,
    "tools": trace["tools"],
    "truth": {
        "domain": row["domain"],
        "mutation": row["mutation"],
        "label": row["kind"],
        "dg": float(row["dg"]),
        "dg_wild_type": float(row["dg_wt"]),
    },
    "recorded_cost_usd": rec["cost_usd"],
    "recorded_tool_results": [
        {"name": c["name"], "arguments": c["arguments"], "result": c["result"]} for c in trace["tool_calls"]
    ],
    "replies": replies,
}
pathlib.Path(out_path).write_text(json.dumps(episode, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(
    f"wrote {out_path}: {len(replies)} replies, {len(trace['tool_calls'])} tool calls, truth {episode['truth']}"
)
