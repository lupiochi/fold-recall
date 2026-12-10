"""Offline demo of the tool-using agent: no API key, no credit, no GPU, about 5 seconds.

    python demo/run_demo.py

Real: the LangGraph agent, the MCP tool server, the tool table, the answer parser and the cost accounting.
Replayed: the model's recorded replies for two development items of one domain (1R69); the replay refuses
any request that differs from the recording (src/foldrecall/replay.py).
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from foldrecall import agent, replay  # noqa: E402

CACHE = HERE / "tool_cache_demo.json"
EPISODES = {"broken": HERE / "episode_broken.json", "tolerated": HERE / "episode_tolerated.json"}
WIDTH = 100


def say(text: str = "", indent: int = 0) -> None:
    for line in text.splitlines() or [""]:
        print(
            textwrap.fill(line, WIDTH, initial_indent=" " * indent, subsequent_indent=" " * (indent + 2))
            if line.strip()
            else ""
        )


def rule(title: str) -> None:
    print("\n" + title + "\n" + "-" * len(title))


def short(seq: str) -> str:
    return seq if len(seq) <= 14 else seq[:10] + "..."


def summarise_tool_result(name: str, text: str) -> str:
    """One line a person can read; the model got the full JSON."""
    try:
        data = json.loads(text)
    except ValueError:
        return text[:160]
    cal = data["calibration"]["folded_domains"]["median"], data["calibration"]["shuffled"]["median"]
    if name == "plm_profile":
        low = ", ".join(f"{p['residue']}{p['pos']} {p['logprob']:.1f}" for p in data["lowest_positions"][:2])
        return (
            f"ESM-2 mean log-likelihood {data['mean_pll']:.2f} per residue (folded reference domains {cal[0]:.2f}, "
            f"shuffled {cal[1]:.2f}); least likely residues: {low}"
        )
    segments = data["low_confidence_segments"] or "none"
    return (
        f"ESMFold mean pLDDT {data['mean_plddt']:.1f} (folded reference {cal[0]:.1f}, shuffled {cal[1]:.1f}); "
        f"low-confidence segments: {segments}"
    )


def run_episode(label: str, path: Path, tools: agent.McpTools) -> dict:
    episode = replay.load_episode(path)
    seq = episode["sequence"]
    chat = replay.ReplayChat(episode)
    limits = agent.Limits(per_item_cap_usd=1.0)
    budget = agent.Budget(5.0)
    runner = agent.Agent(chat, tools, limits, budget)
    record = runner.run_item(f"demo_{label}", seq, episode["model"], 1)
    trace = record["trace"]
    rule(f"Item '{label}': {short(seq)} ({len(seq)} residues), model {episode['model']}")
    say(
        "The question the model received is the registered prompt with one sentence changed: "
        f'"{agent.AGENT_SENTENCE}"'
    )
    for turn in trace["turn_log"]:
        n = turn["turn"]
        what = (
            f"asks for {turn['n_tool_use']} tool call(s)" if turn["n_tool_use"] else "gives its final answer"
        )
        say(f"Turn {n}: the model {what}  [{turn['usage']['output_tokens']} output tokens]", 0)
        if turn["n_tool_use"]:
            for c in [c for c in trace["tool_calls"] if c["turn"] == n]:
                seq_arg = short(c["arguments"].get("sequence", ""))
                say(f"-> {c['name']}(sequence={seq_arg})  [{c['status']}]", 3)
                say(summarise_tool_result(c["name"], c["result"]), 6)
    final = trace["final_parse"]
    say("")
    say(f"Final answer, read with the same parser as the main experiment: p_fold = {final['p_fold']}", 0)
    say("Excerpt of what the model wrote:", 0)
    say(" ".join(record["text"].split())[:420] + " ...", 3)
    same = [t["result"] for t in trace["tool_calls"]] == [
        t["result"] for t in episode["recorded_tool_results"]
    ]
    say("")
    say(
        f"tool results identical to those the live model saw: {same}; cost from the recorded token counts: "
        f"${record['cost_usd']:.4f}; stopped because: {trace['stop']}"
    )
    return {"p_fold": final["p_fold"], "truth": episode["truth"], "cost": record["cost_usd"], "same": same}


def main() -> int:
    for path in (CACHE, *EPISODES.values()):
        if not path.exists():
            print(f"missing {path.name}: run from a full checkout of the repository", file=sys.stderr)
            return 1
    print("fold-recall demo: the tool-using agent, replayed offline (no API call, no key, no GPU)")
    env = agent.server_env()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE.parent / "src"), env.get("PYTHONPATH")]))
    env["FOLDRECALL_TOOL_CACHE"] = str(CACHE)
    with agent.McpTools.stdio(env=env) as tools:
        rule("1. The tool server (MCP, stdio subprocess)")
        for spec in tools.list_tools():
            say(f"{spec['name']}: {spec['description'].splitlines()[0]}", 2)
        results = {label: run_episode(label, path, tools) for label, path in EPISODES.items()}
        rule("2. What the tools say when asked something they cannot answer (the model reads these errors)")
        for note, seq in (
            ("a sequence outside the tool table", "A" * 40),
            ("an invalid sequence", "MKV*LL" + "A" * 30),
        ):
            out = tools.call_tool("plm_profile", {"sequence": seq})
            say(f"{note}: {out.text}  [is_error={out.is_error}]", 2)
    rule("3. The pair, scored as in the paper")
    tol, brk = results["tolerated"], results["broken"]
    score = 1.0 if tol["p_fold"] > brk["p_fold"] else 0.5 if tol["p_fold"] == brk["p_fold"] else 0.0
    for label, r in results.items():
        t = r["truth"]
        say(
            f"{label:10s} {t['mutation']:6s} measured stability {t['dg']:+.2f} kcal/mol "
            f"(wild type {t['dg_wild_type']:+.2f}); the agent's p_fold = {r['p_fold']}",
            2,
        )
    say(
        f"pair score = {score}  (1: the tolerated variant is rated above the broken one; chance level is 0.5)",
        2,
    )
    say("")
    say(
        "This is one pair, chosen from two development items because it shows the tools being used; it illustrates "
        "the mechanism and says nothing about accuracy. The measured accuracy is in the README."
    )
    cost = sum(r["cost"] for r in results.values())
    say(f"No API call was made. The recorded cost of these two live episodes was ${cost:.4f}.")
    assert all(r["same"] for r in results.values())
    return 0


if __name__ == "__main__":
    sys.exit(main())
