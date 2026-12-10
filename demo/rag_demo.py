"""Offline replay of one recorded run of the three-tool agent: no API key, no credit, no GPU, a few seconds.

    python demo/rag_demo.py

Real: the LangGraph agent, both MCP tool servers, the answer parser and the cost accounting. Replayed: the
model's two recorded replies on one development item. This shows the plumbing, not a result.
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

PROTEIN_CACHE = HERE / "tool_cache_demo.json"
RETRIEVAL_CACHE = HERE / "retrieval_cache_demo.json"
EPISODE = HERE / "episode_rag_broken.json"
N_TOOLS = 3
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


def main() -> int:
    for path in (PROTEIN_CACHE, RETRIEVAL_CACHE, EPISODE):
        if not path.exists():
            print(f"missing {path.name}: run from a full checkout of the repository", file=sys.stderr)
            return 1
    episode = replay.load_episode(EPISODE)
    seq = episode["sequence"]
    print("fold-recall demo: the agent with retrieval, replayed offline (no API call, no key, no GPU)")
    env = agent.server_env()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE.parent / "src"), env.get("PYTHONPATH")]))
    protein_env = {**env, "FOLDRECALL_TOOL_CACHE": str(PROTEIN_CACHE)}
    rag_env = {
        **env,
        "FOLDRECALL_RETRIEVAL_CACHE": str(RETRIEVAL_CACHE),
        "FOLDRECALL_RAG_MAX_IDENTITY": "0.9",
    }
    with agent.CombinedTools(
        [
            agent.McpTools.stdio(env=protein_env),
            agent.McpTools.stdio(args=("-m", "foldrecall.rag"), env=rag_env),
        ]
    ) as tools:
        rule("1. The tools (two MCP servers behind one provider)")
        for spec in tools.list_tools():
            say(f"{spec['name']}: {spec['description'].splitlines()[0]}", 2)
        runner = agent.Agent(
            replay.ReplayChat(episode),
            tools,
            agent.Limits(per_item_cap_usd=1.0),
            agent.Budget(5.0),
            n_tools=N_TOOLS,
        )
        record = runner.run_item("demo_rag", seq, episode["model"], 1)
    trace = record["trace"]
    rule(f"2. The episode: {seq[:10]}... ({len(seq)} residues), model {episode['model']}")
    say(f'The question is the registered prompt with one sentence changed: "{agent.agent_sentence(N_TOOLS)}"')
    for turn in trace["turn_log"]:
        what = (
            f"asks for {turn['n_tool_use']} tool call(s)" if turn["n_tool_use"] else "gives its final answer"
        )
        say(f"Turn {turn['turn']}: the model {what}  [{turn['usage']['output_tokens']} output tokens]")
        for call in [c for c in trace["tool_calls"] if c["turn"] == turn["turn"]]:
            args = ", ".join(
                f"{k}={v[:10] + '...' if isinstance(v, str) and len(v) > 14 else v}"
                for k, v in call["arguments"].items()
            )
            say(f"-> {call['name']}({args})  [{call['status']}]", 3)
            rows = json.loads(call["result"])["rows"]
            say(
                f"{len(rows)} related Swiss-Prot sequences, the closest {max(r['identity_pct'] for r in rows)}% "
                "identical (the server's cap is 90%)",
                6,
            )
    parse = trace["final_parse"]
    rule("3. The answer, read with the same parser as the main experiment")
    say(f"p_fold = {parse['p_fold']}; parsed in the registered form: {parse['ok']}")
    for problem in parse["problems"]:
        say(f"parser note: {problem}", 2)
    say("Excerpt of what the model wrote:")
    say(" ".join(record["text"].split())[:520] + " ...", 3)
    truth = episode["truth"]
    rule("4. What the experiment measured for this variant (a development item, so it may be shown)")
    say(
        f"{truth['domain']} {truth['mutation']}: measured as '{truth['label']}' "
        f"(dG {truth['dg']:.2f} kcal/mol; the wild type is {truth['dg_wild_type']:.2f}). The model said p_fold "
        f"{parse['p_fold']}, so on this one item it leaned the wrong way. It says it recalled the wild type "
        "from memory and read the retrieved relatives as consistent with that."
    )
    same = [t["result"] for t in trace["tool_calls"]] == [
        t["result"] for t in episode["recorded_tool_results"]
    ]
    say("")
    say(
        f"tool results identical to those the live model saw: {same}; recorded cost "
        f"${episode['recorded_cost_usd']:.4f}; stopped because: {trace['stop']}"
    )
    return 0 if same and trace["stop"] == "final" else 1


if __name__ == "__main__":
    sys.exit(main())
