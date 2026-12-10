"""Run arm T: the registered question, asked by an agent that may call the two protein tools.

Usage:
  run_agent_arm.py --items items_public.csv --models claude-opus-5-5 --global-cap-usd 2 --out arm_t.jsonl
                   [--only-split ids.csv] [--max-items N] [--replicate 1] [--per-item-cap-usd 1.0]
                   [--tools mcp|inprocess] [--tool-cache tool_cache.json] [--yes]
                   [--retrieval [--retrieval-cache retrieval_cache.json]]

Without --yes this is a dry run: it prints what would be asked and the most it could cost, and never contacts
the API. Only the public item file is read, so no ground truth reaches a request.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from foldrecall import agent, llm

HERE = Path(__file__).resolve().parent


def _llm_run() -> ModuleType:
    """scripts/llm_run.py, loaded by path: its item readers are the one place that knows what the public
    file may contain, and a second copy here could drift from it."""
    spec = importlib.util.spec_from_file_location("llm_run", HERE / "llm_run.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("scripts/llm_run.py could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


llm_run = _llm_run()
UsageError = llm_run.UsageError


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--items", required=True, help="public item file: item_id, seq, length and nothing else"
    )
    parser.add_argument("--only-split", help="CSV with an item_id column: run only these items")
    parser.add_argument("--models", required=True, help=f"comma-separated, from {sorted(llm.PRICES)}")
    parser.add_argument("--replicate", type=int, default=1)
    parser.add_argument("--max-items", type=int, help="only the first N items, in file order")
    parser.add_argument(
        "--per-item-cap-usd", type=float, default=1.0, help="most one episode (one item, one model) may cost"
    )
    parser.add_argument(
        "--global-cap-usd",
        type=float,
        required=True,
        help="most the whole output file may cost, earlier runs into the same file included",
    )
    parser.add_argument("--out", required=True, help="JSONL, one line per episode; existing lines are kept")
    parser.add_argument("--max-turns", type=int, default=6, help="model calls per episode")
    parser.add_argument("--max-tool-calls", type=int, default=6, help="tool calls per episode")
    parser.add_argument("--max-tokens", type=int, default=16000, help="per model call (registered: 16000)")
    parser.add_argument("--timeout-s", type=float, default=900.0, help="wall clock per episode")
    parser.add_argument("--tool-result-chars", type=int, default=4000)
    parser.add_argument(
        "--tools",
        choices=("mcp", "inprocess"),
        default="mcp",
        help="mcp: the real server (python -m foldrecall.mcp_server) over stdio; "
        "inprocess: the same functions called directly",
    )
    parser.add_argument("--tool-cache", help="precomputed tool table (default: FOLDRECALL_TOOL_CACHE)")
    parser.add_argument(
        "--retrieval",
        action="store_true",
        help="add the Swiss-Prot retrieval server (python -m foldrecall.rag) as a third tool, "
        "served with an identity cap of 0.9. The prompt then says three tools: this is the "
        "retrieval demo, not arm T. Needs --tools mcp",
    )
    parser.add_argument(
        "--retrieval-cache",
        help="retrieval table (default: FOLDRECALL_RETRIEVAL_CACHE, else "
        "$FOLDRECALL_RUNS/retrieval_v2/retrieval_cache.json)",
    )
    parser.add_argument(
        "--allow-other-sequences",
        action="store_true",
        help="let the model ask the tools about sequences other than the item's own "
        "(off by default: which sequences have an answer would leak labels)",
    )
    parser.add_argument("--key-file", default=llm_run.DEFAULT_KEY_FILE)
    parser.add_argument("--dry-run", action="store_true", help="the default; wins over --yes")
    parser.add_argument("--yes", action="store_true", help="really call the API")
    return parser.parse_args(argv)


def build_work(args: argparse.Namespace) -> tuple[list[tuple[str, str, str, int]], list[str], int]:
    """(episodes in run order, models, number of items). First N items of the file, never a sample."""
    models = [model.strip() for model in args.models.split(",") if model.strip()]
    unknown = [model for model in models if model not in llm.PRICES or model not in llm.MODEL_TAGS]
    if not models or unknown or len(set(models)) != len(models):
        raise UsageError(f"--models must be distinct names from {sorted(llm.PRICES)}; got {args.models!r}")
    if args.replicate < 0:
        raise UsageError("--replicate must be 0 or more")
    if args.max_items is not None and args.max_items < 1:
        raise UsageError("--max-items must be at least 1")
    items = llm_run.read_items(args.items)
    if args.only_split:
        wanted = llm_run.read_ids(args.only_split)
        known = {item_id for item_id, _ in items}
        missing = [item_id for item_id in wanted if item_id not in known]
        if missing:
            raise UsageError(
                f"{len(missing)} ids in {args.only_split} are not in {args.items}: {missing[:5]}"
            )
        keep = set(wanted)
        items = [(item_id, seq) for item_id, seq in items if item_id in keep]
    if args.max_items is not None:
        items = items[: args.max_items]
    work = [(item_id, seq, model, args.replicate) for item_id, seq in items for model in models]
    return work, models, len(items)


def make_limits(args: argparse.Namespace) -> agent.Limits:
    try:
        return agent.Limits(
            per_item_cap_usd=args.per_item_cap_usd,
            max_turns=args.max_turns,
            max_tool_calls=args.max_tool_calls,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            tool_result_chars=args.tool_result_chars,
        )
    except ValueError as exc:
        raise UsageError(str(exc)) from None


RAG_MAX_IDENTITY = 0.9  # the cap the retrieval server is started with (rag.DEFAULT_MAX_IDENTITY)


def n_tools(args: argparse.Namespace) -> int:
    """Tools the prompt announces: the two protein tools, plus retrieval when asked for."""
    return agent.N_TOOLS + 1 if args.retrieval else agent.N_TOOLS


def dry_run_specs(retrieval: bool = False) -> tuple[list[dict[str, Any]], str]:
    """Tool definitions for the cost estimate, without starting a server or opening the tool table."""
    try:
        from foldrecall import tools

        specs = list(tools.tool_specs())
        if retrieval:
            from foldrecall import rag

            specs.append(rag.tool_spec())
    except ImportError as exc:
        return [], f"tool definitions not counted (a tool module is not importable: {type(exc).__name__})"
    return agent.clean_specs(specs), "tool definitions as the tool modules publish them"


def plan(
    work: list[tuple[str, str, str, int]],
    models: list[str],
    specs: list[dict[str, Any]],
    limits: agent.Limits,
    done: set[str],
    carried: float,
    global_cap: float,
    tools_announced: int = agent.N_TOOLS,
) -> dict[str, Any]:
    """What is left to run and the most it can cost.

    worst case = min(global cap - already charged, sum over episodes left of min(per-item cap, a full
    episode of max_turns calls at max_tokens)). The caps are the guarantee; the agent checks them before every call.
    """
    longest = max((seq for _, seq, _, _ in work), key=len)
    prompt = agent.render_agent(longest, tools_announced)
    per_model: dict[str, dict[str, Any]] = {}
    total = 0.0
    for model in models:
        todo = [
            w for w in work if w[2] == model and agent.make_agent_custom_id(w[0], model, w[3]) not in done
        ]
        first = agent.worst_call_usd(
            model, agent.first_call_tokens(prompt, specs) + agent.TURN_OVERHEAD_TOKENS, limits.max_tokens
        )
        full = agent.nominal_item_usd(model, prompt, specs, limits)
        bound = min(limits.per_item_cap_usd, full)
        per_model[model] = {
            "episodes_left": len(todo),
            "worst_first_call_usd": first,
            "full_episode_usd": full,
            "worst_per_episode_usd": bound,
            "worst_usd": len(todo) * bound,
        }
        total += len(todo) * bound
    room = max(0.0, global_cap - carried)
    return {
        "per_model": per_model,
        "sum_usd": total,
        "room_under_global_cap_usd": room,
        "worst_case_usd": min(room, total),
    }


def check_caps(report: dict[str, Any], limits: agent.Limits) -> None:
    """Refuse a per-item cap that cannot pay for one call: every episode would stop before it started."""
    for model, row in report["per_model"].items():
        if row["episodes_left"] and limits.per_item_cap_usd < row["worst_first_call_usd"]:
            raise UsageError(
                f"--per-item-cap-usd {limits.per_item_cap_usd:.2f} is below the worst case of a single call "
                f"to {model} (${row['worst_first_call_usd']:.2f} at max_tokens {limits.max_tokens}); "
                "nothing was sent"
            )


def describe(
    args: argparse.Namespace,
    n_items: int,
    n_work: int,
    n_done: int,
    report: dict[str, Any],
    limits: agent.Limits,
    note: str,
) -> None:
    what = "retrieval demo with three tools (not arm T)" if args.retrieval else "arm T"
    print(
        f"{what}, prompt {agent.AGENT_PROMPT_VERSION} ({agent.agent_template_sha256(n_tools(args))[:12]}), "
        f"replicate {args.replicate}"
    )
    print(f"items: {n_items}; episodes: {n_work}; already in {args.out}: {n_done}")
    print(
        f"limits per episode: {limits.max_turns} model calls, {limits.max_tool_calls} tool calls, "
        f"max_tokens {limits.max_tokens}, {limits.timeout_s:g} s, ${limits.per_item_cap_usd:.2f}"
    )
    print(f"tools: {args.tools}; other sequences allowed: {args.allow_other_sequences}; {note}")
    for model, row in report["per_model"].items():
        print(
            f"  {model}: {row['episodes_left']} episodes left; worst single call "
            f"${row['worst_first_call_usd']:.3f}; full episode ${row['full_episode_usd']:.2f}; "
            f"bound per episode ${row['worst_per_episode_usd']:.2f}; worst ${row['worst_usd']:.2f}"
        )
    print(
        f"worst case: ${report['worst_case_usd']:.2f} = min(room under the global cap "
        f"${report['room_under_global_cap_usd']:.2f}, sum over episodes ${report['sum_usd']:.2f})"
    )


def make_tools(args: argparse.Namespace) -> Any:
    """The tool provider of a real run. The table path travels by environment variable to the server."""
    if args.tools == "inprocess":
        from foldrecall import tools

        if args.tool_cache:
            tools.configure(args.tool_cache)
        return agent.InProcessTools.from_module("foldrecall.tools")
    env = agent.server_env()
    # The server must import the same foldrecall as this process, installed or not.
    package_root = str(Path(agent.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(part for part in (package_root, env.get("PYTHONPATH")) if part)
    if args.tool_cache:
        env["FOLDRECALL_TOOL_CACHE"] = str(Path(args.tool_cache).expanduser().resolve())
    protein = agent.McpTools.stdio(env=env)
    if not args.retrieval:
        return protein
    rag_env = dict(env)
    # Set here, not inherited: a FOLDRECALL_RAG_MAX_IDENTITY left in the shell could otherwise serve the parent.
    rag_env["FOLDRECALL_RAG_MAX_IDENTITY"] = str(RAG_MAX_IDENTITY)
    if args.retrieval_cache:
        rag_env["FOLDRECALL_RETRIEVAL_CACHE"] = str(Path(args.retrieval_cache).expanduser().resolve())
    return agent.CombinedTools([protein, agent.McpTools.stdio(args=("-m", "foldrecall.rag"), env=rag_env)])


def list_specs(tools: Any) -> list[dict[str, Any]]:
    """The provider's tool definitions; a server that cannot start is an input problem, not a traceback."""
    failure = None
    try:
        return agent.clean_specs(tools.list_tools())
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
    raise UsageError(
        f"the tools could not be listed ({failure}); is the tool table configured? Nothing was sent"
    )


def progress(record: dict[str, Any]) -> None:
    trace = record["trace"]
    print(
        f"{record['custom_id']}: {trace['stop']}, {trace['turns']} calls, {trace['n_tool_calls']} tool "
        f"calls, ${trace['spent_usd']:.4f}, parsed={bool((trace['final_parse'] or {}).get('ok'))}",
        flush=True,
    )


def main(argv: list[str] | None = None, chat: Any = None, tools: Any = None) -> int:
    """`chat` and `tools` replace the real client and the real tool server (tests pass fakes)."""
    args = parse_args(argv)
    close = None
    try:
        if args.retrieval and args.tools != "mcp":
            raise UsageError("--retrieval needs --tools mcp: only the server applies the identity cap")
        work, models, n_items = build_work(args)
        limits = make_limits(args)
        announced = n_tools(args)
        done, carried, bad_lines = agent.read_done(args.out)
        n_done = sum(1 for w in work if agent.make_agent_custom_id(w[0], w[2], w[3]) in done)
        if bad_lines:
            print(f"note: {bad_lines} unreadable line(s) in {args.out}; their items will run again")
        if not args.yes or args.dry_run:
            specs, note = dry_run_specs(args.retrieval)
            report = plan(work, models, specs, limits, done, carried, args.global_cap_usd, announced)
            describe(args, n_items, len(work), n_done, report, limits, note)
            check_caps(report, limits)
            print("DRY RUN: nothing was sent and the key was not read. Add --yes to run.")
            return 0
        if tools is None:
            tools = make_tools(args)
            close = getattr(tools, "close", None)
        specs = list_specs(tools)
        if len(specs) != announced:
            raise UsageError(
                f"the prompt will say {announced} tools, the provider lists "
                f"{[spec['name'] for spec in specs]}; nothing was sent"
            )
        report = plan(work, models, specs, limits, done, carried, args.global_cap_usd, announced)
        describe(
            args, n_items, len(work), n_done, report, limits, "tool definitions as the provider lists them"
        )
        check_caps(report, limits)
        if chat is None:
            chat = agent.AnthropicChat(llm.make_client(args.key_file))
        summary = agent.run_arm(
            chat,
            tools,
            limits,
            work,
            args.out,
            args.global_cap_usd,
            on_record=progress,
            own_sequence_only=not args.allow_other_sequences,
            n_tools=announced,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        if summary["stopped"]:
            print(f"STOPPED by the global cap: {summary['not_run']} episode(s) were not run.")
        return 0
    except (UsageError, llm.HarnessError, KeyError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        if callable(close):
            close()


if __name__ == "__main__":
    sys.exit(main())
