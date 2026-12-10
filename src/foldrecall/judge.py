"""Judge behind POST /judge: one sequence, one Claude model, the registered question, a parsed answer.

Provides Judge.run(mode, model, sequence) and JudgeResult; "direct" is one call in the main arm's request
shape, "agent" runs the arm-T agent. Worst-case cost must fit the per-request cap and the shared ledger
(agent.Budget) before any call, else nothing is sent. Budget is not thread-safe: one request at a time, a
second raises JudgeBusy. A result never holds thinking text, the API key or an error message."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from foldrecall import agent, llm, prompts

log = logging.getLogger(__name__)

MODES = ("direct", "agent")
ANSWER_CHARS = 8000  # visible answer text returned; the parser always reads the whole text
PROBLEM_CHARS = 500
MAX_PROBLEMS = 40
ITEM_ID = "service"  # the agent's records want an item id; a served request has none
TIMEOUT_ERRORS = ("TimeoutError", "APITimeoutError")


class JudgeBusy(RuntimeError):
    """Another request is being judged by this Judge; nothing was done."""


class ToolCall(BaseModel):
    """One tool call the agent asked for, as the model asked for it."""

    model_config = ConfigDict(extra="forbid")
    name: str
    status: str = Field(
        description="ok, tool_error (the tool refused, e.g. no precomputed result), "
        "other_sequence (refused: not the sequence in the question), "
        "invalid_arguments, unknown_tool, limit, timeout or exception"
    )
    arguments: Any = Field(description="the input the model sent (an input over 2000 characters is cut)")


class JudgeResult(BaseModel):
    """What POST /judge returns."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["direct", "agent"]
    model: str
    p_fold: float | None = Field(
        description="the model's probability that the sequence is stably folded, "
        "when the registered parser accepts it"
    )
    p_fold_ok: bool = Field(description="p_fold was found and is a number in [0, 1]")
    secondary_structure: str | None = Field(description="H/E/C per residue, when valid")
    contacts: list[tuple[int, int, float]] = Field(
        description="valid long-range contacts [i, j, probability]"
    )
    answer_text: str = Field(description=f"the visible final answer, cut at {ANSWER_CHARS} characters")
    tool_calls: list[ToolCall] = Field(description="agent mode: every tool call asked for, in order")
    turns: int = Field(description="model calls sent, a failed one included")
    stop: str = Field(
        description="final, max_turns, budget_exhausted, global_budget_exhausted, timeout, "
        "error, refusal, max_tokens, ..."
    )
    cost_usd: float = Field(description="what this request's calls cost, from the usage the API reported")
    spent_total_usd: float = Field(
        description="the server ledger after this request: everything this "
        "judge has spent, plus the worst case of any call whose bill "
        "is unknown"
    )
    problems: list[str] = Field(description="parser and harness notes; empty when all went to plan")


class ToolFreeChat(agent.AnthropicChat):
    """agent.AnthropicChat that leaves `tools` and `tool_choice` out of a request that has no tools, so that a
    direct call is the main arm's request shape exactly. Requests with tools are not touched."""

    def _once(self, params: dict[str, Any], deadline: float) -> tuple[Any, tuple[str, str, bool] | None, Any]:
        if not params.get("tools"):
            params = {key: value for key, value in params.items() if key not in ("tools", "tool_choice")}
        return super()._once(params, deadline)


def _bounded(problems: Sequence[str]) -> list[str]:
    out = [agent.bound_text(str(problem), PROBLEM_CHARS) for problem in problems[:MAX_PROBLEMS]]
    if len(problems) > MAX_PROBLEMS:
        out.append(f"{len(problems) - MAX_PROBLEMS} more problems not shown")
    return out


class Judge:
    """Answers the registered question for one sequence at a time, directly or through the agent.

    One instance serves a whole server: `budget` is its ledger for every request. `tools` must list the two
    registered tools (agent mode refuses any other number, because its prompt says "two tools").
    """

    def __init__(
        self,
        chat: agent.ChatClient,
        tools: agent.ToolProvider,
        limits: agent.Limits,
        budget: agent.Budget,
        own_sequence_only: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if type(chat) is agent.AnthropicChat:
            raise TypeError(
                "use judge.ToolFreeChat: agent.AnthropicChat would send an empty tool list in direct mode"
            )
        self.chat = chat
        self.limits = limits
        self.budget = budget
        self.clock = clock
        self.agent = agent.Agent(chat, tools, limits, budget, clock, own_sequence_only)
        self._lock = threading.Lock()

    @property
    def spent_total_usd(self) -> float:
        return self.budget.spent_upper_usd

    def run(self, mode: str, model: str, sequence: str) -> JudgeResult:
        """One judged request. Raises ValueError for a bad mode, model or sequence (before anything is
        sent) and JudgeBusy when another request is running; whatever goes wrong later is in the result."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if model not in llm.PRICES:
            raise ValueError(f"model must be one of {sorted(llm.PRICES)}")
        prompts.render(sequence)  # refuses anything but upper-case letters
        if not self._lock.acquire(blocking=False):
            raise JudgeBusy("another request is being judged")
        try:
            return self._direct(model, sequence) if mode == "direct" else self._agent(model, sequence)
        finally:
            self._lock.release()

    def _direct(self, model: str, seq: str) -> JudgeResult:
        limits = self.limits
        prompt = prompts.render(seq)
        worst = agent.worst_call_usd(
            model, agent.first_call_tokens(prompt, []) + agent.TURN_OVERHEAD_TOKENS, limits.max_tokens
        )
        if worst > limits.per_item_cap_usd:
            return self._result(
                "direct", model, seq, "", "budget_exhausted", 0, 0.0, [], [self._cap_note(worst)]
            )
        if not self.budget.allows(worst):
            return self._result(
                "direct",
                model,
                seq,
                "",
                "global_budget_exhausted",
                0,
                0.0,
                [],
                ["the server's spending cap cannot pay the worst case of one more call; nothing was sent"],
            )
        problems: list[str] = []
        reply = None
        failure: BaseException | None = None
        try:
            reply = self.chat.complete(
                model=model,
                max_tokens=limits.max_tokens,
                messages=[{"role": "user", "content": prompt}],
                tools=[],
                tool_choice=None,
                effort=limits.effort,
                timeout_s=limits.timeout_s,
            )
        except Exception as exc:
            failure = exc
        if failure is None and not isinstance(llm._field(reply, "content"), list):
            failure = TypeError("the reply has no content list")
        if failure is not None:
            upper = worst if getattr(failure, "maybe_billed", True) else 0.0
            self.budget.charge(0.0, upper)
            kind = getattr(failure, "kind", None) or type(failure).__name__
            self._log_failure("direct", model, kind, str(failure))
            problems.append(f"the model call failed ({kind})")
            if upper:
                problems.append(
                    f"its bill is unknown, so its worst case (${upper:.4f}) was charged to the server ledger"
                )
            stop = "timeout" if kind in TIMEOUT_ERRORS else "error"
            return self._result("direct", model, seq, "", stop, 1, 0.0, [], problems)

        try:
            usd = llm.cost(model, llm._field(reply, "usage"), batch=False)
            upper = usd
        except (KeyError, ValueError, TypeError):
            usd, upper = 0.0, worst
            problems.append(
                "the cost could not be computed from the reported usage; its worst case "
                f"(${worst:.4f}) was charged to the server ledger"
            )
        self.budget.charge(usd, upper)
        if usd > worst:
            problems.append(f"cost ${usd:.4f} is above its worst-case bound ${worst:.4f}")
        answered_by = llm._field(reply, "model")
        if isinstance(answered_by, str) and not answered_by.startswith(model):
            problems.append(f"answered by {answered_by}, not the requested {model}")
        stop_reason = llm._field(reply, "stop_reason")
        stop = "final" if stop_reason == "end_turn" else str(stop_reason or "unknown_stop")
        return self._result("direct", model, seq, agent.final_text(reply), stop, 1, usd, [], problems)

    def _agent(self, model: str, seq: str) -> JudgeResult:
        record = self.agent.run_item(ITEM_ID, seq, model, 0)
        trace = record["trace"]
        stop = trace["stop"]
        problems = list(record["problems"])
        if stop == "error":
            error = trace.get("error") or {}
            kind = str(error.get("type") or "error")
            self._log_failure("agent", model, kind, f"{error.get('where')}: {error.get('message')}")
            problems.append(f"the episode ended on an error ({kind})")
            if kind in TIMEOUT_ERRORS:
                stop = "timeout"
        if stop == "budget_exhausted" and trace["turns"] == 0:
            prompt = agent.render_agent(seq)
            tokens = agent.first_call_tokens(prompt, self.agent.specs) + agent.TURN_OVERHEAD_TOKENS
            problems.append(self._cap_note(agent.worst_call_usd(model, tokens, self.limits.max_tokens)))
        cost = float(record["cost_usd"] or 0.0)
        unknown = float(trace["spent_upper_usd"]) - cost
        if unknown > 1e-12:
            problems.append(
                f"a call's bill is unknown, so its worst case (${unknown:.4f}) was charged to "
                "the server ledger"
            )
        calls = [
            ToolCall(name=str(call["name"]), status=str(call["status"]), arguments=call["arguments"])
            for call in trace["tool_calls"]
        ]
        return self._result(
            "agent", model, seq, record["text"] or "", stop, int(trace["turns"]), cost, calls, problems
        )

    def _cap_note(self, worst: float) -> str:
        return (
            f"the per-request cap (${self.limits.per_item_cap_usd:.2f}) is below the worst case of one "
            f"call to this model (${worst:.2f}); nothing was sent"
        )

    def _log_failure(self, mode: str, model: str, kind: str, message: str) -> None:
        redact = getattr(self.chat, "redact", None)
        text = redact(message) if callable(redact) else message
        log.warning(
            "judge %s/%s: the request ended on an error (%s): %s",
            mode,
            model,
            kind,
            agent.bound_text(text, PROBLEM_CHARS),
        )

    def _result(
        self,
        mode: str,
        model: str,
        seq: str,
        text: str,
        stop: str,
        turns: int,
        cost: float,
        calls: list[ToolCall],
        problems: list[str],
    ) -> JudgeResult:
        parsed = prompts.parse(text, len(seq)) if text.strip() else None
        if parsed is not None:
            problems = problems + list(parsed.problems)
        elif stop == "final":
            problems = problems + ["the final reply holds no answer text"]
        p_ok = parsed is not None and parsed.p_ok
        return JudgeResult(
            mode=mode,
            model=model,
            p_fold=parsed.p_fold if p_ok else None,
            p_fold_ok=p_ok,
            secondary_structure=parsed.ss if parsed is not None and parsed.ss_ok else None,
            contacts=list(parsed.contacts) if parsed is not None else [],
            answer_text=agent.bound_text(text, ANSWER_CHARS),
            tool_calls=calls,
            turns=turns,
            stop=stop,
            cost_usd=cost,
            spent_total_usd=self.budget.spent_upper_usd,
            problems=_bounded(problems),
        )


def build_judge(key_file: str | Path, limits: agent.Limits, global_cap_usd: float) -> Judge:
    """The production judge: Claude through the SDK with the key from key_file (llm.make_client refuses a file
    that others can read, and raises llm.HarnessError naming the path, never the key), the registered tools in
    this process (their table as configured in foldrecall.tools), and a new ledger."""
    client = llm.make_client(key_file)
    return Judge(
        ToolFreeChat(client),
        agent.InProcessTools.from_module("foldrecall.tools"),
        limits,
        agent.Budget(global_cap_usd),
    )
