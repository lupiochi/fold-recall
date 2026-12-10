"""Arm T: the registered question, asked by an agent that may call two tools before it answers.

A LangGraph state machine, guard -> model -> tools -> guard -> ... -> finalize. The guard allows another model
call only if the turn limit, wall clock, item cap and run cap all hold against the worst case of that call.
Held in code, not in the prompt: the conversation is append-only (the API rejects a history whose thinking
blocks were edited), a thinking block's text is never written to a record, and every limit ends the episode
with a record, not an exception.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import operator
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any, NamedTuple, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from foldrecall import llm, prompts

AGENT_PROMPT_VERSION = "v1"
# The one sentence of the registered main prompt that arm T changes, and what it becomes.
MAIN_SENTENCE = "Answer from your own knowledge and reasoning; no tools or databases are available."
AGENT_SENTENCE = "Answer from your own knowledge and reasoning; two tools are available and you may use them."
N_TOOLS = 2  # the prompt says "two tools", so any other number would make it untrue
# The sentence for another number of tools. agent_sentence(2) is checked below to equal AGENT_SENTENCE exactly,
# so arm T's wording cannot change.
TOOL_COUNT_WORDS = {1: "one tool is", 2: "two tools are", 3: "three tools are", 4: "four tools are"}
AGENT_KIND = "agent"
AGENT_TAG = "a"  # custom_id prefix; llm.KIND_TAGS has no entry for this arm (see below)

# Token allowances for the worst-case price of the next call. Text is counted in UTF-8 bytes, which can only
# overstate it (a token is at least one byte); the allowances cover what is not text.
FIRST_CALL_OVERHEAD_TOKENS = 2000  # the tool-use instructions the API adds, and message framing
TURN_OVERHEAD_TOKENS = 200
BLOCK_OVERHEAD_TOKENS = 64
TRACE_TEXT_CHARS = 4000  # interim remarks kept per turn in the trace
LIMIT_STOPS = ("max_turns", "budget_exhausted", "global_budget_exhausted", "timeout")
NOT_BILLED_STATUS = (400, 401, 403, 404, 413, 422, 429)

# What the model reads when it asks a tool about any sequence but the one in its question (see Agent).
OTHER_SEQUENCE = "Not run: in this conversation the tools answer only for the sequence given in the question."
RATE_LIMIT_WAITS_S = (30.0, 60.0)  # waits before resending a request the API turned away with a 429


def agent_sentence(n_tools: int = N_TOOLS) -> str:
    """The sentence that replaces the no-tools sentence, true for n_tools tools."""
    if n_tools not in TOOL_COUNT_WORDS:
        raise ValueError(f"no wording for {n_tools} tools; known: {sorted(TOOL_COUNT_WORDS)}")
    return f"Answer from your own knowledge and reasoning; {TOOL_COUNT_WORDS[n_tools]} available and you may use them."


if agent_sentence(N_TOOLS) != AGENT_SENTENCE:
    raise RuntimeError("agent_sentence(2) no longer equals the arm-T sentence")


def render_agent(seq: str, n_tools: int = N_TOOLS) -> str:
    """The arm-T prompt: prompts.render(seq) with the no-tools sentence replaced, and nothing else.

    Derived from the registered text at call time, so the two prompts cannot drift apart; if the registered
    sentence ever changes, this fails instead of silently sending the main prompt. With n_tools other than 2
    only the number in the sentence changes.
    """
    text = prompts.render(seq)
    if text.count(MAIN_SENTENCE) != 1:
        raise ValueError("the registered prompt no longer holds the no-tools sentence exactly once")
    return text.replace(MAIN_SENTENCE, agent_sentence(n_tools))


def agent_template_sha256(n_tools: int = N_TOOLS) -> str:
    """Fingerprint of the unfilled arm-T wording, stored in every trace so a silent edit is detectable."""
    template = prompts._TEMPLATE
    if template.count(MAIN_SENTENCE) != 1:
        raise ValueError("the registered template no longer holds the no-tools sentence exactly once")
    return hashlib.sha256(
        template.replace(MAIN_SENTENCE, agent_sentence(n_tools)).encode("utf-8")
    ).hexdigest()


def make_agent_custom_id(item_id: str, model: str, replicate: int) -> str:
    """'a_<modeltag>_r<replicate>_<itemid>': the main-arm id with the kind letter swapped.

    llm.make_custom_id knows only the kinds 'main' and 'probe' and llm.py is not ours to edit, so its
    checks are reused through a main-arm id and the leading letter is replaced.
    """
    return AGENT_TAG + llm.make_custom_id(item_id, model, replicate, "main")[1:]


def parse_agent_custom_id(custom_id: str) -> llm.RequestKey:
    """Invert make_agent_custom_id; the kind of the returned key is 'agent'."""
    if not isinstance(custom_id, str) or not custom_id.startswith(AGENT_TAG + "_"):
        raise ValueError(f"not an arm-T custom_id: {custom_id!r}")
    key = llm.parse_custom_id(llm.KIND_TAGS["main"] + custom_id[1:])
    return llm.RequestKey(key.item_id, key.model, key.replicate, AGENT_KIND)


@dataclass(frozen=True)
class Limits:
    """Everything that bounds one episode. All of it is enforced by the graph, none of it by the prompt."""

    per_item_cap_usd: float
    max_turns: int = 6  # model calls per item
    max_tool_calls: int = 6  # tool calls per item, refused ones included
    max_tokens: int = 16000  # per model call, as in the main arm
    timeout_s: float = 900.0  # wall clock per item
    tool_result_chars: int = 4000  # a longer tool result is cut before the model sees it
    close_tools_at_limits: bool = True  # tool_choice none on the last turn and once the tool calls are used
    effort: str = llm.EFFORT

    def __post_init__(self) -> None:
        for name in ("max_turns", "max_tool_calls", "max_tokens", "tool_result_chars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        for name in ("per_item_cap_usd", "timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
                raise ValueError(f"{name} must be a positive number, got {value!r}")
        if self.effort not in llm.EFFORTS:
            raise ValueError(f"effort must be one of {llm.EFFORTS}, got {self.effort!r}")


class Budget:
    """The run-wide ledger behind the global cap.

    Two totals, because a call can fail in a way that leaves its bill unknown (a timeout after the request
    left): `spent_usd` is what the reported usage adds up to, `spent_upper_usd` also holds the worst case
    of every call whose outcome is unknown. Caps are checked against the upper total.
    """

    def __init__(self, cap_usd: float, carried_usd: float = 0.0) -> None:
        is_number = isinstance(cap_usd, (int, float)) and not isinstance(cap_usd, bool)
        if not is_number or not 0 < cap_usd < float("inf"):
            raise ValueError(f"the global cap must be a positive number, got {cap_usd!r}")
        if not 0 <= carried_usd < float("inf"):
            raise ValueError(f"carried spending must be a non-negative number, got {carried_usd!r}")
        self.cap_usd = float(cap_usd)
        self.carried_usd = float(carried_usd)  # already recorded in the output file by earlier runs
        self.spent_usd = 0.0
        self.spent_upper_usd = float(carried_usd)

    def allows(self, worst_next_usd: float) -> bool:
        return self.spent_upper_usd + worst_next_usd <= self.cap_usd

    def charge(self, known_usd: float, upper_usd: float) -> None:
        self.spent_usd += known_usd
        self.spent_upper_usd += max(known_usd, upper_usd)


def _nbytes(value: Any) -> int:
    """UTF-8 bytes of a value written as JSON: an upper bound on its tokens."""
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))


def worst_call_usd(model: str, input_tokens_upper: int, max_tokens: int) -> float:
    """The most one call can cost: every input token at the dearest input price there is (a one-hour cache
    write, although no caching is requested) and an answer that runs to max_tokens. Thinking tokens are
    output tokens, so they are inside max_tokens."""
    price = llm._price(model)
    dearest = max(1.0, llm.CACHE_WRITE_5M, llm.CACHE_WRITE_1H)
    return (input_tokens_upper * price["input"] * dearest + max_tokens * price["output"]) / 1e6


def first_call_tokens(prompt: str, specs: Any) -> int:
    """Upper bound on the input tokens of an item's first call."""
    return _nbytes(prompt) + _nbytes(specs) + FIRST_CALL_OVERHEAD_TOKENS


def turn_growth_tokens(limits: Limits) -> int:
    """Nominal growth of the conversation per turn: a full reply plus full-size tool results."""
    per_result = 4 * limits.tool_result_chars + 200 + BLOCK_OVERHEAD_TOKENS
    return limits.max_tokens + limits.max_tool_calls * per_result + TURN_OVERHEAD_TOKENS


def nominal_item_usd(model: str, prompt: str, specs: Any, limits: Limits) -> float:
    """Cost of one item if every permitted turn ran to max_tokens with full-size tool results.

    Shown in the dry run for scale only. It is not the guarantee: the guarantee is the per-item cap, which
    the guard enforces before every call.
    """
    tokens = first_call_tokens(prompt, specs) + TURN_OVERHEAD_TOKENS
    total = 0.0
    for _ in range(limits.max_turns):
        total += worst_call_usd(model, tokens, limits.max_tokens)
        tokens += turn_growth_tokens(limits)
    return total


class ToolOutcome(NamedTuple):
    """What a tool call gave back. An error is an outcome the model reads, not an exception."""

    text: str
    is_error: bool = False


class ToolProvider(Protocol):
    """Where the tools come from. The agent never imports the tool code itself."""

    def list_tools(self) -> list[dict[str, Any]]:
        """Tool definitions as {'name', 'description', 'input_schema'}."""
        ...

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        """The result, or a readable error with is_error set. Raising means the harness itself failed."""
        ...


class ChatClient(Protocol):
    """The language model behind one method, so tests can script it."""

    def complete(
        self,
        *,
        model: str,
        max_tokens: int,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: dict[str, str] | None,
        effort: str,
        timeout_s: float,
    ) -> Any:
        """One reply, shaped like the SDK's Message (content, stop_reason, usage, model, id)."""
        ...


def clean_specs(specs: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Plain copies holding only what the API takes, in a fixed order.

    Built once per run and then sent unchanged on every call: the tool list is part of the conversation
    prefix the API compares, so it must never differ between two turns.
    """
    out: list[dict[str, Any]] = []
    for spec in specs:
        name = spec.get("name")
        schema = spec.get("input_schema")
        if not isinstance(name, str) or not name or not isinstance(schema, Mapping):
            raise ValueError(f"a tool needs a name and an input_schema, got {dict(spec)!r}")
        out.append(
            json.loads(
                json.dumps(
                    {
                        "name": name,
                        "description": str(spec.get("description") or "").strip(),
                        "input_schema": schema,
                    }
                )
            )
        )
    names = [spec["name"] for spec in out]
    if len(set(names)) != len(names):
        raise ValueError(f"tool names repeat: {names}")
    return sorted(out, key=lambda spec: spec["name"])


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def check_arguments(spec: Mapping[str, Any], arguments: Any) -> str | None:
    """Why these arguments cannot be passed on, or None. A light check: the tool validates the rest."""
    if not isinstance(arguments, Mapping):
        return f"the arguments must be a JSON object, got {type(arguments).__name__}"
    schema = spec["input_schema"]
    properties = schema.get("properties") or {}
    missing = [key for key in schema.get("required") or [] if key not in arguments]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    if schema.get("additionalProperties") is False:
        unknown = sorted(str(key) for key in arguments if key not in properties)
        if unknown:
            return f"unknown argument(s): {', '.join(unknown)}"
    for key, value in arguments.items():
        declared = properties.get(key)
        wanted = declared.get("type") if isinstance(declared, Mapping) else None
        kinds = _JSON_TYPES.get(wanted) if isinstance(wanted, str) else None
        if kinds is None:
            continue
        if not isinstance(value, kinds) or (isinstance(value, bool) and wanted != "boolean"):
            return f"argument {key!r} must be of type {wanted}, got {type(value).__name__}"
    return None


def bound_text(text: str, limit: int) -> str:
    """Cut a text to `limit` characters and say how much was cut."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[truncated: {len(text) - limit} more characters not shown]"


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)


def _outcome(value: Any) -> ToolOutcome:
    """Accept a ToolOutcome, a (text, is_error) pair, or a bare result from a simple provider."""
    if isinstance(value, ToolOutcome):
        return ToolOutcome(_as_text(value.text), bool(value.is_error))
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], bool):
        return ToolOutcome(_as_text(value[0]), value[1])
    return ToolOutcome(_as_text(value), False)


class InProcessTools:
    """Tools as plain Python functions: for tests, and as a fallback when no MCP server can be started.

    `readable` are the exception types whose message is written for the caller (a refused sequence, a
    sequence with no precomputed result). They become error results with that message, as the MCP server
    does. Any other exception is a crash: it is raised, and the agent tells the model only that the call
    failed, so internal detail never reaches the model.
    """

    def __init__(
        self,
        functions: Mapping[str, Callable[..., Any]],
        specs: Iterable[Mapping[str, Any]],
        readable: tuple[type[Exception], ...] = (Exception,),
    ) -> None:
        self._functions = dict(functions)
        self._specs = clean_specs(specs)
        self._readable = readable
        if sorted(self._functions) != [spec["name"] for spec in self._specs]:
            raise ValueError("every tool needs exactly one function and one spec")

    @classmethod
    def from_module(cls, module_name: str = "foldrecall.tools") -> InProcessTools:
        """The registered tools straight from the tool module, with the specs it publishes (tool_specs).

        The module finds its precomputed table through its own configuration (tools.configure or the
        FOLDRECALL_TOOL_CACHE variable), exactly as the MCP server does.
        """
        import importlib

        module = importlib.import_module(module_name)
        specs = module.tool_specs()
        functions = {spec["name"]: getattr(module, spec["name"]) for spec in specs}
        return cls(functions, specs, (module.ToolError,))

    def list_tools(self) -> list[dict[str, Any]]:
        return json.loads(json.dumps(self._specs))

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        if name not in self._functions:
            return ToolOutcome(f"There is no tool named {name!r}.", True)
        try:
            return _outcome(self._functions[name](**arguments))
        except self._readable as exc:
            return ToolOutcome(str(exc) or type(exc).__name__, True)


def server_env() -> dict[str, str]:
    """What the tool server inherits beyond the MCP client's safe defaults: where the code and the
    precomputed tables are, and the thread caps. Never a credential (the API key lives in a file)."""
    keep = ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "HF_HOME")
    return {key: value for key, value in os.environ.items() if key in keep or key.startswith("FOLDRECALL_")}


class McpTools:
    """The tools as any MCP client sees them, over one session kept open for the whole run.

    `target` is anything mcp.Client accepts: StdioServerParameters (the real server as a subprocess, see
    `stdio`), a URL, or a server object in this process. The session lives on its own thread with its own
    event loop, because the MCP client is asynchronous and must be entered and left by one task, while the
    graph is synchronous. A failed session is dropped and the next call starts a new one.
    """

    def __init__(self, target: Any, timeout_s: float = 120.0) -> None:
        self._target = target
        self._timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[Any] | None = None
        self._current: concurrent.futures.Future[Any] | None = None

    @classmethod
    def stdio(
        cls,
        command: str | None = None,
        args: Sequence[str] = ("-m", "foldrecall.mcp_server"),
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        timeout_s: float = 120.0,
    ) -> McpTools:
        """The real server: `python -m foldrecall.mcp_server`, spoken to over its stdin and stdout."""
        from mcp import StdioServerParameters

        params = StdioServerParameters(
            command=command or sys.executable,
            args=list(args),
            env=dict(env) if env is not None else server_env(),
            cwd=cwd,
        )
        return cls(params, timeout_s)

    def __enter__(self) -> McpTools:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def _serve(self, ready: concurrent.futures.Future[Any]) -> None:
        from mcp import Client

        queue: asyncio.Queue[Any] = asyncio.Queue()
        async with Client(self._target, read_timeout_seconds=self._timeout_s) as client:
            self._loop = asyncio.get_running_loop()
            self._queue = queue
            ready.set_result(None)
            while True:
                job = await queue.get()
                if job is None:
                    return
                method, args, future = job
                try:
                    result = await getattr(client, method)(*args)
                except Exception as exc:
                    future.set_exception(exc)
                else:
                    future.set_result(result)

    def _thread_main(self, ready: concurrent.futures.Future[Any]) -> None:
        error: BaseException | None = None
        try:
            asyncio.run(self._serve(ready))
        except BaseException as exc:
            error = exc
        # Whoever is still waiting must not wait for its timeout: the session is gone.
        ended = RuntimeError(f"the MCP session ended ({type(error).__name__ if error else 'closed'})")
        for future in (ready, self._current):
            if future is not None and not future.done():
                future.set_exception(ended)

    def _start(self) -> None:
        ready: concurrent.futures.Future[Any] = concurrent.futures.Future()
        thread = threading.Thread(target=self._thread_main, args=(ready,), daemon=True, name="mcp-tools")
        thread.start()
        self._thread = thread
        ready.result(timeout=self._timeout_s)

    def _stop(self) -> None:
        thread, loop, queue = self._thread, self._loop, self._queue
        self._thread = self._loop = self._queue = self._current = None
        if thread is None or not thread.is_alive():
            return
        if loop is not None and queue is not None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except RuntimeError:
                pass  # the loop closed between the check and the call
        thread.join(timeout=15)

    def _ask(self, method: str, *args: Any) -> Any:
        from mcp import MCPError

        with self._lock:
            try:
                if self._thread is None or not self._thread.is_alive():
                    self._start()
                assert self._loop is not None and self._queue is not None
                future: concurrent.futures.Future[Any] = concurrent.futures.Future()
                self._current = future
                self._loop.call_soon_threadsafe(self._queue.put_nowait, (method, args, future))
                return future.result(timeout=self._timeout_s + 10)
            except MCPError:
                raise  # the server answered with a protocol error; the session is fine
            except Exception:
                self._stop()
                raise

    def close(self) -> None:
        with self._lock:
            self._stop()

    def list_tools(self) -> list[dict[str, Any]]:
        out = []
        for tool in self._ask("list_tools").tools:
            schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
            out.append(
                {
                    "name": tool.name,
                    "description": (tool.description or "").strip(),
                    "input_schema": schema or {"type": "object"},
                }
            )
        return out

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        from mcp import MCPError

        try:
            result = self._ask("call_tool", name, dict(arguments))
        except MCPError as exc:
            return ToolOutcome(f"{exc}", True)
        texts = [getattr(block, "text", "") for block in result.content]
        if result.is_error:
            return ToolOutcome("\n".join(texts), True)
        structured = getattr(result, "structured_content", None)
        if isinstance(structured, dict):
            data = structured["result"] if set(structured) == {"result"} else structured
            return ToolOutcome(_as_text(data), False)
        if len(texts) == 1:
            try:
                return ToolOutcome(_as_text(json.loads(texts[0])), False)
            except ValueError:
                return ToolOutcome(texts[0], False)
        return ToolOutcome("\n".join(texts), False)


class CombinedTools:
    """Several tool providers behind one: their tool lists joined, each call sent to the provider that lists
    that tool. The retrieval demo uses it to add the Swiss-Prot server (python -m foldrecall.rag) to the two
    protein tools of arm T.

    The routing table is fixed by the first listing. The tool list is part of the conversation the API
    compares from turn to turn (see clean_specs), so a provider whose list changes later is a harness
    failure, never a silent re-route. Two providers may not list the same tool name.
    """

    def __init__(self, providers: Sequence[ToolProvider]) -> None:
        if not providers:
            raise ValueError("CombinedTools needs at least one provider")
        self._providers = list(providers)
        self._route: dict[str, ToolProvider] | None = None

    def __enter__(self) -> CombinedTools:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def list_tools(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        route: dict[str, ToolProvider] = {}
        for provider in self._providers:
            for spec in provider.list_tools():
                name = spec.get("name")
                if not isinstance(name, str) or not name:
                    raise ValueError(f"a provider listed a tool without a name: {dict(spec)!r}")
                if name in route:
                    raise ValueError(f"two providers list a tool named {name!r}")
                route[name] = provider
                out.append(spec)
        if self._route is not None and set(route) != set(self._route):
            raise RuntimeError(
                f"the tool list changed during the run: {sorted(self._route)} -> {sorted(route)}"
            )
        self._route = route
        return out

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        if self._route is None:
            self.list_tools()
        assert self._route is not None
        provider = self._route.get(name)
        if provider is None:
            return ToolOutcome(f"There is no tool named {name!r}.", True)
        return _outcome(provider.call_tool(name, arguments))

    def close(self) -> None:
        """Close every provider that can be closed, all of them even if one fails; then report the first
        failure."""
        failures: list[Exception] = []
        for provider in self._providers:
            close = getattr(provider, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    failures.append(exc)
        if failures:
            raise failures[0]


class ChatError(RuntimeError):
    """A model call that gave no reply. The message is safe to print: the key was cut out of it.

    `maybe_billed` says whether the request may still be charged (a timeout, a dropped connection, a server
    error: yes; a request the API refused outright: no). The caps count the worst case when it may.
    """

    def __init__(self, message: str, kind: str, maybe_billed: bool) -> None:
        super().__init__(message)
        self.kind = kind
        self.maybe_billed = maybe_billed


class AnthropicChat:
    """Claude through the official SDK, with the main arm's request shape plus the tool list.

    Streaming, because a long thinking answer can outlast the HTTP timeout of a plain call, and because
    reading the stream event by event lets the wall-clock limit cut a call that is still running. The SDK's
    automatic retries are off: it would resend a request whose first copy may already be billed. The one
    resend made here is after a 429, which the API answers before doing any work, so nothing was billed.
    """

    def __init__(
        self,
        client: Any,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        waits_s: Sequence[float] = RATE_LIMIT_WAITS_S,
    ) -> None:
        self._raw = client
        self._client = client.with_options(max_retries=0)
        self._clock = clock
        self._sleep = sleep
        self._waits_s = tuple(waits_s)

    def redact(self, text: str) -> str:
        key = getattr(self._raw, "api_key", None)
        return text.replace(key, "[redacted]") if isinstance(key, str) and key else text

    def _once(self, params: dict[str, Any], deadline: float) -> tuple[Any, tuple[str, str, bool] | None, Any]:
        """(message, failure, HTTP status) of one attempt."""
        message = None
        failure: tuple[str, str, bool] | None = None
        status = None
        try:
            # The HTTP timeout bounds each wait for data; the loop bounds the whole reply.
            with self._client.messages.stream(**params, timeout=max(1.0, deadline - self._clock())) as stream:
                for _event in stream:
                    if self._clock() > deadline:
                        raise TimeoutError("the time limit passed while the reply was still streaming")
                message = stream.get_final_message()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            failure = (llm._safe(exc, self._raw), type(exc).__name__, status not in NOT_BILLED_STATUS)
        return message, failure, status

    def complete(
        self,
        *,
        model: str,
        max_tokens: int,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: dict[str, str] | None,
        effort: str,
        timeout_s: float,
    ) -> Any:
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "output_config": {"effort": effort},
            "messages": messages,
            "tools": tools,
        }
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
        deadline = self._clock() + timeout_s
        failure: tuple[str, str, bool] | None = None
        for wait in (*self._waits_s, None):
            message, failure, status = self._once(params, deadline)
            if failure is None:
                return message
            if status != 429 or wait is None or self._clock() + wait >= deadline:
                break
            self._sleep(wait)
        # Raised outside any except block, as in llm.py, so no SDK exception (which holds the request and
        # with it the authorization header) is chained to the error that travels on.
        assert failure is not None
        raise ChatError(*failure)


class AgentState(TypedDict, total=False):
    seq: str
    model: str
    deadline: float
    messages: Annotated[list[dict[str, Any]], operator.add]  # append-only
    turn_log: Annotated[list[dict[str, Any]], operator.add]
    tool_calls: Annotated[list[dict[str, Any]], operator.add]
    problems: Annotated[list[str], operator.add]
    turns: int  # model calls sent, a failed one included
    n_tool_calls: int  # tool calls asked for, refused ones included
    spent_usd: float  # from reported usage
    spent_upper_usd: float  # plus the worst case of calls whose bill is unknown
    context_tokens: int  # upper bound on the conversation as of the last reply
    pending_tokens: int  # upper bound on what was appended since
    next_worst_usd: float
    last: Any  # the last reply, as the SDK returned it
    stop: str | None
    error: dict[str, Any] | None
    final: dict[str, Any] | None


def _visible_text(content: Any) -> str:
    """Text blocks only. Thinking is never read, as in llm._fill_from_message."""
    if not isinstance(content, list):
        return ""
    parts = [llm._field(block, "text") for block in content if llm._field(block, "type") == "text"]
    return "".join(part for part in parts if isinstance(part, str))


def _onward(target: str) -> Callable[[AgentState], str]:
    def route(state: AgentState) -> str:
        return "finalize" if state.get("stop") else target

    return route


class Agent:
    """The compiled graph plus what it needs. One instance serves a whole run, for every model.

    own_sequence_only: a tool call about any sequence other than the item's own is answered with one fixed
    refusal and never reaches the tool. The precomputed table holds the benchmark sequences, so a tool
    that answered for an edited sequence would tell the model that the edit is a benchmark sequence (the
    wild type, say), which is the label by another road. The real stdio server has no allow-list of its
    own (mcp_server.build_server has one, its entry point does not), so the rule is enforced here.
    """

    def __init__(
        self,
        chat: ChatClient,
        tools: ToolProvider,
        limits: Limits,
        budget: Budget,
        clock: Callable[[], float] = time.monotonic,
        own_sequence_only: bool = True,
        n_tools: int = N_TOOLS,
    ) -> None:
        self.chat = chat
        self.tools = tools
        self.limits = limits
        self.budget = budget
        self.clock = clock
        self.own_sequence_only = own_sequence_only
        agent_sentence(n_tools)  # refuses a count with no wording
        self.n_tools = n_tools
        self.specs = clean_specs(tools.list_tools())
        if len(self.specs) != n_tools:
            names = [spec["name"] for spec in self.specs]
            raise ValueError(
                f"the prompt says {TOOL_COUNT_WORDS[n_tools]} available; the provider lists {names}"
            )
        self._by_name = {spec["name"]: spec for spec in self.specs}
        self.specs_sha256 = hashlib.sha256(json.dumps(self.specs, sort_keys=True).encode("utf-8")).hexdigest()
        self.graph = self._build()

    def _build(self) -> Any:
        graph = StateGraph(AgentState)
        for name, body in (
            ("guard", self._guard),
            ("model", self._model),
            ("tools", self._tools),
            ("finalize", self._finalize),
        ):
            graph.add_node(name, self._shielded(name, body))
        graph.add_edge(START, "guard")
        graph.add_conditional_edges("guard", _onward("model"), {"model": "model", "finalize": "finalize"})
        graph.add_conditional_edges("model", _onward("tools"), {"tools": "tools", "finalize": "finalize"})
        graph.add_conditional_edges("tools", _onward("guard"), {"guard": "guard", "finalize": "finalize"})
        graph.add_edge("finalize", END)
        return graph.compile()

    def _redact(self, text: str) -> str:
        redact = getattr(self.chat, "redact", None)
        return redact(text) if callable(redact) else text

    def _error(self, where: str, exc: BaseException) -> dict[str, Any]:
        return {
            "where": where,
            "type": getattr(exc, "kind", None) or type(exc).__name__,
            "message": bound_text(self._redact(str(exc)), 500),
        }

    def _shielded(
        self,
        name: str,
        body: Callable[[AgentState], dict[str, Any]],
    ) -> Callable[[AgentState], dict[str, Any]]:
        """A bug in a node must cost one item, not the run: it becomes a stop reason like any other."""

        def node(state: AgentState) -> dict[str, Any]:
            try:
                return body(state)
            except Exception as exc:
                return {"stop": "error", "error": self._error(name, exc)}

        return node

    # guard: may one more call be made?
    def _guard(self, state: AgentState) -> dict[str, Any]:
        limits = self.limits
        if state["turns"] >= limits.max_turns:
            return {"stop": "max_turns"}
        if self.clock() >= state["deadline"]:
            return {"stop": "timeout"}
        tokens = state["context_tokens"] + state["pending_tokens"] + TURN_OVERHEAD_TOKENS
        worst = worst_call_usd(state["model"], tokens, limits.max_tokens)
        if state["spent_upper_usd"] + worst > limits.per_item_cap_usd:
            return {"stop": "budget_exhausted", "next_worst_usd": worst}
        if not self.budget.allows(worst):
            return {"stop": "global_budget_exhausted", "next_worst_usd": worst}
        return {"next_worst_usd": worst}

    # model: one call
    def _model(self, state: AgentState) -> dict[str, Any]:
        limits = self.limits
        turn = state["turns"] + 1
        worst = state["next_worst_usd"]
        closing = limits.close_tools_at_limits and (
            turn >= limits.max_turns or state["n_tool_calls"] >= limits.max_tool_calls
        )
        began = self.clock()
        response = None
        failure: BaseException | None = None
        try:
            response = self.chat.complete(
                model=state["model"],
                max_tokens=limits.max_tokens,
                messages=state["messages"],
                tools=self.specs,
                tool_choice={"type": "none"} if closing else None,
                effort=limits.effort,
                timeout_s=max(1.0, state["deadline"] - began),
            )
        except Exception as exc:
            failure = exc
        seconds = round(self.clock() - began, 3)
        content = llm._field(response, "content")
        if failure is None and not isinstance(content, list):
            failure = TypeError("the reply has no content list")
        if failure is not None:
            upper = worst if getattr(failure, "maybe_billed", True) else 0.0
            self.budget.charge(0.0, upper)
            entry = {
                "turn": turn,
                "error": getattr(failure, "kind", None) or type(failure).__name__,
                "worst_case_charged_usd": upper,
                "seconds": seconds,
            }
            return {
                "turns": turn,
                "spent_upper_usd": state["spent_upper_usd"] + upper,
                "stop": "error",
                "error": self._error("model", failure),
                "turn_log": [entry],
            }

        usage = llm._field(response, "usage")
        problems: list[str] = []
        try:
            usd = llm.cost(state["model"], usage, batch=False)
            prompt_tokens = sum(
                llm._tokens(usage, name)
                for name in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
            )
            context = prompt_tokens + llm._tokens(usage, "output_tokens")
            upper = usd
        except (KeyError, ValueError, TypeError) as exc:
            usd = 0.0
            upper = worst
            sent = state["context_tokens"] + state["pending_tokens"] + TURN_OVERHEAD_TOKENS
            context = sent + limits.max_tokens
            problems.append(f"turn {turn}: cost not computed ({exc}); its worst case was charged to the caps")
        if usd > worst:
            problems.append(f"turn {turn}: cost ${usd:.4f} is above its worst-case bound ${worst:.4f}")
        self.budget.charge(usd, upper)
        stop_reason = llm._field(response, "stop_reason")
        uses = [block for block in content if llm._field(block, "type") == "tool_use"]
        entry = {
            "turn": turn,
            "stop_reason": stop_reason,
            "content_types": [str(llm._field(block, "type")) for block in content],
            "text": bound_text(_visible_text(content), TRACE_TEXT_CHARS),
            "usage": llm._usage_record(usage),
            "cost_usd": usd,
            "worst_case_usd": worst,
            "tool_choice": "none" if closing else "auto",
            "n_tool_use": len(uses),
            "seconds": seconds,
        }
        update: dict[str, Any] = {
            "turns": turn,
            "last": response,
            "spent_usd": state["spent_usd"] + usd,
            "spent_upper_usd": state["spent_upper_usd"] + max(usd, upper),
            "context_tokens": context,
            "pending_tokens": 0,
            "turn_log": [entry],
            "problems": problems,
        }
        if stop_reason == "tool_use" and uses:
            # The SDK's own list, untouched: thinking blocks and their signatures must go back as they came.
            update["messages"] = [{"role": "assistant", "content": content}]
        elif stop_reason == "tool_use":
            update["stop"] = "error"
            update["error"] = {
                "where": "model",
                "type": "ProtocolError",
                "message": "stop_reason is tool_use but the reply holds no tool_use block",
            }
        else:
            # Tools run only on stop_reason tool_use. A reply cut by max_tokens or a refusal may hold a
            # half-written tool call; it is never executed.
            update["stop"] = "final" if stop_reason == "end_turn" else str(stop_reason or "unknown_stop")
        return update

    def _one_call(
        self,
        name: Any,
        arguments: Any,
        n_calls: int,
        state: AgentState,
    ) -> tuple[str, str, bool, str]:
        """(status, text for the model, is_error, detail for the trace) of one requested tool call."""
        limits = self.limits
        if n_calls > limits.max_tool_calls:
            text = (
                f"Not run: the limit of {limits.max_tool_calls} tool calls for this conversation was reached."
            )
            return "limit", text, True, ""
        spec = self._by_name.get(name) if isinstance(name, str) else None
        if spec is None:
            return (
                "unknown_tool",
                f"There is no tool named {name!r}. The tools are: {', '.join(self._by_name)}.",
                True,
                "",
            )
        problem = check_arguments(spec, arguments)
        if problem is not None:
            return "invalid_arguments", f"Not run: {problem}.", True, ""
        if self.own_sequence_only and "sequence" in arguments and arguments["sequence"] != state["seq"]:
            return "other_sequence", OTHER_SEQUENCE, True, ""
        if self.clock() >= state["deadline"]:
            return "timeout", "Not run: the time limit for this conversation has passed.", True, ""
        try:
            outcome = _outcome(self.tools.call_tool(name, dict(arguments)))
        except Exception as exc:
            # The harness failed, not the tool. The model is told so; the trace keeps the reason.
            return (
                "exception",
                f"The tool call failed ({type(exc).__name__}).",
                True,
                bound_text(self._redact(str(exc)), 500),
            )
        return ("tool_error" if outcome.is_error else "ok"), outcome.text, outcome.is_error, ""

    # tools: run what was asked for, answer every call
    def _tools(self, state: AgentState) -> dict[str, Any]:
        limits = self.limits
        results: list[dict[str, Any]] = []
        log: list[dict[str, Any]] = []
        n_calls = state["n_tool_calls"]
        for block in llm._field(state["last"], "content"):
            if llm._field(block, "type") != "tool_use":
                continue
            n_calls += 1
            name = llm._field(block, "name")
            arguments = llm._field(block, "input")
            began = self.clock()
            status, text, is_error, detail = self._one_call(name, arguments, n_calls, state)
            sent = bound_text(text, limits.tool_result_chars) or "(empty result)"
            use_id = llm._field(block, "id")
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": use_id, "content": sent}
            if is_error:
                result["is_error"] = True
            results.append(result)
            entry = {
                "turn": state["turns"],
                "id": use_id,
                "name": name if isinstance(name, str) else repr(name),
                "arguments": json.loads(bound_json(arguments)),
                "status": status,
                "is_error": is_error,
                "result": sent,
                "result_chars": len(text),
                "truncated": len(text) > limits.tool_result_chars,
                "seconds": round(self.clock() - began, 3),
            }
            if detail:
                entry["detail"] = detail
            log.append(entry)
        pending = state["pending_tokens"] + sum(_nbytes(result) + BLOCK_OVERHEAD_TOKENS for result in results)
        return {
            "messages": [{"role": "user", "content": results}],
            "tool_calls": log,
            "n_tool_calls": n_calls,
            "pending_tokens": pending,
        }

    # finalize: read the answer with the main arm's parser
    def _finalize(self, state: AgentState) -> dict[str, Any]:
        text = final_text(state.get("last"))
        final: dict[str, Any] = {
            "answered": bool(text.strip()),
            "ok": False,
            "p_ok": False,
            "ss_ok": False,
            "contacts_ok": False,
            "p_fold": None,
            "n_contacts": 0,
            "problems": [],
        }
        if text.strip():
            parsed = prompts.parse(text, len(state["seq"]))
            final.update(
                ok=parsed.ok,
                p_ok=parsed.p_ok,
                ss_ok=parsed.ss_ok,
                contacts_ok=parsed.contacts_ok,
                p_fold=parsed.p_fold,
                n_contacts=len(parsed.contacts),
                problems=list(parsed.problems),
            )
        return {"final": final}

    def run_item(self, item_id: str, seq: str, model: str, replicate: int) -> dict[str, Any]:
        """One episode as one record. Only a bad id, model or replicate raises (before anything is sent);
        whatever goes wrong afterwards is written into the record."""
        custom_id = make_agent_custom_id(item_id, model, replicate)
        before = (self.budget.spent_usd, self.budget.spent_upper_usd)
        started = self.clock()
        state: Mapping[str, Any] = {}
        failure: BaseException | None = None
        try:
            prompt = render_agent(seq, self.n_tools)
            initial: AgentState = {
                "seq": seq,
                "model": model,
                "deadline": started + self.limits.timeout_s,
                "messages": [{"role": "user", "content": prompt}],
                "turn_log": [],
                "tool_calls": [],
                "problems": [],
                "turns": 0,
                "n_tool_calls": 0,
                "spent_usd": 0.0,
                "spent_upper_usd": 0.0,
                "context_tokens": first_call_tokens(prompt, self.specs),
                "pending_tokens": 0,
                "next_worst_usd": 0.0,
                "last": None,
                "stop": None,
                "error": None,
                "final": None,
            }
            state = self.graph.invoke(initial, {"recursion_limit": 3 * self.limits.max_turns + 10})
        except Exception as exc:
            failure = exc
        seconds = self.clock() - started
        return self._record(custom_id, item_id, model, replicate, state, failure, before, seconds)

    def _record(
        self,
        custom_id: str,
        item_id: str,
        model: str,
        replicate: int,
        state: Mapping[str, Any],
        failure: BaseException | None,
        before: tuple[float, float],
        seconds: float,
    ) -> dict[str, Any]:
        """The same fields as a line written by llm.collect, plus `trace`.

        `text` is the final answer only: the text blocks of the last reply when the episode ended on a reply
        that asked for no tool, otherwise empty (an interim remark before a tool call is not an answer).
        `usage` and `cost_usd` are summed over the turns. result_type is 'succeeded' when at least one reply
        came back and no error ended the episode, 'errored' when one did, 'canceled' when a limit stopped
        the item before its first call.
        """
        record = llm._blank_record(None, model, None)
        record.update(custom_id=custom_id, item_id=item_id, replicate=replicate, kind=AGENT_KIND)
        stop = state.get("stop") or "error"
        error = state.get("error")
        if failure is not None:
            stop = "error"
            error = self._error("graph", failure)
            # The graph's own totals are lost with it; the ledger still knows what this item was charged.
            spent = self.budget.spent_usd - before[0]
            spent_upper = self.budget.spent_upper_usd - before[1]
        else:
            spent = state.get("spent_usd", 0.0)
            spent_upper = state.get("spent_upper_usd", 0.0)
        last = state.get("last")
        if last is not None:
            llm._fill_from_message(record, last, batch=False)
            record["text"] = final_text(last)
        turn_log = list(state.get("turn_log") or [])
        usages = [entry["usage"] for entry in turn_log if entry.get("usage")]
        if usages:
            record["usage"] = sum_usage(usages)
            record["thinking_tokens"] = record["usage"]["thinking_tokens"]
        record["cost_usd"] = spent
        turns = state.get("turns", 0)
        if stop == "error":
            record["result_type"] = "errored"
            record["error_type"] = (error or {}).get("type")
            record["error_message"] = (error or {}).get("message")
        else:
            record["result_type"] = "succeeded" if turns else "canceled"
        record["problems"] = list(record["problems"]) + list(state.get("problems") or [])
        if stop in LIMIT_STOPS:
            record["problems"].append(f"stopped by {stop} before a final answer")
        tool_calls = list(state.get("tool_calls") or [])
        n_harness = sum(1 for call in tool_calls if call["status"] == "exception")
        if n_harness:
            record["problems"].append(f"{n_harness} tool call(s) failed in the harness, not in the tool")
        record["trace"] = {
            "agent_prompt_version": AGENT_PROMPT_VERSION,
            "prompt_sha256": agent_template_sha256(self.n_tools),
            "tools": [spec["name"] for spec in self.specs],
            "tools_sha256": self.specs_sha256,
            "stop": stop,
            "turns": turns,
            "n_tool_calls": state.get("n_tool_calls", 0),
            "spent_usd": spent,
            "spent_upper_usd": spent_upper,
            "tool_calls": tool_calls,
            "turn_log": turn_log,
            "final_parse": state.get("final"),
            "error": error,
            "limits": asdict(self.limits),
            "own_sequence_only": self.own_sequence_only,
            "n_tools": self.n_tools,
            "seconds": round(seconds, 3),
        }
        return record


def final_text(last: Any) -> str:
    """The answer text of an episode: text blocks of the last reply, unless that reply asked for a tool."""
    if last is None or llm._field(last, "stop_reason") == "tool_use":
        return ""
    return _visible_text(llm._field(last, "content"))


def bound_json(value: Any, limit: int = 2000) -> str:
    """A JSON text of bounded size for the trace: the value itself, or its cut-off text as a JSON string."""
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else json.dumps(bound_text(text, limit), ensure_ascii=False)


def sum_usage(usages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Token counts added over the turns of one episode, in the shape of llm._usage_record."""
    out: dict[str, Any] = {}
    for name in (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "thinking_tokens",
    ):
        values = [usage.get(name) for usage in usages]
        known = [value for value in values if isinstance(value, int) and not isinstance(value, bool)]
        out[name] = sum(known) if known else None
    out["service_tier"] = usages[-1].get("service_tier")
    out["inference_geo"] = usages[-1].get("inference_geo")
    return out


def read_done(out_path: str | Path) -> tuple[set[str], float, int]:
    """(custom_ids already in the file, what they were charged, unreadable lines).

    A line cut short by a crash cannot be read; its item runs again and its spending is not carried, so
    after a crash the run-wide total can be short by that one episode.
    """
    path = Path(out_path).expanduser()
    done: set[str] = set()
    carried = 0.0
    bad = 0
    if not path.exists():
        return done, carried, bad
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                custom_id = record["custom_id"]
                trace = record.get("trace") or {}
                charged = trace.get("spent_upper_usd", record.get("cost_usd")) or 0.0
                carried += float(charged)
            except (ValueError, KeyError, TypeError, AttributeError):
                bad += 1
                continue
            done.add(custom_id)
    return done, carried, bad


def run_arm(
    chat: ChatClient,
    tools: ToolProvider,
    limits: Limits,
    work: Sequence[tuple[str, str, str, int]],
    out_path: str | Path,
    global_cap_usd: float,
    *,
    clock: Callable[[], float] = time.monotonic,
    on_record: Callable[[dict[str, Any]], None] | None = None,
    own_sequence_only: bool = True,
    n_tools: int = N_TOOLS,
) -> dict[str, Any]:
    """Run (item_id, seq, model, replicate) episodes in order, one JSON line each, and return the totals.

    Resumable: an episode whose custom_id is already in the file is skipped, and what the file's records
    were charged counts against the global cap, so the cap covers the file, not the process. When the
    global cap stops the run, items that spent nothing get no line and can run later under a higher cap.
    """
    ids = [make_agent_custom_id(item_id, model, replicate) for item_id, _, model, replicate in work]
    if len(set(ids)) != len(ids):
        raise ValueError("the work list repeats an (item, model, replicate)")
    out = Path(out_path).expanduser()
    done, carried, bad_lines = read_done(out)
    budget = Budget(global_cap_usd, carried)
    agent = Agent(chat, tools, limits, budget, clock, own_sequence_only, n_tools)
    summary: dict[str, Any] = {
        "out_path": str(out),
        "n_work": len(work),
        "skipped": 0,
        "written": 0,
        "not_run": 0,
        "stopped": None,
        "bad_lines": bad_lines,
        "carried_usd": carried,
        "global_cap_usd": budget.cap_usd,
    }
    stops: Counter[str] = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = out.exists() and out.stat().st_size > 0 and not out.read_bytes().endswith(b"\n")
    with out.open("a", encoding="utf-8") as handle:
        if needs_newline:
            handle.write("\n")
        for index, (custom_id, (item_id, seq, model, replicate)) in enumerate(zip(ids, work, strict=True)):
            if custom_id in done:
                summary["skipped"] += 1
                continue
            record = agent.run_item(item_id, seq, model, replicate)
            trace = record["trace"]
            out_of_money = trace["stop"] == "global_budget_exhausted"
            if not (out_of_money and trace["turns"] == 0):
                handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                summary["written"] += 1
                stops[trace["stop"]] += 1
                if on_record is not None:
                    on_record(record)
            if out_of_money:
                summary["stopped"] = "global_budget_exhausted"
                rest = [other for other in ids[index:] if other not in done]
                summary["not_run"] = len(rest) - (0 if trace["turns"] == 0 else 1)
                break
    summary.update(
        stops=dict(sorted(stops.items())), spent_usd=budget.spent_usd, spent_upper_usd=budget.spent_upper_usd
    )
    return summary


def load_agent_responses(jsonl_path: str | Path, lengths: dict[str, int]) -> Any:
    """Arm-T records as the table analysis.load_responses makes for the main arm, with kind 'agent'.

    analysis.load_responses reads custom ids through llm.parse_custom_id, which rejects the 'a_' prefix, and
    neither module is ours to edit. So the ids are rewritten to the main form in a temporary copy, the
    unchanged loader and parser run on it, and the kind is set back, so the rows cannot pass for arm M.
    """
    from foldrecall import analysis

    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "responses.jsonl"
        with open(jsonl_path, encoding="utf-8") as source, copy.open("w", encoding="utf-8") as target:
            for line in source:
                if not line.strip():
                    continue
                record = json.loads(line)
                key = parse_agent_custom_id(record["custom_id"])
                record["custom_id"] = llm.make_custom_id(key.item_id, key.model, key.replicate, "main")
                target.write(json.dumps(record) + "\n")
        table = analysis.load_responses(str(copy), lengths)
    table["kind"] = AGENT_KIND
    return table
