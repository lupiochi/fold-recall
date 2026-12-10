"""Chat client for any server that speaks the OpenAI chat-completions format (vLLM, Ollama, llama.cpp).

OpenAICompatChat implements agent.ChatClient: it translates Anthropic-shaped messages, tools and tool_choice to
the wire format and back. Reasoning text is dropped here and only recorded as a text-less `thinking` block. A reply
cut by the token limit that holds a tool call is reported as max_tokens, so a half-written call is never executed.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from foldrecall import agent, llm

PATH = "chat/completions"
ERROR_BODY_CHARS = 300
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
REASONING_FIELDS = ("reasoning_content", "reasoning")
RESERVED_FIELDS = (
    "model",
    "messages",
    "tools",
    "tool_choice",
    "stream",
    "max_tokens",
    "max_completion_tokens",
)
STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "content_filter": "refusal",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
}


class MalformedReply(ValueError):
    """The server answered 200 with something that is not a chat completion."""


def _block_text(blocks: Sequence[Any]) -> str:
    parts = [llm._field(block, "text") for block in blocks if llm._field(block, "type") == "text"]
    return "".join(part for part in parts if isinstance(part, str))


def _arguments_text(value: Any) -> str:
    """Tool-call arguments as the JSON text the format wants. Text that did not parse goes back as it came."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _block_text(content)
    raise TypeError(f"a tool result must be text or a list of text blocks, got {type(content).__name__}")


def to_openai_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The conversation in the server's format. Blocks other than text, tool_use and tool_result are dropped:
    that is where a thinking marker goes."""
    out: list[dict[str, Any]] = []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role not in ("user", "assistant"):
            raise ValueError(f"a message is from 'user' or 'assistant', got {role!r}")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise TypeError(f"message content must be text or a list of blocks, got {type(content).__name__}")
        if role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": _block_text(content)}
            calls = [
                {
                    "id": str(llm._field(block, "id")),
                    "type": "function",
                    "function": {
                        "name": str(llm._field(block, "name")),
                        "arguments": _arguments_text(llm._field(block, "input")),
                    },
                }
                for block in content
                if llm._field(block, "type") == "tool_use"
            ]
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
            continue
        for block in content:
            if llm._field(block, "type") == "tool_result":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(llm._field(block, "tool_use_id")),
                        "content": _result_text(llm._field(block, "content")),
                    }
                )
        rest = _block_text(content)
        if rest:
            out.append({"role": "user", "content": rest})
    return out


def to_openai_tools(specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec.get("description", ""),
                "parameters": spec["input_schema"],
            },
        }
        for spec in specs
    ]


def to_openai_tool_choice(choice: Mapping[str, str]) -> Any:
    kind = choice.get("type")
    if kind in ("none", "auto"):
        return kind
    if kind == "any":
        return "required"
    if kind == "tool" and isinstance(choice.get("name"), str):
        return {"type": "function", "function": {"name": choice["name"]}}
    raise ValueError(f"no counterpart for tool_choice {dict(choice)!r}")


def _used_ids(messages: Sequence[Mapping[str, Any]]) -> set[str]:
    used: set[str] = set()
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            used.update(
                str(llm._field(block, "id")) for block in content if llm._field(block, "type") == "tool_use"
            )
    return used


def split_thinking(text: str) -> tuple[str, bool]:
    """(visible text, whether inline thinking was cut). Only a <think> block that opens the content is cut;
    one that never closes (the reply ran out of tokens while thinking) leaves no visible text."""
    stripped = text.lstrip()
    if not stripped.startswith(THINK_OPEN):
        return text, False
    end = stripped.find(THINK_CLOSE)
    if end < 0:
        return "", True
    return stripped[end + len(THINK_CLOSE) :].lstrip("\n"), True


def _content_text(content: Any) -> str:
    """message.content is text, null, or (some servers) a list of {"type": "text", "text"} parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return _block_text(content)
    raise MalformedReply(f"message.content is {type(content).__name__}, not text")


def _arguments(raw: Any) -> Any:
    """The arguments of one tool call. JSON text is parsed; text that is not JSON is kept as text, and so is
    any JSON value that is not an object, for agent.check_arguments to refuse in words the model can read."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            return json.loads(raw) if raw.strip() else {}
        except ValueError:
            return raw
    return raw


def _usage(raw: Any) -> dict[str, Any] | None:
    """Usage under the names llm.cost reads. A missing block stays missing: the agent then charges the worst
    case of the call instead of a made-up count."""
    if not isinstance(raw, Mapping):
        return None
    details = raw.get("completion_tokens_details")
    thinking = details.get("reasoning_tokens") if isinstance(details, Mapping) else None
    return {
        "input_tokens": raw.get("prompt_tokens"),
        "output_tokens": raw.get("completion_tokens"),
        "output_tokens_details": {"thinking_tokens": thinking},
    }


def from_openai_reply(payload: Any, used_ids: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
    """One chat completion as the reply the agent reads. `used_ids` are the tool-call ids already in the
    conversation: a missing or repeated id is replaced, because a result is matched to its call by id."""
    choices = payload.get("choices") if isinstance(payload, Mapping) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise MalformedReply("the reply holds no choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, Mapping):
        raise MalformedReply("the reply's choice holds no message")
    text, cut = split_thinking(_content_text(message.get("content")))
    thought = cut or any(
        isinstance(message.get(name), str) and message[name].strip() for name in REASONING_FIELDS
    )
    blocks: list[dict[str, Any]] = [{"type": "thinking"}] if thought else []
    if text.strip():
        blocks.append({"type": "text", "text": text})
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise MalformedReply("message.tool_calls is not a list")
    seen = set(used_ids)
    for index, call in enumerate(raw_calls):
        function = call.get("function") if isinstance(call, Mapping) else None
        if not isinstance(function, Mapping):
            raise MalformedReply("a tool call holds no function")
        use_id = call.get("id")
        if not isinstance(use_id, str) or not use_id or use_id in seen:
            base = f"call_{len(seen)}_{index}"
            use_id, bump = base, 0
            while use_id in seen:
                bump += 1
                use_id = f"{base}_{bump}"
        seen.add(use_id)
        blocks.append(
            {
                "type": "tool_use",
                "id": use_id,
                "name": function.get("name"),
                "input": _arguments(function.get("arguments")),
            }
        )
    finish = choice.get("finish_reason")
    has_calls = len(raw_calls) > 0
    if has_calls and finish in ("stop", None):
        stop_reason: Any = "tool_use"  # some servers end a tool request with "stop"
    else:
        stop_reason = STOP_REASONS.get(finish, finish) if isinstance(finish, str) else None
    return {
        "id": payload.get("id"),
        "type": "message",
        "role": "assistant",
        "model": payload.get("model"),
        "content": blocks,
        "stop_reason": stop_reason,
        "usage": _usage(payload.get("usage")),
    }


class OpenAICompatChat:
    """agent.ChatClient over POST {base_url}/chat/completions.

    base_url     the API root: http://localhost:8000/v1 (vLLM), http://localhost:11434/v1 (Ollama), ...
    api_key      sent as a bearer token when given; never printed (see redact)
    extra_body   fixed request fields added to every call, for example {"temperature": 0, "seed": 0} or
                 {"chat_template_kwargs": {"enable_thinking": False}}. It may not set a field this client owns
    effort_field request field that carries the effort level, or None to send none
    max_tokens_field  "max_tokens" (accepted by every server checked in the notes) or "max_completion_tokens"
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        extra_body: Mapping[str, Any] | None = None,
        effort_field: str | None = None,
        max_tokens_field: str = "max_tokens",
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        waits_s: Sequence[float] = agent.RATE_LIMIT_WAITS_S,
        connect_timeout_s: float = 10.0,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if max_tokens_field not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("max_tokens_field is 'max_tokens' or 'max_completion_tokens'")
        extra = json.loads(json.dumps(dict(extra_body or {})))  # a private, JSON-clean copy
        taken = sorted(name for name in extra if name in RESERVED_FIELDS or name == effort_field)
        if taken:
            raise ValueError(f"extra_body may not set {', '.join(taken)}")
        self.base_url = base_url.rstrip("/")
        self.extra_body: dict[str, Any] = extra
        self.effort_field = effort_field
        self.max_tokens_field = max_tokens_field
        self._key = api_key if isinstance(api_key, str) and api_key else None
        headers = {"accept": "application/json"}
        if self._key:
            headers["authorization"] = f"Bearer {self._key}"
        self._http = httpx.Client(base_url=self.base_url + "/", headers=headers, transport=transport)
        self._clock = clock
        self._sleep = sleep
        self._waits_s = tuple(waits_s)
        self._connect_timeout_s = connect_timeout_s

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OpenAICompatChat:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def redact(self, text: str) -> str:
        return text.replace(self._key, "[redacted]") if self._key else text

    def describe(self) -> dict[str, Any]:
        """What a run should write into its manifest about this client. Holds no secret."""
        return {
            "client": "openai_compat",
            "base_url": self.base_url,
            "extra_body": self.extra_body,
            "effort_field": self.effort_field,
            "max_tokens_field": self.max_tokens_field,
            "authenticated": self._key is not None,
        }

    def body(
        self,
        *,
        model: str,
        max_tokens: int,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        tool_choice: Mapping[str, str] | None,
        effort: str,
    ) -> dict[str, Any]:
        """The JSON of one request."""
        body: dict[str, Any] = {
            "model": model,
            self.max_tokens_field: max_tokens,
            "messages": to_openai_messages(messages),
            "stream": False,
            **self.extra_body,
        }
        if tools:
            body["tools"] = to_openai_tools(tools)
            if tool_choice is not None:
                body["tool_choice"] = to_openai_tool_choice(tool_choice)
        if self.effort_field:
            body[self.effort_field] = effort
        return body

    def _once(
        self,
        body: dict[str, Any],
        used_ids: set[str],
        deadline: float,
    ) -> tuple[dict[str, Any] | None, tuple[str, str, bool] | None, int | None]:
        """(reply, failure, HTTP status) of one attempt. failure is (message, kind, may it be billed)."""
        left = deadline - self._clock()
        if left <= 0:
            return None, ("the time limit passed before the request was sent", "TimeoutError", False), None
        reply = None
        failure: tuple[str, str, bool] | None = None
        status: int | None = None
        try:
            timeout = httpx.Timeout(left, connect=min(self._connect_timeout_s, left))
            response = self._http.post(PATH, json=body, timeout=timeout)
            status = response.status_code
            if status >= 400:
                detail = agent.bound_text(self.redact(response.text.strip()), ERROR_BODY_CHARS)
                failure = (
                    f"HTTP {status} from the model server: {detail}",
                    "HTTPStatusError",
                    status not in agent.NOT_BILLED_STATUS,
                )
            else:
                reply = from_openai_reply(response.json(), used_ids)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            # Nothing was sent, so nothing can be billed.
            failure = (self.redact(f"{type(exc).__name__}: {exc}"), "ConnectError", False)
        except httpx.TimeoutException as exc:
            failure = (self.redact(f"{type(exc).__name__}: {exc}"), "TimeoutError", True)
        except httpx.HTTPError as exc:
            failure = (self.redact(f"{type(exc).__name__}: {exc}"), type(exc).__name__, True)
        except ValueError as exc:  # not JSON, or not a chat completion
            failure = (self.redact(f"malformed reply: {exc}"), "MalformedReply", True)
        return reply, failure, status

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
    ) -> dict[str, Any]:
        deadline = self._clock() + timeout_s
        body: dict[str, Any] = {}
        failure: tuple[str, str, bool] | None = None
        try:
            body = self.body(
                model=model,
                max_tokens=max_tokens,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                effort=effort,
            )
        except (KeyError, TypeError, ValueError) as exc:
            # A conversation this format cannot carry. Nothing was sent, so nothing can be billed.
            failure = (f"the request could not be built: {type(exc).__name__}: {exc}", "BadRequest", False)
        used = _used_ids(messages) if failure is None else set()
        for wait in (*self._waits_s, None) if failure is None else ():
            reply, failure, status = self._once(body, used, deadline)
            if failure is None:
                assert reply is not None
                return reply
            if status != 429 or wait is None or self._clock() + wait >= deadline:
                break
            self._sleep(wait)
        # Raised outside the except blocks, as in agent.AnthropicChat: no transport exception (which holds the
        # request, and the request holds the authorization header) is chained to the error that travels on.
        assert failure is not None
        raise agent.ChatError(*failure)
