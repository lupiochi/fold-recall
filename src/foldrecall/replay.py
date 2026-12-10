"""Replay of a recorded agent episode, so the whole stack runs with no API key and no credit.

`ReplayChat` is an `agent.ChatClient` that returns the replies recorded in a real run (`demo/episode.json`);
the rest is real. It refuses to answer when the situation differs from the recording (prompt, number of turns,
tool results), so a replay cannot silently prove nothing."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

FORMAT = "foldrecall-episode/1"


class ReplayMismatch(RuntimeError):
    """The request differs from the recorded one; the recording cannot answer it."""


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def load_episode(path: str | Path) -> dict[str, Any]:
    episode = json.loads(Path(path).read_text(encoding="utf-8"))
    if episode.get("format") != FORMAT or not episode.get("replies"):
        raise ValueError(f"{path} is not a {FORMAT} file")
    return episode


class ReplayChat:
    """Returns the recorded replies of one episode, in order, after checking the request against it.

    One instance serves one episode. `reset()` rewinds it so the same recording can answer another request
    (the service demo does this before every /judge call).
    """

    def __init__(self, episode: dict[str, Any]):
        self.episode = episode
        self.turn = 0

    def reset(self) -> None:
        self.turn = 0

    def redact(self, text: str) -> str:  # same interface as AnthropicChat
        return text

    def _check(self, model: str, messages: list[dict[str, Any]]) -> None:
        recorded = self.episode
        if model != recorded["model"]:
            raise ReplayMismatch(f"the recording is of {recorded['model']}, not {model}")
        first = messages[0]["content"]
        if not isinstance(first, str) or prompt_sha256(first) != recorded["prompt_sha256"]:
            raise ReplayMismatch(
                "the prompt differs from the recorded one (another sequence or another wording)"
            )
        if self.turn == 0:
            if len(messages) != 1:
                raise ReplayMismatch("a first call must hold only the question")
            return
        # After the first reply the conversation is: question, reply 1, tool results, ...
        if len(messages) != 2 * self.turn + 1:
            raise ReplayMismatch(
                f"expected {2 * self.turn + 1} messages at turn {self.turn + 1}, got {len(messages)}"
            )
        asked = [b for b in self.episode["replies"][self.turn - 1]["content"] if b["type"] == "tool_use"]
        results = messages[-1]["content"]
        got = [
            r.get("tool_use_id") for r in results if isinstance(r, dict) and r.get("type") == "tool_result"
        ]
        if [b["id"] for b in asked] != got:
            raise ReplayMismatch("the tool results do not answer the recorded tool calls")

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
        if self.turn >= len(self.episode["replies"]):
            raise ReplayMismatch("the recording has no further reply")
        self._check(model, messages)
        reply = copy.deepcopy(self.episode["replies"][self.turn])
        self.turn += 1
        reply.setdefault("model", model)
        reply.setdefault("id", f"replay_{self.turn}")
        return reply


class ReplayLibrary:
    """Several recorded episodes behind one ChatClient: the first message of a conversation (the question) picks
    the episode, the later turns of that conversation are answered by it. A question nobody recorded is refused.

    This is what lets one served demo answer /judge for each recorded sequence, one request after the other.
    """

    def __init__(self, episodes: list[dict[str, Any]]):
        self.by_prompt = {e["prompt_sha256"]: e for e in episodes}
        if len(self.by_prompt) != len(episodes):
            raise ValueError("two recorded episodes share a prompt")
        self.current: ReplayChat | None = None

    def redact(self, text: str) -> str:
        return text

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
        if len(messages) == 1:
            first = messages[0]["content"]
            episode = self.by_prompt.get(prompt_sha256(first)) if isinstance(first, str) else None
            if episode is None:
                raise ReplayMismatch(
                    "no recorded episode answers this question: the demo replays only the "
                    "sequences it recorded, in agent mode, with the model it recorded"
                )
            self.current = ReplayChat(episode)
        if self.current is None:
            raise ReplayMismatch("a conversation must start with its question")
        return self.current.complete(
            model=model,
            max_tokens=max_tokens,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            effort=effort,
            timeout_s=timeout_s,
        )
