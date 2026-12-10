"""An LLM that decides ENGINE or TEMPLATE_COMPLETED for one chain, over `foldtool.FoldTool` (PROTOCOL.md, part 3).

LangGraph, one run per chain: fold -> assess -> decide -> explain -> check -> finalize. The decide step sees only
the tool's numbers named in words (never a TM-score, a label or the router's output); the model never writes a
structure. Prompts are module constants; PROMPTS_SHA256 is written into every output row. Decoding is greedy.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from . import foldtool as ftool
from .openai_compat import OpenAICompatChat, split_thinking
from .tools import ToolError

ENGINE = "ENGINE"
TEMPLATE = "TEMPLATE_COMPLETED"
DECISIONS = (ENGINE, TEMPLATE)
VARIANTS = ("DIRECT", "REASON")
DECIDE_TOKENS = {
    "DIRECT": 16,
    "REASON": 260,
}  # 120 words of reasoning are about 170 tokens; the margin is for the decision
EXPLAIN_TOKENS = 160  # 80 words are about 110 tokens
MAX_EXPLAIN_ATTEMPTS = 2  # one retry after a failed check

DEFINITIONS = (
    "You choose which structure to report for one protein chain. The two choices are:\n"
    "ENGINE: the structure predicted from the sequence alone by ESMFold.\n"
    "TEMPLATE_COMPLETED: the same prediction, where the residues aligned to a known homologous structure (a template) take "
    "that template's coordinates and the other residues keep the prediction.\n\n"
)
DATA_HEADER = (
    "Data for this chain:\n"
    "- mean pLDDT of the ESMFold model (0 to 100): {mean_plddt}\n"
    "- chain length (residues): {length}\n"
    "- identity of the best template (a fraction): {identity}\n"
    "- query coverage of the template (a fraction of the chain): {coverage}\n"
    "- E-value of the template hit: {evalue}\n"
    "- share of the chain aligned to the template (a fraction): {share}\n\n"
)
DECIDE_TAIL = {
    "DIRECT": "Reply with the decision only. The first line of your reply must be exactly ENGINE or TEMPLATE_COMPLETED.",
    "REASON": (
        "First give your reasoning in at most 120 words. Then, on the last line, write exactly ENGINE or "
        "TEMPLATE_COMPLETED and nothing else."
    ),
}
EXPLAIN_PROMPT = (
    "Explain to a biologist, in at most 80 words, the structure prediction described below. Use only the values in the data, "
    "copied exactly. Do not write any other number.\n"
    "Chosen structure: {decision}\n"
    "Data (JSON): {data}\n"
)
RETRY_PROMPT = (
    "\nYour previous answer was not accepted: {reason}. Write the answer again, using only the values in the data, "
    "copied exactly.\n"
)
FALLBACK_HIT = (
    "The {choice} structure has mean pLDDT {mean_plddt} over {length} residues. The best template has identity "
    "{identity}, query coverage {coverage} and E-value {evalue}; {share} of the chain is aligned to it."
)
FALLBACK_NO_HIT = "The {choice} structure has mean pLDDT {mean_plddt} over {length} residues. No template was found in the pool."
PROMPTS_SHA256 = hashlib.sha256(
    json.dumps(
        [DEFINITIONS, DATA_HEADER, DECIDE_TAIL, EXPLAIN_PROMPT, RETRY_PROMPT, FALLBACK_HIT, FALLBACK_NO_HIT],
        sort_keys=True,
    ).encode("utf-8")
).hexdigest()
PROMPTS_SHA256_16 = PROMPTS_SHA256[:16]

NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?(?![A-Za-z_\d])")


def decide_prompt(variant: str, shown: dict[str, Any]) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"variant is one of {VARIANTS}")
    data = DATA_HEADER.format(
        mean_plddt=f"{shown['mean_plddt']:.2f}",
        length=shown["length"],
        identity=f"{shown['identity']:.3f}",
        coverage=f"{shown['query_coverage']:.3f}",
        evalue=shown["evalue"],
        share=f"{shown['share']:.3f}",
    )
    return DEFINITIONS + data + DECIDE_TAIL[variant]


def explain_prompt(
    decision: str, shown: dict[str, Any], warnings: Sequence[str], reason: str | None = None
) -> str:
    template = None
    if "identity" in shown:
        template = {
            "identity": shown["identity"],
            "query_coverage": shown["query_coverage"],
            "E_value": shown["evalue"],
            "share_of_chain_aligned": shown["share"],
            "exact_pool_match": "exact_pool_match" in warnings,
        }
    data = {
        "chain_length": shown["length"],
        "mean_plddt": shown["mean_plddt"],
        "template": template,
        "warnings": [w for w in warnings if w != "exact_pool_match"],
    }
    text = EXPLAIN_PROMPT.format(decision=decision, data=json.dumps(data, sort_keys=True))
    if reason:
        text += RETRY_PROMPT.format(reason=reason)
    return text


def parse_decision(text: str, variant: str) -> str | None:
    """DIRECT: the first non-empty line. REASON: the last non-empty line. Surrounding emphasis marks, quotes and a final full
    stop are ignored; anything else is a parse failure."""
    visible = split_thinking(text)[0]
    lines = [ln.strip().strip("*`'\"").rstrip(".").strip() for ln in visible.splitlines() if ln.strip()]
    if not lines:
        return None
    candidate = lines[0] if variant == "DIRECT" else lines[-1]
    return candidate if candidate in DECISIONS else None


def numbers_in(text: str) -> list[str]:
    return NUMBER.findall(text)


def allowed_numbers(shown: dict[str, Any]) -> list[float]:
    """The values a prose number may equal: the chain length; the mean pLDDT to two decimals or to an integer; each fraction
    to its display precision (three decimals); the E-value to its display precision (two mantissa decimals)."""
    out: set[float] = {
        float(shown["length"]),
        round(float(shown["mean_plddt"]), 2),
        float(round(float(shown["mean_plddt"]))),
    }
    if "identity" in shown:
        for key in ("identity", "query_coverage", "share"):
            out.add(round(float(shown[key]), 3))
        out.add(float(f"{shown['evalue_value']:.2e}"))
    return sorted(out)


def bad_numbers(text: str, allowed: Sequence[float]) -> list[str]:
    bad = []
    for token in numbers_in(text):
        value = float(token)
        if not any(math.isclose(value, a, rel_tol=1e-9, abs_tol=1e-12) for a in allowed):
            bad.append(token)
    return bad


def fallback_sentence(decision: str, shown: dict[str, Any]) -> str:
    choice = "engine" if decision == ENGINE else "template-completed"
    base = {"choice": choice, "mean_plddt": f"{shown['mean_plddt']:.2f}", "length": shown["length"]}
    if "identity" not in shown:
        return FALLBACK_NO_HIT.format(**base)
    return FALLBACK_HIT.format(
        **base,
        identity=f"{shown['identity']:.3f}",
        coverage=f"{shown['query_coverage']:.3f}",
        evalue=shown["evalue"],
        share=f"{shown['share']:.3f}",
    )


@dataclass(frozen=True)
class Reply:
    text: str
    output_tokens: int | None


class TextModel:
    """One method: a batch of prompts in, one reply each out. Greedy decoding."""

    name = "text"

    def generate(self, prompts: Sequence[str], max_new_tokens: int, stop_at_newline: bool) -> list[Reply]:
        raise NotImplementedError

    def generate_one(self, prompt: str, max_new_tokens: int, stop_at_newline: bool) -> Reply:
        return self.generate([prompt], max_new_tokens, stop_at_newline)[0]


class FakeText(TextModel):
    """A rule in place of a model (tests and dry runs). The rule sees the prompt and the token budget."""

    name = "fake"

    def __init__(self, rule: Callable[[str, int], str]):
        self.rule = rule

    def generate(self, prompts, max_new_tokens, stop_at_newline):
        return [Reply(text, len(text.split())) for text in (self.rule(p, max_new_tokens) for p in prompts)]


class OpenAIText(TextModel):
    """Any OpenAI-chat server through `openai_compat.OpenAICompatChat` (vLLM, Ollama, llama.cpp). Temperature 0 is set in the
    request. The stop-at-newline option is not sent (the client sends fixed fields only); DIRECT replies are parsed by their
    first line anyway."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout_s: float = 300.0):
        self.name = model
        self.timeout_s = timeout_s
        self.client = OpenAICompatChat(base_url, api_key, extra_body={"temperature": 0})

    def generate(self, prompts, max_new_tokens, stop_at_newline):
        def one(prompt: str) -> Reply:
            reply = self.client.complete(
                model=self.name,
                max_tokens=max_new_tokens,
                messages=[{"role": "user", "content": prompt}],
                tools=[],
                tool_choice=None,
                effort="",
                timeout_s=self.timeout_s,
            )
            text = "".join(block.get("text", "") for block in reply["content"] if block.get("type") == "text")
            return Reply(text, (reply.get("usage") or {}).get("output_tokens"))

        with ThreadPoolExecutor(max_workers=max(1, len(prompts))) as pool:
            return list(pool.map(one, prompts))


class LocalText(TextModel):
    """A model from a local directory through transformers, batched, bf16, greedy, left padding. Qwen3 is run with
    thinking off (enable_thinking=False in the chat template)."""

    def __init__(self, path: str | Path, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.name = Path(path).name
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16).to(device).eval()
        eos = self.model.generation_config.eos_token_id
        self._eos = set(eos if isinstance(eos, list) else [eos]) | {
            self.tok.pad_token_id,
            self.tok.eos_token_id,
        }

    def generate(self, prompts, max_new_tokens, stop_at_newline):
        texts = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for p in prompts
        ]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            self.model.device
        )
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "top_k": None,
            "pad_token_id": self.tok.pad_token_id,
        }
        if stop_at_newline:
            kwargs.update(stop_strings=["\n"], tokenizer=self.tok)
        with self._torch.inference_mode():
            out = self.model.generate(**enc, **kwargs)
        new = out[:, enc["input_ids"].shape[1] :].tolist()
        replies = []
        for row in new:
            ids = []
            for token in row:
                if token in self._eos:
                    break
                ids.append(token)
            replies.append(Reply(self.tok.decode(ids, skip_special_tokens=True), len(ids)))
        return replies


class Batcher(TextModel):
    """Several chains run their graphs in threads; their LLM calls wait here and go to the model as one batch. Calls with
    the same token budget and stop rule share a batch. A call waits at most `wait_s` for the batch to fill."""

    def __init__(self, model: TextModel, batch_size: int = 32, wait_s: float = 0.05):
        self.model, self.batch_size, self.wait_s = model, batch_size, wait_s
        self.name = model.name
        self.batches: list[int] = []
        self._cond = threading.Condition()
        self._queues: dict[tuple[int, bool], deque[list[Any]]] = {}
        self._closed = False
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._worker.join()

    def generate(self, prompts, max_new_tokens, stop_at_newline):
        return [self.generate_one(p, max_new_tokens, stop_at_newline) for p in prompts]

    def generate_one(self, prompt, max_new_tokens, stop_at_newline):
        job: list[Any] = [prompt, threading.Event(), None, None]  # prompt, done, reply, error
        key = (max_new_tokens, stop_at_newline)
        with self._cond:
            self._queues.setdefault(key, deque()).append(job)
            self._cond.notify_all()
        job[1].wait()
        if job[3] is not None:
            raise job[3]
        return job[2]

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._closed and not any(self._queues.values()):
                    self._cond.wait()
                if not any(self._queues.values()):
                    return
                key = max((k for k, q in self._queues.items() if q), key=lambda k: len(self._queues[k]))
                deadline = time.monotonic() + self.wait_s
                while len(self._queues[key]) < self.batch_size and not self._closed:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    self._cond.wait(timeout=left)
                queue = self._queues[key]
                jobs = [queue.popleft() for _ in range(min(self.batch_size, len(queue)))]
                if not queue:
                    del self._queues[key]
            try:
                replies = self.model.generate([j[0] for j in jobs], key[0], key[1])
                self.batches.append(len(jobs))
                for job, reply in zip(jobs, replies, strict=True):
                    job[2] = reply
            except BaseException as exc:  # every waiting chain sees the failure
                for job in jobs:
                    job[3] = exc
            for job in jobs:
                job[1].set()


class State(TypedDict, total=False):
    sequence: str
    variant: str
    refused: str | None
    fold: dict[str, Any] | None
    shown: dict[str, Any]
    allowed: list[float]
    warnings: list[str]
    has_template: bool
    decision: str
    parse_ok: bool
    decide_raw: str
    decide_tokens: int | None
    decide_called: bool
    explain_text: str
    explain_tokens: int | None
    explain_attempts: int
    explain_failures: int
    explain_bad: list[str]
    explain_reason: str | None
    explain_error: bool
    explain_status: str | None
    error: dict[str, str] | None
    final: dict[str, Any] | None


class FoldAgent:
    """The compiled graph over one FoldTool and one TextModel (a Batcher when chains run in threads)."""

    def __init__(self, tool: ftool.FoldTool, llm: TextModel, variant: str):
        if variant not in VARIANTS:
            raise ValueError(f"variant is one of {VARIANTS}")
        self.tool, self.llm, self.variant = tool, llm, variant
        self.graph = self._build()

    def _fold(self, state: State) -> dict[str, Any]:
        try:
            result = self.tool.fold_sequence(state["sequence"], templates=True)
        except ToolError as error:
            return {
                "refused": error.code,
                "fold": None,
                "error": {"where": "fold", "type": "ToolError", "message": str(error)},
            }
        return {"refused": None, "fold": json.loads(result.model_dump_json())}

    def _assess(self, state: State) -> dict[str, Any]:
        fold = state["fold"]
        assert fold is not None
        tpl = fold["template"]
        length = int(fold["length"])
        mean = float(fold["mean_plddt"])
        shown: dict[str, Any] = {"length": length, "mean_plddt": round(mean, 2)}
        warnings: list[str] = []
        if tpl is None:
            warnings.append("no_relative")
        else:
            evalue = float(tpl["evalue"])
            shown.update(
                {
                    "identity": round(float(tpl["identity"]), 3),
                    "query_coverage": round(float(tpl["query_coverage"]), 3),
                    "evalue": f"{evalue:.2e}",
                    "evalue_value": evalue,
                    "share": round(float(fold["router"]["features"]["resolved_share"]), 3),
                }
            )
            if tpl["exact_pool_match"]:
                warnings.append("exact_pool_match")
        if mean < ftool.PLDDT_LOW:
            warnings.append("low_plddt")
        if not ftool.CALIBRATED_MIN <= length <= ftool.CALIBRATED_MAX:
            warnings.append("length_outside_calibrated_range")
        return {
            "shown": shown,
            "allowed": allowed_numbers(shown),
            "warnings": warnings,
            "has_template": tpl is not None,
        }

    def _decide(self, state: State) -> dict[str, Any]:
        if not state["has_template"]:
            return {
                "decision": ENGINE,
                "parse_ok": True,
                "decide_raw": "",
                "decide_tokens": 0,
                "decide_called": False,
            }
        try:
            reply = self.llm.generate_one(
                decide_prompt(self.variant, state["shown"]),
                DECIDE_TOKENS[self.variant],
                self.variant == "DIRECT",
            )
        except Exception as exc:
            return {
                "decision": ENGINE,
                "parse_ok": False,
                "decide_raw": "",
                "decide_tokens": None,
                "decide_called": True,
                "error": {"where": "decide", "type": type(exc).__name__, "message": str(exc)[:300]},
            }
        choice = parse_decision(reply.text, self.variant)
        return {
            "decision": choice or ENGINE,
            "parse_ok": choice is not None,
            "decide_raw": reply.text,
            "decide_tokens": reply.output_tokens,
            "decide_called": True,
        }

    def _explain(self, state: State) -> dict[str, Any]:
        attempts = state.get("explain_attempts", 0) + 1
        reason = state.get("explain_reason") if attempts > 1 else None
        prompt = explain_prompt(state["decision"], state["shown"], state["warnings"], reason)
        try:
            reply = self.llm.generate_one(prompt, EXPLAIN_TOKENS, False)
        except Exception as exc:
            return {
                "explain_attempts": attempts,
                "explain_text": "",
                "explain_tokens": None,
                "explain_error": True,
                "error": {"where": "explain", "type": type(exc).__name__, "message": str(exc)[:300]},
            }
        return {
            "explain_attempts": attempts,
            "explain_text": split_thinking(reply.text)[0].strip(),
            "explain_tokens": reply.output_tokens,
            "explain_error": False,
        }

    def _check(self, state: State) -> dict[str, Any]:
        attempts = state["explain_attempts"]
        failures = state.get("explain_failures", 0)
        if state.get("explain_error"):
            return {
                "explain_text": fallback_sentence(state["decision"], state["shown"]),
                "explain_status": "fallback",
                "explain_failures": failures,
            }
        if not state["explain_text"]:
            reason, bad = "it was empty", []
        else:
            bad = bad_numbers(state["explain_text"], state["allowed"])
            reason = f"it wrote the number(s) {', '.join(bad)}, which are not in the data" if bad else None
        if reason is None:
            return {"explain_status": "ok" if attempts == 1 else "retried_ok", "explain_bad": []}
        failures += 1
        if attempts < MAX_EXPLAIN_ATTEMPTS:
            return {"explain_failures": failures, "explain_bad": bad, "explain_reason": reason}
        return {
            "explain_text": fallback_sentence(state["decision"], state["shown"]),
            "explain_status": "fallback",
            "explain_failures": failures,
            "explain_bad": bad,
        }

    def _finalize(self, state: State) -> dict[str, Any]:
        refused = state.get("refused")
        fold = state.get("fold")
        final = {
            "refused": refused,
            "has_template": bool(state.get("has_template", False)),
            "decision": None if refused else state.get("decision", ENGINE),
            "parse_ok": state.get("parse_ok"),
            "decide_called": state.get("decide_called", False),
            "decide_raw": state.get("decide_raw", ""),
            "decide_tokens": state.get("decide_tokens"),
            "explain_text": state.get("explain_text", ""),
            "explain_status": state.get("explain_status") or "not_run",
            "explain_failures": state.get("explain_failures", 0),
            "explain_bad": state.get("explain_bad", []),
            "explain_tokens": state.get("explain_tokens"),
            "shown": {k: v for k, v in state.get("shown", {}).items() if k != "evalue_value"},
            "allowed_numbers": state.get("allowed", []),
            "warnings": state.get("warnings", []),
            "tool_source": None if fold is None else fold["source"],
            "cache_key": None if fold is None else fold["cache_key"],
            "error": state.get("error"),
        }
        return {"final": final}

    def _build(self) -> Any:
        graph = StateGraph(State)
        for name, body in (
            ("fold", self._fold),
            ("assess", self._assess),
            ("decide", self._decide),
            ("explain", self._explain),
            ("check", self._check),
            ("finalize", self._finalize),
        ):
            graph.add_node(name, body)
        graph.add_edge(START, "fold")
        graph.add_conditional_edges(
            "fold",
            lambda s: "finalize" if s.get("refused") else "assess",
            {"assess": "assess", "finalize": "finalize"},
        )
        graph.add_edge("assess", "decide")
        graph.add_edge("decide", "explain")
        graph.add_edge("explain", "check")
        graph.add_conditional_edges(
            "check",
            lambda s: "finalize" if s.get("explain_status") else "explain",
            {"finalize": "finalize", "explain": "explain"},
        )
        graph.add_edge("finalize", END)
        return graph.compile()

    def run(self, sequence: str) -> dict[str, Any]:
        state = self.graph.invoke(
            {"sequence": sequence, "variant": self.variant, "explain_attempts": 0, "explain_failures": 0}
        )
        return state["final"]
