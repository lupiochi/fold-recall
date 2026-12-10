"""Tests of the tool-arm agent. No test here reaches the network, reads a real key or needs a GPU.

Stand-ins: a scripted model (its replies are plain dicts validated against the real SDK Message class, so a
wrong field name fails here), tools as Python functions, a fake clock, and, where the wire format is the
point, the real SDK client on an in-memory transport and real MCP servers started as subprocesses.
"""

import importlib.util
import json
import pathlib
import sys
import textwrap

import pytest

pytest.importorskip("langgraph")
import anthropic  # noqa: E402
from anthropic.types import Message  # noqa: E402

from foldrecall import agent, llm, prompts  # noqa: E402

FAKE_KEY = "sk-ant-FAKE-0000-not-a-real-key-0000"
FABLE, OPUS, SONNET = "claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5"
SEQ = "MKVLAAGIVGLLRPDEFTWY" * 2
ITEMS = [(f"{i:012x}", SEQ[i:] + SEQ[:i]) for i in range(1, 7)]
ANSWER = 'Reasoning.\n{"p_fold": 0.8, "ss": "' + "H" * 40 + '", "contacts": [[3, 30, 0.9]]}'
SECRET = "SECRET-DRAFT p_fold 0.01"
THINK = {"type": "thinking", "thinking": SECRET, "signature": "sig-abc"}
SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "steps" / "run_agent_arm.py"
SRC = str(pathlib.Path(agent.__file__).resolve().parents[1])
SPECS = [
    {
        "name": "plm_profile",
        "description": "language-model profile of a sequence",
        "input_schema": {
            "type": "object",
            "properties": {"sequence": {"type": "string"}},
            "required": ["sequence"],
            "additionalProperties": False,
        },
    },
    {
        "name": "fold_confidence",
        "description": "structure-prediction confidence of a sequence",
        "input_schema": {
            "type": "object",
            "properties": {"sequence": {"type": "string"}},
            "required": ["sequence"],
            "additionalProperties": False,
        },
    },
]


# ---------------------------------------------------------------------------------------------- fakes


def text(value):
    return {"type": "text", "text": value}


def use(name, arguments, use_id):
    return {"type": "tool_use", "id": use_id, "name": name, "input": arguments}


def turn(*blocks, stop="end_turn", n_in=1500, n_out=800, thinking=600):
    """One scripted reply; the model name is filled in when it is served."""
    usage = {
        "input_tokens": n_in,
        "output_tokens": n_out,
        "service_tier": "standard",
        "output_tokens_details": {"thinking_tokens": thinking},
    }
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "content": list(blocks),
        "stop_reason": stop,
        "stop_sequence": None,
        "stop_details": None,
        "usage": usage,
    }


def asks(seq=SEQ, n_in=1500):
    """A reply that thinks, says a word and asks for both tools."""
    return turn(
        THINK,
        text("Let me look."),
        use("plm_profile", {"sequence": seq}, "toolu_1"),
        use("fold_confidence", {"sequence": seq}, "toolu_2"),
        stop="tool_use",
        n_in=n_in,
    )


def answers(value=ANSWER, n_in=2400):
    return turn(THINK, text(value), n_in=n_in)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class ScriptedChat:
    """Serves the scripted replies in order; an exception in the script is raised instead."""

    def __init__(self, script, clock=None, seconds=0.0):
        self.script = list(script)
        self.calls = []
        self.replies = []
        self.clock = clock
        self.seconds = seconds

    def complete(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        if self.clock is not None:
            self.clock.now += self.seconds
        if not self.script:
            raise AssertionError("the model was called more often than the script allows")
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        reply = Message.model_validate({**nxt, "model": kwargs["model"]}) if isinstance(nxt, dict) else nxt
        self.replies.append(reply)
        return reply


class Tools:
    """Two tools as functions, counting what really ran."""

    def __init__(self, size=0, readable=(ValueError,)):
        self.ran = []
        self.size = size
        self.provider = agent.InProcessTools(
            {"plm_profile": self.plm_profile, "fold_confidence": self.fold_confidence}, SPECS, readable
        )

    def plm_profile(self, sequence):
        self.ran.append(("plm_profile", sequence))
        if self.size:
            return "x" * self.size
        return {"length": len(sequence), "mean_pll": -1.91, "lowest_positions": [{"pos": 3, "logprob": -6.0}]}

    def fold_confidence(self, sequence):
        self.ran.append(("fold_confidence", sequence))
        if sequence.startswith("W"):
            raise ValueError("no precomputed result for this sequence")
        if sequence.startswith("C"):
            raise RuntimeError("internal detail 7f3a")
        return {"length": len(sequence), "mean_plddt": 61.23, "low_confidence_segments": [[20, 24, 30.0]]}


def limits(**kwargs):
    return agent.Limits(**{"per_item_cap_usd": 5.0, "max_tokens": 2000, **kwargs})


def make(script, lim=None, cap=100.0, tools=None, clock=None, seconds=0.0, **kwargs):
    tools = tools or Tools()
    clock = clock or Clock()
    chat = ScriptedChat(script, clock, seconds)
    budget = agent.Budget(cap)
    return agent.Agent(chat, tools.provider, lim or limits(), budget, clock, **kwargs), chat, tools, budget


def episode(script, seq=SEQ, model=OPUS, **kwargs):
    a, chat, tools, budget = make(script, **kwargs)
    record = a.run_item("00000000000a", seq, model, 1)
    dumped = json.dumps(record, sort_keys=True)  # every record must be writable as it is
    assert SECRET not in dumped and "sig-abc" not in dumped
    assert set(record) == set(llm._blank_record(None, None, None)) | {"trace"}
    return record, chat, tools, budget


def worst_first(model=OPUS, lim=None, seq=SEQ):
    lim = lim or limits()
    tokens = (
        agent.first_call_tokens(agent.render_agent(seq), agent.clean_specs(SPECS))
        + agent.TURN_OVERHEAD_TOKENS
    )
    return agent.worst_call_usd(model, tokens, lim.max_tokens)


# --------------------------------------------------------------------------------------------- prompt


def test_prompt_is_the_registered_prompt_with_one_sentence_changed():
    main, ours = prompts.render(SEQ), agent.render_agent(SEQ)
    assert agent.AGENT_PROMPT_VERSION == "v1"
    assert agent.MAIN_SENTENCE == (
        "Answer from your own knowledge and reasoning; no tools or databases are available."
    )
    assert agent.AGENT_SENTENCE == (
        "Answer from your own knowledge and reasoning; two tools are available and you may use them."
    )
    assert main.count(agent.MAIN_SENTENCE) == 1 and ours.count(agent.AGENT_SENTENCE) == 1
    assert agent.MAIN_SENTENCE not in ours
    before, after = main.split(agent.MAIN_SENTENCE)
    assert ours == before + agent.AGENT_SENTENCE + after  # everything else is identical, byte for byte
    differing = [(a, b) for a, b in zip(main.splitlines(), ours.splitlines(), strict=True) if a != b]
    assert len(differing) == 1
    assert ours.endswith('{"p_fold": 0.0, "ss": "...", "contacts": [[1, 20, 0.5]]}')
    lowered = agent.AGENT_SENTENCE.lower()
    assert not any(
        word in lowered for word in ("mutat", "wild", "label", "broken", "likel", "plddt", "should")
    )
    for bad in (SEQ.lower(), SEQ + " ", "", "MKV{n}"):
        with pytest.raises(ValueError):
            agent.render_agent(bad)


def test_prompt_fingerprint_follows_the_wording():
    import hashlib

    template = prompts._TEMPLATE.replace(agent.MAIN_SENTENCE, agent.AGENT_SENTENCE)
    assert agent.agent_template_sha256() == hashlib.sha256(template.encode()).hexdigest()
    assert agent.agent_template_sha256() != prompts.template_sha256("main")
    assert agent.render_agent(SEQ) == template.replace("{n}", "40").replace("{seq}", SEQ)


def test_custom_id_is_the_main_id_with_another_first_letter():
    custom_id = agent.make_agent_custom_id("00000000000a", OPUS, 1)
    assert custom_id == "a_o55_r1_00000000000a"
    assert custom_id[1:] == llm.make_custom_id("00000000000a", OPUS, 1, "main")[1:]
    assert agent.parse_agent_custom_id(custom_id) == llm.RequestKey("00000000000a", OPUS, 1, "agent")
    with pytest.raises(ValueError):
        llm.parse_custom_id(custom_id)  # llm.py does not know this arm (see the report)
    for bad in ("m_o55_r1_00000000000a", "a_zzz_r1_00000000000a", "a_o55_rX_00000000000a", None):
        with pytest.raises(ValueError):
            agent.parse_agent_custom_id(bad)
    with pytest.raises(KeyError):
        agent.make_agent_custom_id("00000000000a", "claude-opus-9", 1)
    with pytest.raises(ValueError):
        agent.make_agent_custom_id("x" * 80, OPUS, 1)


# -------------------------------------------------------------------------------------------- episodes


def test_normal_episode_with_two_tool_calls():
    record, chat, tools, budget = episode([asks(), answers()])
    assert len(chat.calls) == 2 and tools.ran == [("plm_profile", SEQ), ("fold_confidence", SEQ)]
    first, second = chat.calls
    assert first["messages"] == [{"role": "user", "content": agent.render_agent(SEQ)}]
    assert (first["model"], first["max_tokens"], first["effort"], first["tool_choice"]) == (
        OPUS,
        2000,
        "high",
        None,
    )
    assert first["tools"] == agent.clean_specs(SPECS) and first["tools"] is second["tools"]
    assert set(first) == {"model", "max_tokens", "messages", "tools", "tool_choice", "effort", "timeout_s"}
    assert len(second["messages"]) == 3 and second["messages"][0] == first["messages"][0]
    results = second["messages"][2]
    assert results["role"] == "user" and [r["tool_use_id"] for r in results["content"]] == [
        "toolu_1",
        "toolu_2",
    ]
    assert all(
        set(r) == {"type", "tool_use_id", "content"} and r["type"] == "tool_result"
        for r in results["content"]
    )
    assert json.loads(results["content"][0]["content"])["mean_pll"] == -1.91
    assert json.loads(results["content"][1]["content"])["mean_plddt"] == 61.23

    assert record["custom_id"] == "a_o55_r1_00000000000a" and record["kind"] == "agent"
    assert (record["item_id"], record["model"], record["replicate"]) == ("00000000000a", OPUS, 1)
    assert record["result_type"] == "succeeded" and record["stop_reason"] == "end_turn"
    assert record["text"] == ANSWER and record["content_types"] == ["thinking", "text"]
    assert not record["refused"] and not record["truncated"] and record["problems"] == []
    assert record["usage"]["input_tokens"] == 3900 and record["usage"]["output_tokens"] == 1600
    assert record["thinking_tokens"] == 1200
    cost = (1500 * 4 + 800 * 20 + 2400 * 4 + 800 * 20) / 1e6
    assert record["cost_usd"] == pytest.approx(cost) and budget.spent_usd == pytest.approx(cost)
    trace = record["trace"]
    assert (trace["stop"], trace["turns"], trace["n_tool_calls"]) == ("final", 2, 2)
    assert trace["spent_usd"] == pytest.approx(cost) and trace["spent_upper_usd"] == pytest.approx(cost)
    assert trace["agent_prompt_version"] == "v1" and trace["prompt_sha256"] == agent.agent_template_sha256()
    assert trace["tools"] == ["fold_confidence", "plm_profile"] and trace["own_sequence_only"] is True
    assert [(c["name"], c["arguments"], c["status"], c["is_error"]) for c in trace["tool_calls"]] == [
        ("plm_profile", {"sequence": SEQ}, "ok", False),
        ("fold_confidence", {"sequence": SEQ}, "ok", False),
    ]
    assert trace["tool_calls"][0]["result"] == results["content"][0]["content"]
    assert [t["stop_reason"] for t in trace["turn_log"]] == ["tool_use", "end_turn"]
    assert trace["turn_log"][0]["text"] == "Let me look." and trace["turn_log"][0]["n_tool_use"] == 2
    assert trace["final_parse"]["ok"] and trace["final_parse"]["p_fold"] == 0.8
    assert prompts.parse(record["text"], len(SEQ)).ok  # the main arm's parser reads it unchanged


def test_replies_go_back_exactly_as_received_thinking_included():
    record, chat, _, _ = episode([asks(), asks(), answers()], lim=limits(max_turns=4))
    assert record["trace"]["turns"] == 3
    last = chat.calls[2]["messages"]
    assert [m["role"] for m in last] == ["user", "assistant", "user", "assistant", "user"]
    for position, reply in ((1, chat.replies[0]), (3, chat.replies[1])):
        assert last[position]["content"] is reply.content  # the SDK's own list, not a copy
        block = last[position]["content"][0]
        assert (block.type, block.thinking, block.signature) == ("thinking", SECRET, "sig-abc")
    # Append-only: what the second call saw is a prefix of what the third call saw, object for object.
    earlier = chat.calls[1]["messages"]
    assert all(a is b for a, b in zip(earlier, last[: len(earlier)], strict=True))
    assert chat.calls[0]["tools"] is chat.calls[2]["tools"]


def test_cost_of_every_turn_stays_under_its_worst_case_bound():
    record, _, _, _ = episode([asks(), answers()])
    for entry in record["trace"]["turn_log"]:
        assert 0 < entry["cost_usd"] <= entry["worst_case_usd"]
    assert record["trace"]["turn_log"][0]["worst_case_usd"] == pytest.approx(worst_first())
    # A reply that reports more input than the bound allowed for is flagged, never passed over.
    record, _, _, _ = episode([turn(THINK, text(ANSWER), n_in=90000)])
    assert any("above its worst-case bound" in problem for problem in record["problems"])


def test_last_permitted_turn_closes_the_tools_without_changing_the_tool_list():
    record, chat, _, _ = episode([asks(), answers()], lim=limits(max_turns=2))
    assert [call["tool_choice"] for call in chat.calls] == [None, {"type": "none"}]
    assert chat.calls[1]["tools"] is chat.calls[0]["tools"] and len(chat.calls[1]["tools"]) == 2
    assert record["trace"]["stop"] == "final" and record["text"] == ANSWER
    assert [t["tool_choice"] for t in record["trace"]["turn_log"]] == ["auto", "none"]


def test_max_turns_stops_a_model_that_keeps_asking():
    lim = limits(max_turns=3, close_tools_at_limits=False)
    record, chat, tools, _ = episode([asks(), asks(), asks(), answers()], lim=lim)
    assert len(chat.calls) == 3 and len(chat.script) == 1  # the fourth call was never made
    trace = record["trace"]
    assert (trace["stop"], trace["turns"], trace["n_tool_calls"]) == ("max_turns", 3, 6)
    assert (
        record["result_type"] == "succeeded" and record["text"] == "" and record["stop_reason"] == "tool_use"
    )
    assert "stopped by max_turns before a final answer" in record["problems"]
    assert trace["final_parse"] == {
        "answered": False,
        "ok": False,
        "p_ok": False,
        "ss_ok": False,
        "contacts_ok": False,
        "p_fold": None,
        "n_contacts": 0,
        "problems": [],
    }
    assert trace["turn_log"][0]["text"] == "Let me look."  # the interim remark is kept, but not as the answer


def test_max_tool_calls_refuses_the_extra_call_and_then_closes_the_tools():
    three = turn(
        THINK,
        use("plm_profile", {"sequence": SEQ}, "toolu_1"),
        use("fold_confidence", {"sequence": SEQ}, "toolu_2"),
        use("plm_profile", {"sequence": SEQ}, "toolu_3"),
        stop="tool_use",
    )
    record, chat, tools, _ = episode([three, answers()], lim=limits(max_tool_calls=2))
    assert len(tools.ran) == 2
    sent = chat.calls[1]["messages"][2]["content"]
    assert [r.get("is_error", False) for r in sent] == [False, False, True]
    assert "limit of 2 tool calls" in sent[2]["content"] and sent[2]["tool_use_id"] == "toolu_3"
    assert chat.calls[1]["tool_choice"] == {"type": "none"}
    assert record["trace"]["tool_calls"][2]["status"] == "limit" and record["trace"]["n_tool_calls"] == 3
    assert record["trace"]["stop"] == "final"


def test_per_item_budget_stops_before_a_call_that_could_exceed_it():
    cap = worst_first() + 0.005  # pays for the first call, not for a second after its bill
    record, chat, tools, budget = episode([asks(), answers()], lim=limits(per_item_cap_usd=cap))
    trace = record["trace"]
    assert len(chat.calls) == 1 and (trace["stop"], trace["turns"]) == ("budget_exhausted", 1)
    assert len(tools.ran) == 2  # the tools ran; it is the next model call that was refused
    assert record["cost_usd"] == pytest.approx(0.022) and trace["spent_upper_usd"] <= cap
    assert record["result_type"] == "succeeded" and record["text"] == ""
    assert "stopped by budget_exhausted before a final answer" in record["problems"]
    assert budget.spent_usd == pytest.approx(0.022)


def test_per_item_cap_below_one_call_sends_nothing():
    record, chat, _, budget = episode([answers()], lim=limits(per_item_cap_usd=worst_first() - 0.0001))
    assert chat.calls == [] and budget.spent_upper_usd == 0.0
    assert record["result_type"] == "canceled" and record["cost_usd"] == 0.0 and record["usage"] is None
    assert (record["trace"]["stop"], record["trace"]["turns"]) == ("budget_exhausted", 0)
    record, chat, _, _ = episode([answers()], lim=limits(per_item_cap_usd=worst_first()))
    assert len(chat.calls) == 1 and record["trace"]["stop"] == "final"  # exactly at the cap is allowed


def test_worst_case_price_uses_the_model_price_and_max_tokens():
    assert agent.worst_call_usd(OPUS, 1000, 16000) == pytest.approx((1000 * 4 * 2.0 + 16000 * 20) / 1e6)
    assert agent.worst_call_usd(FABLE, 1000, 16000) == pytest.approx((1000 * 8 * 2.0 + 16000 * 40) / 1e6)
    assert agent.worst_call_usd(SONNET, 0, 100) == pytest.approx(100 * 10 / 1e6)
    with pytest.raises(KeyError):
        agent.worst_call_usd("claude-opus-9", 1000, 16000)
    prompt = agent.render_agent(SEQ)
    assert agent.first_call_tokens(prompt, SPECS) >= len(prompt.encode()) + len(json.dumps(SPECS).encode())
    lim = limits(max_turns=3)
    assert agent.nominal_item_usd(OPUS, prompt, SPECS, lim) > 3 * agent.worst_call_usd(
        OPUS, 0, lim.max_tokens
    )


def test_unknown_model_is_refused_before_anything_is_sent():
    a, chat, _, _ = make([answers()])
    with pytest.raises(KeyError):
        a.run_item("00000000000a", SEQ, "claude-opus-9", 1)
    assert chat.calls == []


def test_tool_errors_and_bad_arguments_go_back_to_the_model():
    blocks = [
        use("fold_confidence", {"sequence": "W" + SEQ[1:]}, "t1"),  # the tool refuses, readably
        use("plm_profile", {}, "t2"),  # missing argument
        use("plm_profile", {"sequence": 5}, "t3"),  # wrong type
        use("plm_profile", {"sequence": SEQ, "verbose": True}, "t4"),  # argument the schema does not have
        use("blast", {"sequence": SEQ}, "t5"),  # no such tool
        use("fold_confidence", {"sequence": "C" + SEQ[1:]}, "t6"),  # the tool crashes
        use("plm_profile", {"sequence": SEQ}, "t7"),  # fine
    ]
    lim = limits(max_tool_calls=10)
    record, chat, tools, _ = episode(
        [turn(THINK, *blocks, stop="tool_use"), answers()], lim=lim, own_sequence_only=False
    )
    sent = chat.calls[1]["messages"][2]["content"]
    assert [r["tool_use_id"] for r in sent] == ["t1", "t2", "t3", "t4", "t5", "t6", "t7"]
    assert [r.get("is_error", False) for r in sent] == [True, True, True, True, True, True, False]
    assert sent[0]["content"] == "no precomputed result for this sequence"
    assert "missing required argument(s): sequence" in sent[1]["content"]
    assert "'sequence' must be of type string" in sent[2]["content"]
    assert "unknown argument(s): verbose" in sent[3]["content"]
    assert "no tool named 'blast'" in sent[4]["content"] and "plm_profile" in sent[4]["content"]
    assert sent[5]["content"] == "The tool call failed (RuntimeError)." and "7f3a" not in json.dumps(sent)
    statuses = [call["status"] for call in record["trace"]["tool_calls"]]
    assert statuses == [
        "tool_error",
        "invalid_arguments",
        "invalid_arguments",
        "invalid_arguments",
        "unknown_tool",
        "exception",
        "ok",
    ]
    assert record["trace"]["tool_calls"][5]["detail"] == "internal detail 7f3a"
    assert [name for name, _ in tools.ran] == ["fold_confidence", "fold_confidence", "plm_profile"]
    assert (
        record["result_type"] == "succeeded"
        and record["trace"]["stop"] == "final"
        and record["text"] == ANSWER
    )
    assert "1 tool call(s) failed in the harness, not in the tool" in record["problems"]


def test_arguments_that_are_not_an_object_are_refused():
    reply = Message.model_construct(
        id="msg_01",
        type="message",
        role="assistant",
        model=OPUS,
        stop_reason="tool_use",
        content=[{"type": "tool_use", "id": "t1", "name": "plm_profile", "input": "MKV"}],
        usage={"input_tokens": 1500, "output_tokens": 800},
    )
    record, chat, tools, _ = episode([reply, answers()])
    sent = chat.calls[1]["messages"][2]["content"]
    assert sent[0]["is_error"] and "must be a JSON object" in sent[0]["content"] and tools.ran == []
    assert record["trace"]["tool_calls"][0]["arguments"] == "MKV"


def test_tools_answer_only_for_the_sequence_of_the_item():
    other = SEQ[:6] + "W" + SEQ[7:]  # one residue changed, as an edited item would be
    assert other != SEQ and len(other) == len(SEQ)
    script = [
        turn(
            THINK,
            use("plm_profile", {"sequence": other}, "t1"),
            use("plm_profile", {"sequence": SEQ}, "t2"),
            stop="tool_use",
        ),
        answers(),
    ]
    record, chat, tools, _ = episode(script)
    sent = chat.calls[1]["messages"][2]["content"]
    assert sent[0] == {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": agent.OTHER_SEQUENCE,
        "is_error": True,
    }
    assert "is_error" not in sent[1] and tools.ran == [("plm_profile", SEQ)]  # the other one never ran
    assert [call["status"] for call in record["trace"]["tool_calls"]] == ["other_sequence", "ok"]
    assert record["trace"]["tool_calls"][0]["arguments"] == {"sequence": other}  # what was tried is kept
    # The refusal is one fixed text, whatever the other sequence is.
    record, chat, tools, _ = episode(
        [turn(THINK, use("fold_confidence", {"sequence": "W" * 30}, "t1"), stop="tool_use"), answers()]
    )
    assert chat.calls[1]["messages"][2]["content"][0]["content"] == agent.OTHER_SEQUENCE and tools.ran == []
    record, _, tools, _ = episode(script, own_sequence_only=False)
    assert tools.ran == [("plm_profile", other), ("plm_profile", SEQ)]
    assert record["trace"]["own_sequence_only"] is False


def test_tool_results_are_cut_once_and_then_never_changed():
    script = [
        turn(THINK, use("plm_profile", {"sequence": SEQ}, "t1"), stop="tool_use"),
        turn(THINK, use("plm_profile", {"sequence": SEQ}, "t2"), stop="tool_use", n_in=2400),
        answers(),
    ]
    record, chat, _, _ = episode(script, lim=limits(tool_result_chars=300), tools=Tools(size=50000))
    first = chat.calls[1]["messages"][2]["content"][0]["content"]
    assert first.startswith("x" * 300) and first.endswith("[truncated: 49700 more characters not shown]")
    assert len(first) < 400
    assert chat.calls[2]["messages"][2] is chat.calls[1]["messages"][2]  # the same object, untouched
    call = record["trace"]["tool_calls"][0]
    assert call["truncated"] and call["result_chars"] == 50000 and call["result"] == first
    assert len(json.dumps(record)) < 20000
    assert agent.bound_text("abc", 3) == "abc" and agent.bound_text("abcd", 3).startswith(
        "abc\n[truncated: 1 "
    )
    assert len(agent.bound_json({"sequence": "A" * 5000})) < 2100


def test_malformed_final_answer_is_recorded_not_dropped():
    record, _, _, _ = episode([asks(), answers("I think it folds, p = 0.7.")])
    assert record["result_type"] == "succeeded" and record["text"] == "I think it folds, p = 0.7."
    final = record["trace"]["final_parse"]
    assert final["answered"] and not final["ok"] and final["problems"] and record["trace"]["stop"] == "final"
    record, _, _, _ = episode([turn(THINK)])  # a reply with no text at all
    assert (
        record["result_type"] == "succeeded" and record["text"] == "" and record["trace"]["stop"] == "final"
    )
    assert record["trace"]["final_parse"]["answered"] is False


def test_refusal_and_truncation_are_kept_as_what_they_are():
    record, chat, tools, _ = episode([turn(stop="refusal", n_out=5, thinking=0)])
    assert record["refused"] and record["stop_reason"] == "refusal" and record["trace"]["stop"] == "refusal"
    assert record["result_type"] == "succeeded" and record["text"] == "" and record["cost_usd"] > 0
    assert len(chat.calls) == 1 and tools.ran == []

    cut = turn(
        THINK, text("Looking"), use("plm_profile", {"sequence": SEQ}, "t1"), stop="max_tokens", n_out=2000
    )
    record, chat, tools, _ = episode([cut, answers()])
    assert record["truncated"] and record["trace"]["stop"] == "max_tokens" and record["text"] == "Looking"
    assert tools.ran == [] and len(chat.calls) == 1  # a cut-off tool call is never executed
    assert record["trace"]["tool_calls"] == [] and record["trace"]["n_tool_calls"] == 0

    record, _, _, _ = episode([asks(), turn(THINK, text(ANSWER[:30]), stop="max_tokens", n_in=2400)])
    assert record["truncated"] and record["text"] == ANSWER[:30] and not record["trace"]["final_parse"]["ok"]

    record, _, _, _ = episode([turn(THINK, stop="tool_use")])  # says tool_use, asks for nothing
    assert record["result_type"] == "errored" and record["error_type"] == "ProtocolError"


def test_wall_clock_limit_stops_the_episode():
    clock = Clock()
    lim = limits(timeout_s=100.0)
    record, chat, tools, _ = episode([asks(), answers()], lim=lim, clock=clock, seconds=150.0)
    assert chat.calls[0]["timeout_s"] == 100.0
    assert len(chat.calls) == 1 and tools.ran == []  # the limit had passed before the tools ran
    sent = [call["status"] for call in record["trace"]["tool_calls"]]
    assert sent == ["timeout", "timeout"] and record["trace"]["stop"] == "timeout"
    assert "stopped by timeout before a final answer" in record["problems"] and record["text"] == ""
    assert record["trace"]["seconds"] == 150.0

    clock = Clock()
    record, chat, _, _ = episode([asks(), answers()], lim=lim, clock=clock, seconds=30.0)
    assert [call["timeout_s"] for call in chat.calls] == [100.0, 70.0] and record["trace"]["stop"] == "final"


# ---------------------------------------------------------------------------------------------- errors


def test_failed_model_call_is_an_error_row_and_is_charged_at_the_worst_case():
    lost = agent.ChatError(f"APITimeoutError: timed out with {FAKE_KEY}", "APITimeoutError", True)
    record, chat, _, budget = episode([asks(), lost])
    assert record["result_type"] == "errored" and record["error_type"] == "APITimeoutError"
    assert record["trace"]["stop"] == "error" and record["trace"]["error"]["where"] == "model"
    assert record["trace"]["turns"] == 2 and record["text"] == ""
    second_worst = record["trace"]["turn_log"][1]["worst_case_charged_usd"]
    assert second_worst > 0.04 and record["cost_usd"] == pytest.approx(0.022)
    assert record["trace"]["spent_upper_usd"] == pytest.approx(0.022 + second_worst)
    assert budget.spent_upper_usd == pytest.approx(
        0.022 + second_worst
    ) and budget.spent_usd == pytest.approx(0.022)

    refused = agent.ChatError("BadRequestError: bad", "BadRequestError", False)
    record, _, _, budget = episode([refused])
    assert record["result_type"] == "errored" and record["error_type"] == "BadRequestError"
    assert budget.spent_upper_usd == 0.0 and record["trace"]["turn_log"][0]["worst_case_charged_usd"] == 0.0

    record, _, _, budget = episode([RuntimeError("anything else")])  # unknown failures count as billed
    assert record["error_type"] == "RuntimeError" and budget.spent_upper_usd == pytest.approx(worst_first())

    record, _, _, _ = episode([Message.model_construct(id="m", content=None, stop_reason="end_turn")])
    assert record["result_type"] == "errored" and "no content list" in record["error_message"]


def test_exception_inside_a_node_or_the_graph_becomes_a_row(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("a bug in the node")

    a, chat, _, _ = make([asks(), answers()])
    monkeypatch.setattr(agent, "check_arguments", boom)
    record = a.run_item("00000000000a", SEQ, OPUS, 1)
    assert record["result_type"] == "errored" and record["error_message"] == "a bug in the node"
    assert record["trace"]["error"] == {
        "where": "tools",
        "type": "RuntimeError",
        "message": "a bug in the node",
    }
    assert record["cost_usd"] == pytest.approx(0.022) and record["trace"]["turns"] == 1
    monkeypatch.undo()

    class Broken:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("the graph itself failed")

    a, chat, _, _ = make([answers()])
    a.graph = Broken()
    record = a.run_item("00000000000a", SEQ, OPUS, 1)
    assert record["result_type"] == "errored" and record["trace"]["error"]["where"] == "graph"
    assert record["trace"]["turns"] == 0 and json.dumps(record)

    a, chat, _, _ = make([answers()])
    record = a.run_item("00000000000a", SEQ.lower(), OPUS, 1)  # a sequence the prompt refuses
    assert record["result_type"] == "errored" and chat.calls == []


def test_limits_and_budget_refuse_nonsense():
    for bad in (
        {"max_turns": 0},
        {"max_tool_calls": -1},
        {"max_tokens": 1.5},
        {"per_item_cap_usd": 0},
        {"per_item_cap_usd": float("inf")},
        {"timeout_s": float("nan")},
        {"effort": "extreme"},
        {"tool_result_chars": True},
    ):
        with pytest.raises(ValueError):
            limits(**bad)
    for bad in (0, -1, float("inf"), float("nan"), True, "5"):
        with pytest.raises(ValueError):
            agent.Budget(bad)
    with pytest.raises(ValueError):
        agent.Budget(1.0, -0.5)
    one_tool = agent.InProcessTools({"plm_profile": len}, SPECS[:1])
    with pytest.raises(ValueError, match="two tools"):
        agent.Agent(ScriptedChat([]), one_tool, limits(), agent.Budget(1.0))
    with pytest.raises(ValueError):
        agent.clean_specs([SPECS[0], SPECS[0]])
    with pytest.raises(ValueError):
        agent.clean_specs([{"name": "x"}])


# ------------------------------------------------------------------------------------- runs and files


def work(items=ITEMS[:3], models=(OPUS,)):
    return [(item_id, seq, model, 1) for item_id, seq in items for model in models]


def run(script, out, cap, items=ITEMS[:3], models=(OPUS,), lim=None, **kwargs):
    chat = ScriptedChat(script)
    tools = Tools()
    summary = agent.run_arm(
        chat, tools.provider, lim or limits(), work(items, models), out, cap, clock=Clock(), **kwargs
    )
    return summary, chat


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_global_budget_stops_the_run_and_a_later_run_resumes(tmp_path):
    out = tmp_path / "arm_t.jsonl"
    cap = worst_first() + 0.03  # two one-call episodes at $0.022 fit, a third might not
    summary, chat = run([answers(n_in=1500)] * 3, out, cap)
    assert len(chat.calls) == 2 and summary["stopped"] == "global_budget_exhausted"
    assert (summary["written"], summary["skipped"], summary["not_run"]) == (2, 0, 1)
    assert summary["spent_usd"] == pytest.approx(0.044) and summary["spent_upper_usd"] <= cap
    assert [r["item_id"] for r in lines(out)] == [ITEMS[0][0], ITEMS[1][0]]  # no line for the unpaid item

    summary, chat = run([answers(n_in=1500)] * 3, out, cap)  # same cap: nothing more
    assert chat.calls == [] and (summary["written"], summary["skipped"], summary["not_run"]) == (0, 2, 1)
    assert summary["carried_usd"] == pytest.approx(0.044) and len(lines(out)) == 2

    summary, chat = run([answers(n_in=1500)] * 3, out, 1.0)  # a higher cap continues
    assert len(chat.calls) == 1 and (summary["written"], summary["skipped"], summary["stopped"]) == (
        1,
        2,
        None,
    )
    records = lines(out)
    assert [r["item_id"] for r in records] == [item_id for item_id, _ in ITEMS[:3]]
    assert all(r["trace"]["stop"] == "final" and r["text"] == ANSWER for r in records)
    assert summary["spent_upper_usd"] == pytest.approx(0.066) and summary["stops"] == {"final": 1}

    summary, chat = run([], out, 1.0)  # finished: no call at all
    assert chat.calls == [] and summary["skipped"] == 3 and summary["written"] == 0


def test_global_budget_reached_inside_an_episode_keeps_what_was_paid_for(tmp_path):
    out = tmp_path / "arm_t.jsonl"
    summary, chat = run([asks(), answers()], out, worst_first() + 0.005)
    assert len(chat.calls) == 1 and summary["stopped"] == "global_budget_exhausted"
    assert (summary["written"], summary["not_run"]) == (1, 2)
    (record,) = lines(out)
    assert record["trace"]["stop"] == "global_budget_exhausted" and record["trace"]["turns"] == 1
    assert record["cost_usd"] == pytest.approx(0.022) and record["text"] == ""


def test_a_failed_item_does_not_stop_the_batch(tmp_path):
    out = tmp_path / "arm_t.jsonl"
    seen = []
    script = [
        agent.ChatError("OverloadedError: busy", "OverloadedError", True),
        answers("no json here"),
        asks(ITEMS[2][1]),
        answers(),
    ]
    summary, chat = run(script, out, 5.0, on_record=seen.append)
    assert summary["written"] == 3 and summary["stopped"] is None
    assert summary["stops"] == {"error": 1, "final": 2}
    records = lines(out)
    assert [r["result_type"] for r in records] == ["errored", "succeeded", "succeeded"]
    assert records[1]["text"] == "no json here" and not records[1]["trace"]["final_parse"]["ok"]
    assert records[2]["trace"]["n_tool_calls"] == 2 and [r["custom_id"] for r in seen] == [
        r["custom_id"] for r in records
    ]
    assert SECRET not in out.read_text() and "sig-abc" not in out.read_text()


def test_resume_after_a_crash_reruns_only_the_broken_line(tmp_path):
    out = tmp_path / "sub" / "arm_t.jsonl"
    run([answers(n_in=1500)] * 3, out, 5.0)
    whole = out.read_text().splitlines()
    out.write_text(whole[0] + "\n" + whole[1][:200])  # the second line was cut, the third never written
    done, carried, bad = agent.read_done(out)
    assert done == {agent.make_agent_custom_id(ITEMS[0][0], OPUS, 1)} and bad == 1
    assert carried == pytest.approx(0.022)
    summary, chat = run([answers(n_in=1500)] * 2, out, 5.0)
    assert len(chat.calls) == 2 and (summary["skipped"], summary["written"], summary["bad_lines"]) == (
        1,
        2,
        1,
    )
    good = [
        json.loads(line)
        for line in out.read_text().splitlines()
        if line.startswith('{"batch_id"') and line.endswith("}")
    ]
    assert sorted(r["item_id"] for r in good) == sorted(item_id for item_id, _ in ITEMS[:3])
    assert agent.read_done(tmp_path / "absent.jsonl") == (set(), 0.0, 0)
    with pytest.raises(ValueError, match="repeats"):
        agent.run_arm(ScriptedChat([]), Tools().provider, limits(), work() + work()[:1], out, 5.0)


def test_models_are_separate_episodes_with_their_own_prices(tmp_path):
    out = tmp_path / "arm_t.jsonl"
    summary, chat = run([answers(n_in=1500)] * 4, out, 5.0, items=ITEMS[:2], models=(OPUS, FABLE))
    assert [call["model"] for call in chat.calls] == [OPUS, FABLE, OPUS, FABLE]
    records = lines(out)
    assert [r["custom_id"][:6] for r in records] == ["a_o55_", "a_f52_", "a_o55_", "a_f52_"]
    assert records[0]["cost_usd"] == pytest.approx(0.022) and records[1]["cost_usd"] == pytest.approx(0.044)
    assert all(r["problems"] == [] and r["response_model"] == r["model"] for r in records)


def test_records_load_like_main_arm_records(tmp_path):
    pytest.importorskip("pandas")
    from foldrecall import analysis

    out = tmp_path / "arm_t.jsonl"
    cut = turn(THINK, use("plm_profile", {"sequence": SEQ}, "t1"), stop="max_tokens")
    run([asks(ITEMS[0][1]), answers(), turn(stop="refusal"), cut], out, 5.0)
    lengths = {item_id: len(seq) for item_id, seq in ITEMS}
    with pytest.raises(ValueError):
        analysis.load_responses(str(out), lengths)  # the unchanged loader rejects the 'a_' ids
    table = agent.load_agent_responses(out, lengths)
    assert list(table["item_id"]) == [item_id for item_id, _ in ITEMS[:3]]
    assert (
        set(table["kind"]) == {"agent"} and set(table["model"]) == {OPUS} and set(table["replicate"]) == {1}
    )
    assert list(table["answered"]) == [True, False, False] and list(table["ok"]) == [True, False, False]
    assert table["p_fold"][0] == 0.8 and list(table["refused"]) == [False, True, False]
    assert list(table["truncated"]) == [False, False, True]
    assert table["input_tokens"][0] == 3900 and table["cost_usd"][0] == pytest.approx(0.0476)
    totals = llm._totals(lines(out))  # the main arm's own counter reads the file
    assert totals["succeeded"] == 3 and totals["answered"] == 1 and totals["refused"] == 1
    assert totals["truncated"] == 1 and totals["cost_usd"] == pytest.approx(sum(table["cost_usd"]))


# ------------------------------------------------------------------------ the real SDK, in memory


def sse(blocks, stop_reason, n_in=10, n_out=7, model=OPUS):
    """A streamed reply as the API writes it: one start, deltas and stop per content block."""
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_live",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": n_in, "output_tokens": 1},
            },
        }
    ]
    for index, block in enumerate(blocks):
        if block["type"] == "thinking":
            start = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [
                {"type": "thinking_delta", "thinking": block["thinking"]},
                {"type": "signature_delta", "signature": block["signature"]},
            ]
        elif block["type"] == "text":
            start = {"type": "text", "text": ""}
            deltas = [{"type": "text_delta", "text": block["text"]}]
        else:
            start = {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(block["input"])}]
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events += [{"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas]
        events.append({"type": "content_block_stop", "index": index})
    events.append(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": n_out, "output_tokens_details": {"thinking_tokens": 3}},
        }
    )
    events.append({"type": "message_stop"})
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def sdk_client(responses, calls):
    """The real SDK client talking to a handler in this process. Nothing leaves the machine."""
    httpx2 = pytest.importorskip("httpx2")
    queue = list(responses)

    def handler(request):
        calls.append({"path": request.url.path, "body": json.loads(request.content)})
        nxt = queue.pop(0)
        if isinstance(nxt, int):
            kind = {429: "rate_limit_error", 400: "invalid_request_error"}.get(nxt, "api_error")
            return httpx2.Response(nxt, json={"type": "error", "error": {"type": kind, "message": "no"}})
        return httpx2.Response(200, content=nxt.encode(), headers={"content-type": "text/event-stream"})

    return anthropic.Anthropic(
        api_key=FAKE_KEY,
        base_url="https://api.anthropic.com",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )


def test_real_sdk_sends_the_main_request_shape_plus_tools_and_returns_thinking_untouched():
    calls = []
    first = sse(
        [
            {"type": "thinking", "thinking": "hmm", "signature": "sig-1"},
            text("Checking."),
            use("plm_profile", {"sequence": SEQ}, "toolu_live"),
        ],
        "tool_use",
    )
    second = sse(
        [{"type": "thinking", "thinking": "so", "signature": "sig-2"}, text(ANSWER)],
        "end_turn",
        n_in=300,
        n_out=200,
    )
    chat = agent.AnthropicChat(sdk_client([first, second], calls))
    tools = Tools()
    a = agent.Agent(chat, tools.provider, limits(), agent.Budget(5.0))
    record = a.run_item("00000000000a", SEQ, OPUS, 1)
    assert record["problems"] == [] and record["trace"]["stop"] == "final" and record["text"] == ANSWER
    assert record["usage"]["input_tokens"] == 310 and record["usage"]["output_tokens"] == 207
    assert record["cost_usd"] == pytest.approx((310 * 4 + 207 * 20) / 1e6) and record["thinking_tokens"] == 6
    assert tools.ran == [("plm_profile", SEQ)]

    assert [call["path"] for call in calls] == ["/v1/messages", "/v1/messages"]
    one, two = calls[0]["body"], calls[1]["body"]
    main = llm._message_params(OPUS, agent.render_agent(SEQ), 2000)
    assert one == {**main, "tools": agent.clean_specs(SPECS), "stream": True}  # main shape + tools + stream
    assert set(two) == set(one)  # no thinking, temperature, top_p, top_k, system or tool_choice
    assert two["tools"] == one["tools"] and two["messages"][0] == one["messages"][0]
    assistant, results = two["messages"][1], two["messages"][2]
    assert assistant["role"] == "assistant" and [b["type"] for b in assistant["content"]] == [
        "thinking",
        "text",
        "tool_use",
    ]
    assert assistant["content"][0] == {"type": "thinking", "thinking": "hmm", "signature": "sig-1"}
    assert assistant["content"][1]["text"] == "Checking."
    sent_use = assistant["content"][2]
    assert (sent_use["id"], sent_use["name"], sent_use["input"]) == (
        "toolu_live",
        "plm_profile",
        {"sequence": SEQ},
    )
    assert results == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_live",
                "content": record["trace"]["tool_calls"][0]["result"],
            }
        ],
    }
    dumped = json.dumps(record)
    assert "hmm" not in dumped and "sig-1" not in dumped and FAKE_KEY not in dumped


def test_real_sdk_closing_turn_sends_tool_choice_none_and_the_same_tools():
    calls = []
    first = sse([use("plm_profile", {"sequence": SEQ}, "toolu_live")], "tool_use")
    chat = agent.AnthropicChat(sdk_client([first, sse([text(ANSWER)], "end_turn")], calls))
    a = agent.Agent(chat, Tools().provider, limits(max_turns=2), agent.Budget(5.0))
    record = a.run_item("00000000000a", SEQ, OPUS, 1)
    assert record["trace"]["stop"] == "final"
    assert "tool_choice" not in calls[0]["body"] and calls[1]["body"]["tool_choice"] == {"type": "none"}
    assert calls[1]["body"]["tools"] == calls[0]["body"]["tools"]


def test_real_sdk_failures_are_sent_once_and_reported_without_the_key():
    for status, name, billed in ((500, "InternalServerError", True), (400, "BadRequestError", False)):
        calls = []
        client = sdk_client([status, sse([text(ANSWER)], "end_turn")], calls)
        assert client.max_retries >= 1  # the SDK default would resend a 500
        chat = agent.AnthropicChat(client, sleep=lambda seconds: None)
        with pytest.raises(agent.ChatError) as err:
            chat.complete(
                model=OPUS,
                max_tokens=100,
                messages=[{"role": "user", "content": "hi"}],
                tools=agent.clean_specs(SPECS),
                tool_choice=None,
                effort="high",
                timeout_s=30.0,
            )
        assert len(calls) == 1 and (err.value.kind, err.value.maybe_billed) == (name, billed)
        assert (
            FAKE_KEY not in str(err.value) and err.value.__context__ is None and err.value.__cause__ is None
        )
    assert chat.redact(f"x {FAKE_KEY} y") == "x [redacted] y"


def test_real_sdk_rate_limit_is_waited_out_a_bounded_number_of_times():
    args = {
        "model": OPUS,
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": agent.clean_specs(SPECS),
        "tool_choice": None,
        "effort": "high",
        "timeout_s": 600.0,
    }
    calls, slept = [], []
    chat = agent.AnthropicChat(sdk_client([429, sse([text("ok")], "end_turn")], calls), sleep=slept.append)
    assert chat.complete(**args).content[0].text == "ok" and len(calls) == 2 and slept == [30.0]

    calls, slept = [], []
    chat = agent.AnthropicChat(sdk_client([429, 429, 429, 429], calls), sleep=slept.append)
    with pytest.raises(agent.ChatError) as err:
        chat.complete(**args)
    assert len(calls) == 3 and slept == [30.0, 60.0]
    assert err.value.kind == "RateLimitError" and err.value.maybe_billed is False

    calls, slept = [], []  # no wait that would outlast the time limit
    chat = agent.AnthropicChat(sdk_client([429, 429], calls), sleep=slept.append)
    with pytest.raises(agent.ChatError):
        chat.complete(**{**args, "timeout_s": 20.0})
    assert len(calls) == 1 and slept == []


def test_time_limit_cuts_a_reply_that_is_still_streaming():
    clock = Clock()

    class SlowStream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            for _ in range(10):
                clock.now += 40.0
                yield {"type": "ping"}

        def get_final_message(self):
            raise AssertionError("the reply must not be read after the time limit")

    class Sdk:
        api_key = FAKE_KEY

        def __init__(self):
            self.messages = self
            self.options = []
            self.sent = []

        def with_options(self, **kwargs):
            self.options.append(kwargs)
            return self

        def stream(self, **params):
            self.sent.append(params)
            return SlowStream()

    sdk = Sdk()
    chat = agent.AnthropicChat(sdk, clock=clock)
    with pytest.raises(agent.ChatError) as err:
        chat.complete(
            model=OPUS,
            max_tokens=100,
            messages=[],
            tools=[],
            tool_choice={"type": "none"},
            effort="high",
            timeout_s=100.0,
        )
    assert (err.value.kind, err.value.maybe_billed) == ("TimeoutError", True)
    assert clock.now == 1120.0 and sdk.options == [{"max_retries": 0}]
    assert sdk.sent == [
        {
            "model": OPUS,
            "max_tokens": 100,
            "output_config": {"effort": "high"},
            "messages": [],
            "tools": [],
            "tool_choice": {"type": "none"},
            "timeout": 100.0,
        }
    ]


# ------------------------------------------------------------------------------------------ MCP tools


STUB_SERVER = """
import os

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

srv = MCPServer("stub")


@srv.tool(name="plm_profile", description="stub profile")
def plm_profile(sequence: str) -> dict:
    if sequence.startswith("W"):
        raise ToolError("no precomputed result for this sequence")
    return {"length": len(sequence), "pid": os.getpid()}


@srv.tool(name="fold_confidence", description="stub confidence")
def fold_confidence(sequence: str) -> dict:
    if sequence.startswith("C"):
        raise RuntimeError("internal detail 7f3a")
    return {"length": len(sequence), "mean_plddt": 61.23}


srv.run("stdio")
"""


def test_mcp_adapter_keeps_one_stdio_session_and_turns_errors_into_results(tmp_path):
    pytest.importorskip("mcp")
    script = tmp_path / "stub_server.py"
    script.write_text(textwrap.dedent(STUB_SERVER))
    with agent.McpTools.stdio(
        args=[str(script)], env={"PYTHONDONTWRITEBYTECODE": "1"}, timeout_s=60.0
    ) as tools:
        specs = agent.clean_specs(tools.list_tools())
        assert [spec["name"] for spec in specs] == ["fold_confidence", "plm_profile"]
        assert specs[1]["description"] == "stub profile"
        assert specs[1]["input_schema"]["required"] == ["sequence"]
        one = tools.call_tool("plm_profile", {"sequence": SEQ})
        two = tools.call_tool("plm_profile", {"sequence": SEQ})
        assert not one.is_error and json.loads(one.text)["length"] == 40
        assert json.loads(one.text)["pid"] == json.loads(two.text)["pid"]  # one server, kept open
        refused = tools.call_tool("plm_profile", {"sequence": "W" * 30})
        assert refused.is_error and "no precomputed result" in refused.text
        crashed = tools.call_tool("fold_confidence", {"sequence": "C" * 30})
        assert crashed.is_error and "7f3a" not in crashed.text
        assert tools.call_tool("fold_confidence", {}).is_error  # schema validation
        assert tools.call_tool("blast", {"sequence": SEQ}).is_error  # no such tool
        still = tools.call_tool("fold_confidence", {"sequence": SEQ})  # the session survived them
        assert json.loads(still.text) == {"length": 40, "mean_plddt": 61.23}
        thread = tools._thread
        assert thread is not None and thread.is_alive()
        tools.close()
        assert not thread.is_alive()
        again = tools.call_tool("plm_profile", {"sequence": SEQ})  # a closed session reopens
        assert json.loads(again.text)["pid"] != json.loads(one.text)["pid"]
    assert tools._thread is None


def test_mcp_adapter_reports_a_server_that_cannot_start(tmp_path):
    pytest.importorskip("mcp")
    script = tmp_path / "broken_server.py"
    script.write_text("raise SystemExit(2)\n")
    tools = agent.McpTools.stdio(args=[str(script)], env={}, timeout_s=20.0)
    with pytest.raises(Exception) as err:  # noqa: B017  any failure will do, but not a hang
        tools.list_tools()
    assert not isinstance(err.value, AssertionError) and tools._thread is None


def real_tools(tmp_path, monkeypatch):
    """The real tool module on the synthetic table of its own tests; skipped while it does not exist."""
    pytest.importorskip("mcp")
    pytest.importorskip("numpy")
    tools = pytest.importorskip("foldrecall.tools")
    pytest.importorskip("foldrecall.mcp_server")
    helpers = pytest.importorskip("test_tools")
    monkeypatch.delenv(tools.LIVE_ENV, raising=False)
    cache = tmp_path / "tool_cache.json"
    helpers.write_synthetic_cache(cache)
    return tools, helpers, cache


def test_real_mcp_server_over_stdio_drives_a_whole_episode(tmp_path, monkeypatch):
    tools, helpers, cache = real_tools(tmp_path, monkeypatch)
    known, uncached = helpers.KNOWN, helpers.UNCACHED
    env = {"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1", tools.CACHE_ENV: str(cache)}
    final = 'Done.\n{"p_fold": 0.6, "ss": "' + "C" * len(known) + '", "contacts": []}'
    script = [
        turn(
            THINK,
            use("plm_profile", {"sequence": known}, "t1"),
            use("fold_confidence", {"sequence": known}, "t2"),
            use("fold_confidence", {"sequence": uncached}, "t3"),
            use("plm_profile", {"sequence": known.lower()}, "t4"),
            stop="tool_use",
            n_in=3000,
        ),
        turn(THINK, text(final), n_in=5000),
    ]
    tools.configure(cache)
    try:
        want_plm = json.loads(json.dumps(tools.plm_profile(known)))
        want_fold = json.loads(json.dumps(tools.fold_confidence(known)))
    finally:
        tools.configure(None)
    with agent.McpTools.stdio(env=env, timeout_s=120.0) as provider:
        chat = ScriptedChat(script)
        a = agent.Agent(chat, provider, limits(), agent.Budget(5.0), own_sequence_only=False)
        assert [spec["name"] for spec in a.specs] == ["fold_confidence", "plm_profile"]
        by_name = {spec["name"]: spec for spec in a.specs}
        assert by_name["plm_profile"]["description"] == tools.PLM_DESCRIPTION.strip()
        assert by_name["fold_confidence"]["description"] == tools.FOLD_DESCRIPTION.strip()
        assert all(set(spec) == {"name", "description", "input_schema"} for spec in a.specs)
        record = a.run_item("00000000000a", known, OPUS, 1)
        sent = chat.calls[1]["messages"][2]["content"]
        assert json.loads(sent[0]["content"]) == want_plm and json.loads(sent[1]["content"]) == want_fold
        assert [r.get("is_error", False) for r in sent] == [False, False, True, True]
        assert "no precomputed result" in sent[2]["content"] and "invalid sequence" in sent[3]["content"]
        assert all(len(r["content"]) <= 4000 for r in sent)
        assert record["trace"]["stop"] == "final" and record["trace"]["final_parse"]["ok"]
        assert (
            record["problems"] == []
            and record["trace"]["turn_log"][0]["cost_usd"] <= record["trace"]["turn_log"][0]["worst_case_usd"]
        )

        chat = ScriptedChat([script[0], script[1]])  # the default: only the item's own sequence
        a = agent.Agent(chat, provider, limits(), agent.Budget(5.0))
        a.run_item("00000000000a", known, OPUS, 1)
        sent = chat.calls[1]["messages"][2]["content"]
        assert [r.get("is_error", False) for r in sent] == [False, False, True, True]
        assert sent[2]["content"] == sent[3]["content"] == agent.OTHER_SEQUENCE


def test_in_process_adapter_gives_what_the_real_server_gives(tmp_path, monkeypatch):
    tools, helpers, cache = real_tools(tmp_path, monkeypatch)
    from foldrecall import mcp_server

    tools.configure(cache)
    try:
        direct = agent.InProcessTools.from_module("foldrecall.tools")
        with agent.McpTools(mcp_server.build_server(), timeout_s=60.0) as served:
            assert (
                [s["name"] for s in agent.clean_specs(direct.list_tools())]
                == [s["name"] for s in agent.clean_specs(served.list_tools())]
                == ["fold_confidence", "plm_profile"]
            )
            for name in ("plm_profile", "fold_confidence"):
                a = direct.call_tool(name, {"sequence": helpers.KNOWN})
                b = served.call_tool(name, {"sequence": helpers.KNOWN})
                assert not a.is_error and not b.is_error and json.loads(a.text) == json.loads(b.text)
                a = direct.call_tool(name, {"sequence": helpers.UNCACHED})
                b = served.call_tool(name, {"sequence": helpers.UNCACHED})
                # Same refusal; the MCP layer only puts "Error executing tool <name>: " in front of it.
                assert a.is_error and b.is_error and "no precomputed result" in a.text
                assert b.text == f"Error executing tool {name}: {a.text}"
    finally:
        tools.configure(None)


# ------------------------------------------------------------------------------------------------ CLI


@pytest.fixture()
def cli():
    spec = importlib.util.spec_from_file_location("run_agent_arm", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def items_file(tmp_path, items=ITEMS, header="item_id,seq,length"):
    path = tmp_path / "items_public.csv"
    path.write_text(header + "\n" + "".join(f"{item_id},{seq},{len(seq)}\n" for item_id, seq in items))
    return path


def test_cli_dry_run_is_the_default_and_touches_neither_key_nor_api(cli, tmp_path, monkeypatch, capsys):
    def no_key(path):
        raise AssertionError("the key must not be read in a dry run")

    monkeypatch.setattr(llm, "make_client", no_key)
    out = tmp_path / "arm_t.jsonl"
    argv = [
        "--items",
        str(items_file(tmp_path)),
        "--models",
        f"{OPUS},{FABLE}",
        "--global-cap-usd",
        "3",
        "--out",
        str(out),
        "--max-items",
        "4",
        "--key-file",
        str(tmp_path / "absent"),
    ]
    assert cli.main(argv) == 0
    printed = capsys.readouterr().out
    assert "DRY RUN: nothing was sent and the key was not read" in printed and not out.exists()
    assert "items: 4; episodes: 8; already in" in printed
    assert f"{OPUS}: 4 episodes left" in printed and f"{FABLE}: 4 episodes left" in printed
    assert "worst case: $3.00 = min(room under the global cap $3.00" in printed
    assert cli.main([*argv, "--yes", "--dry-run"]) == 0 and not out.exists()  # --dry-run wins
    assert "DRY RUN" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(argv[:4] + argv[6:])  # --global-cap-usd is required
    assert cli.main([*argv, "--per-item-cap-usd", "0.05"]) == 1  # cannot pay for one call
    assert "below the worst case of a single call" in capsys.readouterr().err


def test_cli_plan_is_the_minimum_of_the_caps_and_the_full_episodes(cli):
    lim = agent.Limits(per_item_cap_usd=0.5)
    specs = agent.clean_specs(SPECS)
    todo = work(ITEMS[:3], (OPUS, FABLE))
    report = cli.plan(todo, [OPUS, FABLE], specs, lim, set(), 0.0, 100.0)
    full = agent.nominal_item_usd(FABLE, agent.render_agent(SEQ), specs, lim)
    assert full > 6 * 16000 * 40 / 1e6 and report["per_model"][FABLE]["full_episode_usd"] == pytest.approx(
        full
    )
    assert report["per_model"][FABLE]["worst_per_episode_usd"] == 0.5
    assert report["sum_usd"] == pytest.approx(6 * 0.5) and report["worst_case_usd"] == pytest.approx(3.0)
    done = {agent.make_agent_custom_id(ITEMS[0][0], OPUS, 1)}
    report = cli.plan(todo, [OPUS, FABLE], specs, lim, done, 1.2, 2.0)
    assert report["per_model"][OPUS]["episodes_left"] == 2 and report["sum_usd"] == pytest.approx(2.5)
    assert report["worst_case_usd"] == pytest.approx(0.8)  # what is left under the global cap


def test_cli_refuses_anything_but_the_public_item_file(cli, tmp_path, capsys):
    private = tmp_path / "items.csv"
    private.write_text("item_id,seq,length,label\n" + f"{ITEMS[0][0]},{SEQ},40,broken\n")
    base = ["--models", OPUS, "--global-cap-usd", "1", "--out", str(tmp_path / "o.jsonl")]
    assert cli.main(["--items", str(private), *base]) == 1
    assert "is this the private item file?" in capsys.readouterr().err
    public = str(items_file(tmp_path))
    assert cli.main(["--items", public, *base[2:], "--models", "claude-opus-9"]) == 1
    assert cli.main(["--items", public, *base, "--max-items", "0"]) == 1
    ids = tmp_path / "ids.csv"
    ids.write_text("item_id\nffffffffffff\n")
    assert cli.main(["--items", public, *base, "--only-split", str(ids)]) == 1
    assert "are not in" in capsys.readouterr().err


def test_cli_real_run_takes_the_first_items_in_file_order_and_resumes(cli, tmp_path, capsys):
    ids = tmp_path / "ids.csv"
    ids.write_text("item_id,split\n" + "".join(f"{item_id},test\n" for item_id, _ in reversed(ITEMS[1:5])))
    out = tmp_path / "arm_t.jsonl"
    argv = [
        "--items",
        str(items_file(tmp_path)),
        "--models",
        OPUS,
        "--global-cap-usd",
        "3",
        "--out",
        str(out),
        "--only-split",
        str(ids),
        "--max-items",
        "2",
        "--max-tokens",
        "2000",
        "--yes",
    ]
    chat = ScriptedChat([asks(ITEMS[1][1]), answers(), answers(n_in=1500)])
    assert cli.main(argv, chat=chat, tools=Tools().provider) == 0
    records = lines(out)
    assert [r["item_id"] for r in records] == [ITEMS[1][0], ITEMS[2][0]]  # file order, first two
    assert records[0]["trace"]["n_tool_calls"] == 2 and all(r["trace"]["stop"] == "final" for r in records)
    printed = capsys.readouterr().out
    assert "items: 2; episodes: 2; already in" in printed and '"written": 2' in printed
    assert FAKE_KEY not in printed and SECRET not in printed

    chat = ScriptedChat([])
    assert cli.main(argv, chat=chat, tools=Tools().provider) == 0 and chat.calls == []
    assert '"skipped": 2' in capsys.readouterr().out and len(lines(out)) == 2

    # The cap is for the whole file: what the two lines already cost counts, so of two more episodes only
    # one can be paid for.
    carried = sum(r["trace"]["spent_upper_usd"] for r in records)
    assert carried == pytest.approx(0.0696)
    cap = repr(round(carried + worst_first() + 0.01, 6))
    chat = ScriptedChat([answers(n_in=1500)] * 4)
    assert cli.main([*argv[:5], cap, *argv[6:11], "4", *argv[12:]], chat=chat, tools=Tools().provider) == 0
    printed = capsys.readouterr().out
    assert "STOPPED by the global cap: 1 episode(s) were not run." in printed and len(lines(out)) == 3
    assert len(chat.calls) == 1 and lines(out)[2]["item_id"] == ITEMS[3][0]


def test_cli_reports_tools_that_cannot_be_listed(cli, tmp_path, capsys):
    class NoTools:
        def list_tools(self):
            raise RuntimeError("the MCP session ended (ExceptionGroup)")

    argv = [
        "--items",
        str(items_file(tmp_path)),
        "--models",
        OPUS,
        "--global-cap-usd",
        "3",
        "--out",
        str(tmp_path / "o.jsonl"),
        "--yes",
    ]
    assert cli.main(argv, chat=ScriptedChat([]), tools=NoTools()) == 1
    assert "the tools could not be listed" in capsys.readouterr().err


# ------------------------------------------------------------------ a third tool: the retrieval demo


HOMOLOG_SPEC = {
    "name": "retrieve_homologs",
    "description": "related Swiss-Prot sequences",
    "input_schema": {
        "type": "object",
        "properties": {"sequence": {"type": "string"}, "k": {"type": "integer"}},
        "required": ["sequence"],
        "additionalProperties": False,
    },
}


def homologs_provider(ran):
    def retrieve_homologs(sequence, k=5):
        ran.append(("retrieve_homologs", sequence, k))
        return {
            "length": len(sequence),
            "max_identity": 0.9,
            "n_rows": 1,
            "rows": [{"accession": "P03036", "identity_pct": 50.8}],
        }

    return agent.InProcessTools({"retrieve_homologs": retrieve_homologs}, [HOMOLOG_SPEC])


def test_tool_count_wording_keeps_arm_t_and_changes_only_the_number():
    assert agent.agent_sentence(2) == agent.AGENT_SENTENCE
    assert agent.render_agent(SEQ, 2) == agent.render_agent(SEQ)
    three = agent.render_agent(SEQ, 3)
    assert "three tools are available and you may use them." in three
    assert three.replace("three tools are", "two tools are") == agent.render_agent(SEQ)
    assert agent.agent_template_sha256(3) != agent.agent_template_sha256()
    with pytest.raises(ValueError, match="no wording for 7 tools"):
        agent.agent_sentence(7)


def test_agent_refuses_a_tool_count_the_prompt_would_misstate():
    with pytest.raises(ValueError, match="the prompt says three tools are available"):
        make([], n_tools=3)


def test_combined_tools_route_each_call_and_refuse_a_repeated_name():
    tools, ran = Tools(), []
    combined = agent.CombinedTools([tools.provider, homologs_provider(ran)])
    assert sorted(s["name"] for s in combined.list_tools()) == [
        "fold_confidence",
        "plm_profile",
        "retrieve_homologs",
    ]
    out = combined.call_tool("retrieve_homologs", {"sequence": SEQ, "k": 2})
    assert not out.is_error and json.loads(out.text)["rows"][0]["accession"] == "P03036"
    assert ran == [("retrieve_homologs", SEQ, 2)] and tools.ran == []
    assert not combined.call_tool("plm_profile", {"sequence": SEQ}).is_error and tools.ran == [
        ("plm_profile", SEQ)
    ]
    assert combined.call_tool("blast", {"sequence": SEQ}) == agent.ToolOutcome(
        "There is no tool named 'blast'.", True
    )
    with pytest.raises(ValueError, match="two providers list a tool named"):
        agent.CombinedTools([tools.provider, Tools().provider]).list_tools()
    with pytest.raises(ValueError):
        agent.CombinedTools([])


def test_combined_tools_close_every_provider_even_when_one_fails():
    closed = []

    class Closing:
        def __init__(self, name, fail):
            self.name, self.fail = name, fail

        def list_tools(self):
            return []

        def call_tool(self, name, arguments):
            raise AssertionError("not called")

        def close(self):
            closed.append(self.name)
            if self.fail:
                raise RuntimeError(f"{self.name} failed")

    combined = agent.CombinedTools([Closing("a", True), Closing("b", False), Tools().provider])
    with pytest.raises(RuntimeError, match="a failed"):
        combined.close()
    assert closed == ["a", "b"]


def test_a_three_tool_episode_says_three_tools_and_keeps_the_own_sequence_rule():
    ran = []

    class Three:
        provider = agent.CombinedTools([Tools().provider, homologs_provider(ran)])

    script = [
        turn(
            THINK,
            text("Relatives first."),
            use("retrieve_homologs", {"sequence": SEQ, "k": 3}, "toolu_1"),
            use("retrieve_homologs", {"sequence": SEQ[::-1]}, "toolu_2"),
            stop="tool_use",
        ),
        answers(),
    ]
    record, chat, _, _ = episode(script, tools=Three(), n_tools=3)
    first = chat.calls[0]["messages"][0]["content"]
    assert first == agent.render_agent(SEQ, 3) and "three tools are available" in first
    assert [t["name"] for t in chat.calls[0]["tools"]] == [
        "fold_confidence",
        "plm_profile",
        "retrieve_homologs",
    ]
    trace = record["trace"]
    assert [c["status"] for c in trace["tool_calls"]] == ["ok", "other_sequence"]
    assert ran == [("retrieve_homologs", SEQ, 3)]  # the other sequence never reached the tool
    assert trace["n_tools"] == 3 and trace["prompt_sha256"] == agent.agent_template_sha256(3)
    assert trace["stop"] == "final" and record["result_type"] == "succeeded"


def test_cli_retrieval_says_three_tools_and_needs_the_server(cli, tmp_path, monkeypatch, capsys):
    def no_key(path):
        raise AssertionError("the key must not be read")

    monkeypatch.setattr(llm, "make_client", no_key)
    out = tmp_path / "demo.jsonl"
    base = [
        "--items",
        str(items_file(tmp_path)),
        "--models",
        OPUS,
        "--global-cap-usd",
        "1",
        "--out",
        str(out),
        "--max-items",
        "1",
        "--max-tokens",
        "2000",
    ]
    assert cli.main([*base, "--retrieval", "--tools", "inprocess"]) == 1
    assert "--retrieval needs --tools mcp" in capsys.readouterr().err
    assert cli.main([*base, "--retrieval"]) == 0
    printed = capsys.readouterr().out
    assert "retrieval demo with three tools (not arm T)" in printed
    assert agent.agent_template_sha256(3)[:12] in printed and "DRY RUN" in printed and not out.exists()
    # A provider with two tools while the prompt would say three: nothing is sent.
    chat = ScriptedChat([])
    assert cli.main([*base, "--retrieval", "--yes"], chat=chat, tools=Tools().provider) == 1
    assert "the prompt will say 3 tools" in capsys.readouterr().err and chat.calls == [] and not out.exists()
    ran = []
    chat = ScriptedChat([answers()])
    three = agent.CombinedTools([Tools().provider, homologs_provider(ran)])
    assert cli.main([*base, "--retrieval", "--yes"], chat=chat, tools=three) == 0
    record = lines(out)[0]
    assert (
        record["trace"]["n_tools"] == 3
        and "three tools are available" in chat.calls[0]["messages"][0]["content"]
    )


def test_module_and_script_never_print_or_log(capsys):
    source = pathlib.Path(agent.__file__).read_text()
    assert "print(" not in source and "logging" not in source  # the module writes records, nothing else
    assert "anthropic_key" not in source and "api_key" in source  # the key is only ever cut out of messages
    assert sys.modules["foldrecall.agent"] is agent
