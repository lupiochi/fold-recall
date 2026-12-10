"""POST /judge and the Judge behind it, offline: no test here reaches the network, reads a key or spends.

Stand-ins: a scripted model (its replies are validated against the SDK's Message class), the real tools in
this process on the synthetic table of test_tools, and, where the wire format is the point, the real SDK
client on an in-memory transport with a fake key and an address that cannot resolve. An autouse fixture points
the key-file variable into the test's own folder and makes llm.make_client refuse any other path and fail even
when it succeeds, so no test can read a real key or build a client that could reach the API.
"""

import json
import logging
import os
import threading
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("langgraph")
import anthropic  # noqa: E402
from anthropic.types import Message  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from test_service import assert_error  # noqa: E402
from test_tools import KNOWN, OTHER, UNCACHED, write_synthetic_cache  # noqa: E402

from foldrecall import agent, judge, llm, prompts, service, tools  # noqa: E402

TOKEN = "judge-test-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
FABLE, OPUS, SONNET = "claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5"
BODY = {"sequence": KNOWN, "mode": "direct", "model": OPUS}
AGENT_BODY = {**BODY, "mode": "agent"}
THINKING = "SECRET-THOUGHT p_fold 0.01"
SIGNATURE = "sig-secret-abc"
THINK = {"type": "thinking", "thinking": THINKING, "signature": SIGNATURE}
FAKE_KEY = "sk-ant-FAKE-0000-not-a-real-key-0000"


# ---------------------------------------------------------------------------------------------- fakes


def answer_for(seq, p=0.7):
    n = len(seq)
    return f'I reason about it.\n{{"p_fold": {p}, "ss": "{"C" * n}", "contacts": [[2, {n}, 0.6]]}}'


def text(value):
    return {"type": "text", "text": value}


def use(name, arguments, use_id):
    return {"type": "tool_use", "id": use_id, "name": name, "input": arguments}


def turn(*blocks, stop="end_turn", n_in=1200, n_out=900):
    usage = {"input_tokens": n_in, "output_tokens": n_out, "service_tier": "standard"}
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


def says(seq=KNOWN, p=0.7, **kwargs):
    """A final reply: thinking, then the answer."""
    return turn(THINK, text(answer_for(seq, p)), **kwargs)


def asks(*calls, n_in=3000, n_out=400):
    """A reply that thinks, says a word and asks for the given (name, sequence) tool calls."""
    blocks = [use(name, {"sequence": seq}, f"t{i}") for i, (name, seq) in enumerate(calls, start=1)]
    return turn(THINK, text("Let me look."), *blocks, stop="tool_use", n_in=n_in, n_out=n_out)


def opus_usd(n_in, n_out):
    return (n_in * 4 + n_out * 20) / 1e6


class ScriptedChat:
    """Serves the scripted replies in order; an exception in the script is raised instead. `before` runs at
    the start of every call (the busy tests block there)."""

    def __init__(self, script, before=None):
        self.script = list(script)
        self.calls = []
        self.before = before

    def complete(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        if self.before is not None:
            self.before()
        if not self.script:
            raise AssertionError("the model was called more often than the script allows")
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return Message.model_validate({**nxt, "model": kwargs["model"]})


def make_judge(script, request_cap=1.0, cap=5.0, before=None, **limit_kwargs):
    chat = ScriptedChat(script, before)
    limits = agent.Limits(**{"per_item_cap_usd": request_cap, "max_tokens": 2000, **limit_kwargs})
    jdg = judge.Judge(chat, agent.InProcessTools.from_module("foldrecall.tools"), limits, agent.Budget(cap))
    return jdg, chat


def direct_worst(model=OPUS, max_tokens=2000):
    tokens = agent.first_call_tokens(prompts.render(KNOWN), []) + agent.TURN_OVERHEAD_TOKENS
    return agent.worst_call_usd(model, tokens, max_tokens)


def agent_worst(model=OPUS, max_tokens=2000):
    specs = agent.clean_specs(tools.tool_specs())
    tokens = agent.first_call_tokens(agent.render_agent(KNOWN), specs) + agent.TURN_OVERHEAD_TOKENS
    return agent.worst_call_usd(model, tokens, max_tokens)


def sse(blocks, stop_reason, n_in, n_out, model):
    """A streamed reply as the API writes it."""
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
        else:
            start = {"type": "text", "text": ""}
            deltas = [{"type": "text_delta", "text": block["text"]}]
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events += [{"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas]
        events.append({"type": "content_block_stop", "index": index})
    events.append(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": n_out},
        }
    )
    events.append({"type": "message_stop"})
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def sdk_client(replies, seen):
    """The real SDK client talking to a handler in this process, with a fake key and an address that cannot
    resolve: nothing leaves the machine even if the transport were bypassed."""
    httpx2 = pytest.importorskip("httpx2")
    queue = list(replies)

    def handler(request):
        seen.append({"url": str(request.url), "body": json.loads(request.content)})
        return httpx2.Response(
            200, content=queue.pop(0).encode(), headers={"content-type": "text/event-stream"}
        )

    transport = httpx2.MockTransport(handler)
    return anthropic.Anthropic(
        api_key=FAKE_KEY,
        base_url="http://judge-test.invalid",
        http_client=anthropic.DefaultHttpxClient(transport=transport),
    )


# -------------------------------------------------------------------------------------------- fixtures


@pytest.fixture(autouse=True)
def no_real_key(tmp_path, monkeypatch):
    for name in (
        service.TOKEN_ENV,
        service.REQUEST_CAP_ENV,
        service.GLOBAL_CAP_ENV,
        tools.LIVE_ENV,
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(service.KEY_FILE_ENV, str(tmp_path / "keys" / "anthropic_key"))
    real = llm.make_client

    def guarded(key_file):
        assert Path(key_file).expanduser().resolve().is_relative_to(tmp_path.resolve()), (
            "a test tried to read a key file outside its own folder"
        )
        real(key_file)  # here it can only refuse: no test writes a usable key file
        raise AssertionError("a test built a real API client")

    monkeypatch.setattr(llm, "make_client", guarded)


@pytest.fixture()
def cache(tmp_path):
    path = tmp_path / "tool_cache.json"
    write_synthetic_cache(path)
    tools.configure(path)
    yield path
    tools.configure(None)


@pytest.fixture()
def serve(cache, monkeypatch):
    """serve(judge, token=...) -> a TestClient on a new app; token None leaves the variable unset."""

    def start(jdg=None, token=TOKEN, **kwargs):
        if token is None:
            monkeypatch.delenv(service.TOKEN_ENV, raising=False)
        else:
            monkeypatch.setenv(service.TOKEN_ENV, token)
        return TestClient(service.create_app(cache_path=str(cache), judge=jdg), **kwargs)

    return start


def assert_clean(response):
    """No thinking, no signature, no key, no token, no trace in anything the service sends back."""
    for secret in (THINKING, SIGNATURE, FAKE_KEY, TOKEN, '"thinking"', "Traceback"):
        assert secret not in response.text


# ------------------------------------------------------------------------------------------------ auth


def test_judge_is_off_without_a_token_and_needs_the_right_one(serve, caplog):
    caplog.set_level(logging.DEBUG)
    jdg, chat = make_judge([says(), says()])
    seen = []
    with serve(jdg, token=None) as c:
        for headers in ({}, AUTH):
            seen.append(c.post("/judge", json=BODY, headers=headers))
            assert_error(seen[-1], 403, "judge_disabled")
        assert c.get("/health").json()["judge"] == {"enabled": False, "mode_available": ["direct", "agent"]}
    for weak in ("", "   ", "too-short-token"):  # under 16 characters is no token at all
        with serve(jdg, token=weak) as c:
            seen.append(c.post("/judge", json=BODY, headers=AUTH))
            assert_error(seen[-1], 403, "judge_disabled")
            assert c.get("/health").json()["judge"]["enabled"] is False
    assert chat.calls == []

    wrong = [
        {},
        {"Authorization": TOKEN},
        {"Authorization": f"Basic {TOKEN}"},
        {"Authorization": "Bearer"},
        {"Authorization": f"Bearer {TOKEN}x"},
        {"Authorization": f"Bearer {TOKEN[:-1]}"},
        {"Authorization": f"Token {TOKEN}"},
        {"Authorization": "Bearer \xe9t\xe9".encode("latin-1")},
    ]
    with serve(jdg) as c:
        assert c.get("/health").json()["judge"] == {"enabled": True, "mode_available": ["direct", "agent"]}
        for headers in wrong:
            seen.append(c.post("/judge", json=BODY, headers=headers))
            assert_error(seen[-1], 401, "unauthorized")
            assert seen[-1].headers["www-authenticate"] == "Bearer"
        # The token is checked before the body: without it, a bad body is a 401, not a 422.
        seen.append(c.post("/judge", json={**BODY, "model": "nope"}))
        assert_error(seen[-1], 401, "unauthorized")
        assert chat.calls == []
        seen.append(c.post("/judge", json=BODY, headers=AUTH))
        seen.append(c.post("/judge", json=BODY, headers={"Authorization": f"bearer {TOKEN}"}))
        assert [r.status_code for r in seen[-2:]] == [200, 200]
    assert len(chat.calls) == 2
    for response in seen:
        assert_clean(response)
    assert TOKEN not in caplog.text


def test_model_must_have_a_registered_price(serve):
    jdg, chat = make_judge([])
    schema = service.JudgeRequest.model_json_schema()["properties"]["model"]
    assert sorted(schema["enum"]) == sorted(llm.PRICES)
    with serve(jdg) as c:
        for model in ("claude-opus-9", "gpt-secret-7f3a", "", "a b", OPUS.upper(), "x" * 65, 5, None):
            r = c.post("/judge", json={**BODY, "model": model}, headers=AUTH)
            err = assert_error(r, 422, "invalid_request")
            assert [d["loc"] for d in err["details"]] == [["body", "model"]]
            assert "7f3a" not in r.text and "claude-opus-9" not in r.text and "x" * 65 not in r.text
        for body in (
            {**BODY, "mode": "oracle"},
            {**BODY, "label": "broken"},
            {"sequence": KNOWN, "mode": "direct"},
            {**BODY, "sequence": KNOWN.lower()},
        ):
            assert_error(c.post("/judge", json=body, headers=AUTH), 422, "invalid_request")
    assert chat.calls == []


# ------------------------------------------------------------------------------------------------ modes


def test_direct_mode_is_one_call_with_the_registered_prompt_and_no_tools(serve):
    jdg, chat = make_judge([says(n_in=1200, n_out=900)])
    with serve(jdg) as c:
        r = c.post("/judge", json=BODY, headers=AUTH)
    assert r.status_code == 200, r.text
    (call,) = chat.calls
    assert call["messages"] == [{"role": "user", "content": prompts.render(KNOWN)}]
    assert call["tools"] == [] and call["tool_choice"] is None
    assert (call["model"], call["effort"], call["max_tokens"]) == (OPUS, "high", 2000)
    assert call["timeout_s"] == 900.0
    cost = opus_usd(1200, 900)
    assert r.json() == {
        "mode": "direct",
        "model": OPUS,
        "p_fold": 0.7,
        "p_fold_ok": True,
        "secondary_structure": "C" * 24,
        "contacts": [[2, 24, 0.6]],
        "answer_text": answer_for(KNOWN),
        "tool_calls": [],
        "turns": 1,
        "stop": "final",
        "cost_usd": pytest.approx(cost),
        "spent_total_usd": pytest.approx(cost),
        "problems": [],
    }
    assert set(r.json()) == set(judge.JudgeResult.model_fields)
    assert_clean(r)


def test_direct_mode_defaults_are_the_main_arm_settings():
    chat = ScriptedChat([says()])
    limits = agent.Limits(per_item_cap_usd=1.0)  # every other limit at its default
    jdg = judge.Judge(chat, agent.InProcessTools.from_module("foldrecall.tools"), limits, agent.Budget(5.0))
    assert jdg.run("direct", OPUS, KNOWN).stop == "final"
    # Arm M (PROTOCOL.md section 3): effort "high", max_tokens 16000.
    assert (chat.calls[0]["max_tokens"], chat.calls[0]["effort"]) == (16000, "high")


def test_the_service_builds_its_judge_on_first_use_and_sends_the_main_arm_request(serve, monkeypatch):
    seen, built = [], []
    reply = sse([THINK, text(answer_for(KNOWN, 0.6))], "end_turn", 1300, 700, SONNET)

    def make_client(key_file):
        built.append(key_file)
        return sdk_client([reply], seen)

    monkeypatch.setattr(llm, "make_client", make_client)
    with serve() as c:  # no judge given: built from the environment
        assert c.get("/health").json()["judge"]["enabled"] is True and built == []
        r = c.post("/judge", json={**BODY, "model": SONNET}, headers=AUTH)
        jdg = c.app.state.judges["judge"]
    assert r.status_code == 200, r.text
    assert built == [os.environ[service.KEY_FILE_ENV]]
    (call,) = seen
    assert call["url"] == "http://judge-test.invalid/v1/messages"
    # Exactly the main arm's request: no tools, no tool_choice, no system prompt, no sampling parameters.
    assert call["body"] == {**llm._message_params(SONNET, prompts.render(KNOWN), 16000), "stream": True}
    assert isinstance(jdg.chat, judge.ToolFreeChat)
    assert jdg.limits == agent.Limits(per_item_cap_usd=0.25, timeout_s=120.0) and jdg.budget.cap_usd == 1.0
    body = r.json()
    assert (body["stop"], body["p_fold"], body["turns"], body["problems"]) == ("final", 0.6, 1, [])
    assert body["cost_usd"] == pytest.approx((1300 * 2 + 700 * 10) / 1e6) == body["spent_total_usd"]
    assert_clean(r)


def test_caps_come_from_the_environment_and_nonsense_is_refused_at_start_up(cache, monkeypatch):
    monkeypatch.setenv(service.TOKEN_ENV, TOKEN)
    monkeypatch.setenv(service.REQUEST_CAP_ENV, "0.6")
    monkeypatch.setenv(service.GLOBAL_CAP_ENV, " 2.5 ")
    monkeypatch.setattr(llm, "make_client", lambda key_file: sdk_client([], []))
    with TestClient(service.create_app(cache_path=str(cache))) as c:
        assert c.post("/judge", json={**BODY, "model": FABLE}, headers=AUTH).status_code == 200
        jdg = c.app.state.judges["judge"]
    assert jdg.limits.per_item_cap_usd == 0.6 and jdg.budget.cap_usd == 2.5
    for bad in ("0", "-1", "abc", "inf", "nan", "1e400"):
        monkeypatch.setenv(service.GLOBAL_CAP_ENV, bad)
        with pytest.raises(ValueError, match=service.GLOBAL_CAP_ENV):
            service.create_app(cache_path=str(cache))
    monkeypatch.delenv(service.TOKEN_ENV)  # judging off: the caps are not read at all
    service.create_app(cache_path=str(cache))


def test_tool_free_chat_leaves_out_only_an_empty_tool_list():
    seen = []
    reply = sse([text("ok")], "end_turn", 10, 5, OPUS)
    chat = judge.ToolFreeChat(sdk_client([reply, reply], seen))
    specs = agent.clean_specs(tools.tool_specs())
    args = {
        "model": OPUS,
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hi"}],
        "effort": "high",
        "timeout_s": 30.0,
    }
    chat.complete(tools=[], tool_choice=None, **args)
    chat.complete(tools=specs, tool_choice={"type": "none"}, **args)
    assert seen[0]["body"] == {**llm._message_params(OPUS, "hi", 100), "stream": True}
    assert seen[1]["body"]["tools"] == specs and seen[1]["body"]["tool_choice"] == {"type": "none"}
    with pytest.raises(TypeError, match="ToolFreeChat"):
        judge.Judge(
            agent.AnthropicChat(sdk_client([], [])),
            agent.InProcessTools.from_module("foldrecall.tools"),
            agent.Limits(per_item_cap_usd=1.0),
            agent.Budget(1.0),
        )


def test_agent_mode_runs_the_tools_on_its_own_sequence_only(serve):
    first = asks(("plm_profile", KNOWN), ("fold_confidence", OTHER), n_in=3000, n_out=400)
    jdg, chat = make_judge([first, says(p=0.4, n_in=5000, n_out=600)])
    with serve(jdg) as c:
        r = c.post("/judge", json=AGENT_BODY, headers=AUTH)
    assert r.status_code == 200, r.text
    one, two = chat.calls
    assert one["messages"] == [{"role": "user", "content": agent.render_agent(KNOWN)}]
    assert one["tools"] == agent.clean_specs(tools.tool_specs()) and len(one["tools"]) == 2
    results = two["messages"][2]["content"]
    # The tool's own output reaches the model; a call about another sequence is refused and never runs.
    assert json.loads(results[0]["content"]) == json.loads(json.dumps(tools.plm_profile(KNOWN)))
    assert results[1] == {
        "type": "tool_result",
        "tool_use_id": "t2",
        "content": agent.OTHER_SEQUENCE,
        "is_error": True,
    }
    body = r.json()
    assert body["tool_calls"] == [
        {"name": "plm_profile", "status": "ok", "arguments": {"sequence": KNOWN}},
        {"name": "fold_confidence", "status": "other_sequence", "arguments": {"sequence": OTHER}},
    ]
    assert (body["mode"], body["turns"], body["stop"], body["p_fold"], body["p_fold_ok"]) == (
        "agent",
        2,
        "final",
        0.4,
        True,
    )
    assert body["answer_text"] == answer_for(KNOWN, 0.4)  # not the interim "Let me look."
    cost = opus_usd(3000, 400) + opus_usd(5000, 600)
    assert body["cost_usd"] == pytest.approx(cost) and body["spent_total_usd"] == pytest.approx(cost)
    assert body["problems"] == [] and body["secondary_structure"] == "C" * 24
    assert_clean(r)


def test_agent_mode_on_a_sequence_without_precomputed_results(serve):
    jdg, chat = make_judge([asks(("plm_profile", UNCACHED)), says(UNCACHED, p=0.5)])
    with serve(jdg) as c:
        r = c.post("/judge", json={**AGENT_BODY, "sequence": UNCACHED}, headers=AUTH)
    sent = chat.calls[1]["messages"][2]["content"][0]
    assert sent["is_error"] and "no precomputed result" in sent["content"]
    body = r.json()
    assert body["tool_calls"] == [
        {"name": "plm_profile", "status": "tool_error", "arguments": {"sequence": UNCACHED}}
    ]
    assert (body["stop"], body["p_fold"]) == ("final", 0.5)


# ------------------------------------------------------------------------------------------------ money


def test_a_request_cap_below_one_call_sends_nothing(serve):
    jdg, chat = make_judge([], request_cap=0.01)
    with serve(jdg) as c:
        for body in (BODY, AGENT_BODY):
            r = c.post("/judge", json=body, headers=AUTH)
            assert r.status_code == 200, r.text
            out = r.json()
            assert (out["stop"], out["turns"], out["cost_usd"], out["p_fold"], out["p_fold_ok"]) == (
                "budget_exhausted",
                0,
                0.0,
                None,
                False,
            )
            note = "per-request cap ($0.01) is below the worst case of one call"
            assert any(note in problem for problem in out["problems"])
    assert chat.calls == [] and jdg.budget.spent_upper_usd == 0.0


def test_with_the_default_caps_one_call_fits_for_sonnet_only():
    # A documented consequence of the defaults ($0.25 per request, max_tokens 16000): Opus and Fable requests
    # are refused before anything is sent unless FOLDRECALL_JUDGE_REQUEST_CAP_USD is raised.
    worst = {model: direct_worst(model, 16000) for model in llm.PRICES}
    assert worst[SONNET] < service.DEFAULT_REQUEST_CAP_USD < worst[OPUS] < worst[FABLE]
    assert agent_worst(SONNET, 16000) < service.DEFAULT_REQUEST_CAP_USD


def test_the_server_ledger_stops_spending_with_a_402(serve):
    jdg, chat = make_judge([says(n_in=1200, n_out=900)] * 3, cap=direct_worst() + 0.01)
    with serve(jdg) as c:
        first = c.post("/judge", json=BODY, headers=AUTH)
        assert first.status_code == 200 and first.json()["stop"] == "final"
        paid = opus_usd(1200, 900)
        for body in (BODY, AGENT_BODY):
            r = c.post("/judge", json=body, headers=AUTH)
            err = assert_error(r, 402, "budget_exhausted")
            assert err["details"] == [
                {
                    "stop": "global_budget_exhausted",
                    "turns": 0,
                    "cost_usd": 0.0,
                    "spent_total_usd": pytest.approx(paid),
                }
            ]
        assert c.get("/health").status_code == 200
    assert len(chat.calls) == 1 and jdg.budget.spent_usd == pytest.approx(paid)


def test_the_ledger_can_stop_an_agent_episode_half_way(serve):
    first = asks(("plm_profile", KNOWN), n_in=6000, n_out=400)
    jdg, chat = make_judge([first, says()], cap=agent_worst() + 0.001)
    with serve(jdg) as c:
        r = c.post("/judge", json=AGENT_BODY, headers=AUTH)
    err = assert_error(r, 402, "budget_exhausted")
    paid = opus_usd(6000, 400)
    assert err["details"] == [
        {
            "stop": "global_budget_exhausted",
            "turns": 1,
            "cost_usd": pytest.approx(paid),
            "spent_total_usd": pytest.approx(paid),
        }
    ]
    assert len(chat.calls) == 1


def test_a_failed_model_call_is_a_result_with_its_error_type_only(serve):
    lost = agent.ChatError("APITimeoutError: timed out, detail 7f3a", "APITimeoutError", True)
    refused = agent.ChatError("BadRequestError: bad request, detail 7f3a", "BadRequestError", False)
    overloaded = agent.ChatError("OverloadedError: busy, detail 7f3a", "OverloadedError", True)
    jdg, chat = make_judge([lost, refused, asks(("plm_profile", KNOWN)), overloaded])
    with serve(jdg) as c:
        responses = [c.post("/judge", json=body, headers=AUTH) for body in (BODY, BODY, AGENT_BODY)]
    a, b, d = (r.json() for r in responses)
    worst = direct_worst()
    assert (a["stop"], a["turns"], a["cost_usd"], a["p_fold"]) == ("timeout", 1, 0.0, None)
    assert a["spent_total_usd"] == pytest.approx(worst)  # an unknown bill counts at its worst case
    assert a["problems"][0] == "the model call failed (APITimeoutError)" and "worst case" in a["problems"][1]
    assert (b["stop"], b["problems"]) == ("error", ["the model call failed (BadRequestError)"])
    assert b["spent_total_usd"] == pytest.approx(worst)  # a refused request is not billed
    assert (d["stop"], d["turns"], d["answer_text"]) == ("error", 2, "")
    assert d["tool_calls"] == [{"name": "plm_profile", "status": "ok", "arguments": {"sequence": KNOWN}}]
    assert "the episode ended on an error (OverloadedError)" in d["problems"]
    assert any("bill is unknown" in p for p in d["problems"])
    for r in responses:
        assert r.status_code == 200 and "7f3a" not in r.text
        assert_clean(r)


def test_refusals_and_long_answers(serve):
    long_answer = "x" * 20000 + "\n" + answer_for(KNOWN, 0.3)
    jdg, chat = make_judge([turn(stop="refusal", n_out=5), turn(THINK, text(long_answer))])
    with serve(jdg) as c:
        refusal, long_reply = (c.post("/judge", json=BODY, headers=AUTH).json() for _ in range(2))
    assert (refusal["stop"], refusal["p_fold"], refusal["p_fold_ok"], refusal["answer_text"]) == (
        "refusal",
        None,
        False,
        "",
    )
    assert refusal["cost_usd"] > 0
    assert long_reply["p_fold"] == 0.3 and long_reply["stop"] == "final"  # parsed from the whole text
    assert len(long_reply["answer_text"]) < judge.ANSWER_CHARS + 100
    assert "[truncated: " in long_reply["answer_text"]


# --------------------------------------------------------------------------------------- one at a time


def test_a_judge_runs_one_request_at_a_time():
    entered, release = threading.Event(), threading.Event()

    def block():
        entered.set()
        assert release.wait(30), "never released"

    jdg, chat = make_judge([says(), says()], before=block)
    results = []
    worker = threading.Thread(target=lambda: results.append(jdg.run("direct", OPUS, KNOWN)))
    worker.start()
    try:
        assert entered.wait(30)
        with pytest.raises(judge.JudgeBusy):
            jdg.run("agent", OPUS, KNOWN)
    finally:
        release.set()
        worker.join(30)
    assert results[0].stop == "final" and len(chat.calls) == 1
    assert jdg.run("direct", OPUS, KNOWN).stop == "final"  # the lock is free again


def test_overlapping_requests_get_one_answer_and_one_busy(serve):
    entered, release = threading.Event(), threading.Event()

    def block():
        entered.set()
        assert release.wait(30), "never released"

    jdg, chat = make_judge([says(), says()], before=block)
    out = {}
    with serve(jdg) as c:
        worker = threading.Thread(target=lambda: out.update(first=c.post("/judge", json=BODY, headers=AUTH)))
        worker.start()
        try:
            assert entered.wait(30)
            second = c.post("/judge", json=AGENT_BODY, headers=AUTH)
        finally:
            release.set()
            worker.join(30)
        third = c.post("/judge", json=BODY, headers=AUTH)
    assert out["first"].status_code == 200 and out["first"].json()["stop"] == "final"
    assert_error(second, 429, "busy")
    assert third.status_code == 200 and len(chat.calls) == 2


def test_judge_refuses_bad_arguments_before_sending_anything():
    jdg, chat = make_judge([])
    bad = [
        ("oracle", OPUS, KNOWN),
        ("direct", "claude-opus-9", KNOWN),
        ("direct", OPUS, KNOWN.lower()),
        ("agent", OPUS, ""),
        ("agent", OPUS, KNOWN + " "),
    ]
    for mode, model, seq in bad:
        with pytest.raises(ValueError):
            jdg.run(mode, model, seq)
    assert chat.calls == []


# --------------------------------------------------------------------------------- key, crash, leaks


def test_the_key_is_not_read_at_start_up_or_by_any_other_endpoint(serve, monkeypatch):
    def forbidden(key_file):
        raise AssertionError("the key file must not be read here")

    monkeypatch.setattr(llm, "make_client", forbidden)
    for token in (None, TOKEN):
        with serve(token=token) as c:
            assert c.get("/health").json()["judge"]["enabled"] is (token is not None)
            assert c.get("/tools").status_code == 200 and c.get("/openapi.json").status_code == 200
            assert c.post("/profile", json={"sequence": KNOWN}).status_code == 200
            assert c.post("/judge", json=BODY).status_code in (401, 403)
            assert c.post("/judge", json={**BODY, "model": "nope"}, headers=AUTH).status_code in (403, 422)
            assert c.app.state.judges["judge"] is None


def test_a_missing_or_exposed_key_file_is_a_503_that_names_no_path(serve, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    folder = tmp_path / "private-7f3a"
    monkeypatch.setenv(service.KEY_FILE_ENV, str(folder / "anthropic_key"))
    responses = []
    with serve() as c:
        for _ in range(2):  # a failed build is retried, not remembered
            responses.append(c.post("/judge", json=BODY, headers=AUTH))
            err = assert_error(responses[-1], 503, "judge_unavailable")
            assert "no usable API key" in err["message"]
        folder.mkdir()
        exposed = folder / "anthropic_key"
        exposed.write_text("sk-ant-FAKE-exposed-not-a-key\n")
        exposed.chmod(0o644)  # refused before it is read
        responses.append(c.post("/judge", json=BODY, headers=AUTH))
        assert_error(responses[-1], 503, "judge_unavailable")
        assert c.app.state.judges["judge"] is None
    for r in responses:
        for leak in ("7f3a", "anthropic_key", str(tmp_path), "sk-ant-FAKE"):
            assert leak not in r.text
    assert "FileNotFoundError" in caplog.text and "readable by group or others" in caplog.text
    assert "sk-ant-FAKE" not in caplog.text


def test_an_unexpected_error_inside_the_judge_is_a_bare_500(serve, monkeypatch):
    real_parse = prompts.parse

    def boom(answer, n):
        raise RuntimeError("secret detail 7f3a")

    jdg, chat = make_judge([says(), says()])
    monkeypatch.setattr(prompts, "parse", boom)
    with serve(jdg, raise_server_exceptions=False) as c:
        r = c.post("/judge", json=BODY, headers=AUTH)
        err = assert_error(r, 500, "internal_error")
        assert err["message"] == "internal error" and "7f3a" not in r.text
        monkeypatch.setattr(prompts, "parse", real_parse)
        again = c.post("/judge", json=BODY, headers=AUTH)  # the lock was released
        assert again.status_code == 200
    assert jdg.budget.spent_usd == pytest.approx(2 * opus_usd(1200, 900))  # the crashed call stayed billed
