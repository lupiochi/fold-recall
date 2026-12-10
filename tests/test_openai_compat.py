"""The OpenAI-compatible model client, offline: the wire format both ways, failures, and the unchanged agent
and judge running on it.

The server is a function on httpx's in-memory transport that replays documented chat-completion payloads; no
test reaches the network, loads a model or reads a key. What these tests cannot show is a live server: see the
module's own note.
"""

import json

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("langgraph")

from foldrecall import agent, judge, llm, models, openai_compat  # noqa: E402
from foldrecall.openai_compat import OpenAICompatChat  # noqa: E402

BASE = "http://model.test/v1"
MODEL = "Qwen/Qwen3-8B"
TAG = "q3x8b"
KEY = "sk-local-SECRET-0000-not-a-real-key"
SEQ = "MKVLAAGIVGLLRPDEFTWY" * 2
ANSWER = 'Reasoning.\n{"p_fold": 0.8, "ss": "' + "H" * 40 + '", "contacts": [[3, 30, 0.9]]}'
SECRET = "SECRET-DRAFT p_fold 0.01"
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
ARGS = {
    "model": MODEL,
    "max_tokens": 2000,
    "messages": [{"role": "user", "content": "Question?"}],
    "tools": [],
    "tool_choice": None,
    "effort": "high",
    "timeout_s": 900.0,
}


# ---------------------------------------------------------------------------------------------- fakes


def call(name, arguments, call_id="call_a"):
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}


def completion(content=None, calls=None, finish="stop", usage=(120, 40), model=MODEL, **message_fields):
    message = {"role": "assistant", "content": content, **message_fields}
    if calls is not None:
        message["tool_calls"] = calls
    payload = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
    }
    if usage is not None:
        payload["usage"] = {
            "prompt_tokens": usage[0],
            "completion_tokens": usage[1],
            "total_tokens": sum(usage),
        }
    return payload


class Server:
    """Serves the scripted answers in order: a payload (200), (status, payload or text), or an exception."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if not self.script:
            raise AssertionError("the server was called more often than the script allows")
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        status, payload = nxt if isinstance(nxt, tuple) else (200, nxt)
        if isinstance(payload, str):
            return httpx.Response(status, text=payload)
        return httpx.Response(status, json=payload)

    def body(self, index=-1):
        return json.loads(self.requests[index].content)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def client(*script, **kwargs):
    server = Server(*script)
    sleeps = []
    chat = OpenAICompatChat(
        BASE,
        transport=httpx.MockTransport(server),
        sleep=sleeps.append,
        clock=kwargs.pop("clock", Clock()),
        **kwargs,
    )
    return chat, server, sleeps


class Tools:
    def __init__(self):
        self.ran = []
        self.provider = agent.InProcessTools(
            {"plm_profile": self.plm_profile, "fold_confidence": self.fold_confidence}, SPECS, (ValueError,)
        )

    def plm_profile(self, sequence):
        self.ran.append(("plm_profile", sequence))
        return {"length": len(sequence), "mean_pll": -1.91}

    def fold_confidence(self, sequence):
        self.ran.append(("fold_confidence", sequence))
        return {"length": len(sequence), "mean_plddt": 61.23}


@pytest.fixture
def local_model():
    models.register(MODEL, TAG)
    yield MODEL
    models.unregister(MODEL)


# ------------------------------------------------------------------------------------ request format


def test_a_plain_question_is_one_user_message_and_no_tool_fields():
    chat, server, _ = client(completion("Hello."), api_key=KEY)
    reply = chat.complete(**ARGS)
    request = server.requests[0]
    assert request.method == "POST" and request.url.path == "/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert server.body() == {
        "model": MODEL,
        "max_tokens": 2000,
        "stream": False,
        "messages": [{"role": "user", "content": "Question?"}],
    }
    assert reply["content"] == [{"type": "text", "text": "Hello."}] and reply["stop_reason"] == "end_turn"
    assert reply["model"] == MODEL and reply["id"] == "chatcmpl-1"
    assert reply["usage"]["input_tokens"] == 120 and reply["usage"]["output_tokens"] == 40


def test_no_key_means_no_authorization_header():
    chat, server, _ = client(completion("Hello."))
    chat.complete(**ARGS)
    assert "authorization" not in server.requests[0].headers
    assert chat.describe()["authenticated"] is False


def test_tools_and_tool_choice_are_translated():
    chat, server, _ = client(completion("a"), completion("b"))
    chat.complete(**{**ARGS, "tools": SPECS})
    body = server.body()
    assert "tool_choice" not in body
    assert body["tools"][0] == {
        "type": "function",
        "function": {
            "name": "plm_profile",
            "description": SPECS[0]["description"],
            "parameters": SPECS[0]["input_schema"],
        },
    }
    chat.complete(**{**ARGS, "tools": SPECS, "tool_choice": {"type": "none"}})
    assert server.body()["tool_choice"] == "none"


@pytest.mark.parametrize(
    "choice, wire",
    [
        ({"type": "auto"}, "auto"),
        ({"type": "none"}, "none"),
        ({"type": "any"}, "required"),
        ({"type": "tool", "name": "plm_profile"}, {"type": "function", "function": {"name": "plm_profile"}}),
    ],
)
def test_tool_choice_counterparts(choice, wire):
    assert openai_compat.to_openai_tool_choice(choice) == wire


def test_a_conversation_with_tool_calls_goes_back_in_the_servers_format():
    history = [
        {"role": "user", "content": "Question?"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking"},
                {"type": "text", "text": "Let me look."},
                {"type": "tool_use", "id": "call_1", "name": "plm_profile", "input": {"sequence": SEQ}},
                {"type": "tool_use", "id": "call_2", "name": "fold_confidence", "input": "{not json"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": '{"mean_pll": -1.9}'},
                {
                    "type": "tool_result",
                    "tool_use_id": "call_2",
                    "content": "Not run: bad arguments.",
                    "is_error": True,
                },
            ],
        },
    ]
    out = openai_compat.to_openai_messages(history)
    assert out[0] == {"role": "user", "content": "Question?"}
    assert out[1]["role"] == "assistant" and out[1]["content"] == "Let me look."
    first, second = out[1]["tool_calls"]
    assert first == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "plm_profile", "arguments": json.dumps({"sequence": SEQ})},
    }
    assert second["function"]["arguments"] == "{not json"  # text that never parsed goes back as it came
    assert out[2:] == [
        {"role": "tool", "tool_call_id": "call_1", "content": '{"mean_pll": -1.9}'},
        {"role": "tool", "tool_call_id": "call_2", "content": "Not run: bad arguments."},
    ]
    assert "thinking" not in json.dumps(out)


def test_an_assistant_turn_with_only_tool_calls_has_empty_text_not_null():
    out = openai_compat.to_openai_messages(
        [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "c1", "name": "plm_profile", "input": {}}],
            }
        ]
    )
    assert out[0]["content"] == "" and out[0]["tool_calls"][0]["function"]["arguments"] == "{}"


@pytest.mark.parametrize(
    "message, error",
    [
        ({"role": "system", "content": "x"}, ValueError),
        ({"role": "user", "content": 5}, TypeError),
        ({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": 5}]}, TypeError),
    ],
)
def test_a_conversation_the_format_cannot_carry_is_refused(message, error):
    with pytest.raises(error):
        openai_compat.to_openai_messages([message])


def test_a_request_that_cannot_be_built_is_an_unbilled_error_and_nothing_is_sent():
    chat, server, _ = client()
    with pytest.raises(agent.ChatError) as err:
        chat.complete(**{**ARGS, "messages": [{"role": "system", "content": "x"}]})
    assert err.value.kind == "BadRequest" and err.value.maybe_billed is False
    assert server.requests == []


def test_extra_fields_effort_and_the_token_field():
    extra = {"temperature": 0, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}}
    chat, server, _ = client(
        completion("a"),
        extra_body=extra,
        effort_field="reasoning_effort",
        max_tokens_field="max_completion_tokens",
    )
    chat.complete(**{**ARGS, "effort": "low"})
    body = server.body()
    assert body["temperature"] == 0 and body["seed"] == 7 and body["reasoning_effort"] == "low"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_completion_tokens"] == 2000 and "max_tokens" not in body
    extra["seed"] = 99  # the client kept its own copy
    assert chat.describe()["extra_body"]["seed"] == 7
    assert KEY not in json.dumps(chat.describe())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"extra_body": {"model": "other"}},
        {"extra_body": {"messages": []}},
        {"extra_body": {"stream": True}},
        {"extra_body": {"max_tokens": 5}},
        {"extra_body": {"reasoning_effort": "low"}, "effort_field": "reasoning_effort"},
        {"max_tokens_field": "tokens"},
    ],
)
def test_settings_that_would_change_the_request_behind_the_callers_back_are_refused(kwargs):
    with pytest.raises(ValueError):
        OpenAICompatChat(BASE, **kwargs)


def test_the_address_must_be_http():
    with pytest.raises(ValueError):
        OpenAICompatChat("localhost:8000/v1")


# -------------------------------------------------------------------------------------- reply format


def test_tool_calls_become_tool_use_blocks():
    payload = completion(
        "Let me look.",
        [
            call("plm_profile", {"sequence": SEQ}, "call_1"),
            call("fold_confidence", {"sequence": SEQ}, "call_2"),
        ],
        finish="tool_calls",
    )
    reply = openai_compat.from_openai_reply(payload)
    assert reply["stop_reason"] == "tool_use"
    assert reply["content"] == [
        {"type": "text", "text": "Let me look."},
        {"type": "tool_use", "id": "call_1", "name": "plm_profile", "input": {"sequence": SEQ}},
        {"type": "tool_use", "id": "call_2", "name": "fold_confidence", "input": {"sequence": SEQ}},
    ]


@pytest.mark.parametrize(
    "finish, calls, stop_reason",
    [
        ("stop", None, "end_turn"),
        ("length", None, "max_tokens"),
        ("content_filter", None, "refusal"),
        ("tool_calls", [call("plm_profile", {})], "tool_use"),
        ("function_call", [call("plm_profile", {})], "tool_use"),
        ("stop", [call("plm_profile", {})], "tool_use"),  # some servers end a tool request with "stop"
        (None, [call("plm_profile", {})], "tool_use"),
        ("length", [call("plm_profile", {})], "max_tokens"),  # a cut reply never runs its tool call
        ("tool_calls", None, "tool_use"),  # the agent reports this as a protocol error
        ("something_new", None, "something_new"),
        (None, None, None),
    ],
)
def test_finish_reasons(finish, calls, stop_reason):
    reply = openai_compat.from_openai_reply(completion("text", calls, finish=finish))
    assert reply["stop_reason"] == stop_reason


def test_reasoning_text_is_dropped_and_only_marked():
    for field in ("reasoning_content", "reasoning"):
        reply = openai_compat.from_openai_reply(completion(ANSWER, **{field: SECRET}))
        assert reply["content"] == [{"type": "thinking"}, {"type": "text", "text": ANSWER}]
        assert SECRET not in json.dumps(reply)
    assert (
        openai_compat.from_openai_reply(completion(ANSWER, reasoning_content=""))["content"][0]["type"]
        == "text"
    )


@pytest.mark.parametrize(
    "content, text, cut",
    [
        (f"<think>{SECRET}</think>\n\n{ANSWER}", ANSWER, True),
        (f"\n<think>\n{SECRET}\n</think>{ANSWER}", ANSWER, True),
        (f"<think>{SECRET} and the reply ran out of tokens", "", True),
        (ANSWER, ANSWER, False),
        (f"{ANSWER} <think>not at the start</think>", f"{ANSWER} <think>not at the start</think>", False),
    ],
)
def test_inline_thinking_is_cut_only_at_the_start(content, text, cut):
    assert openai_compat.split_thinking(content) == (text, cut)
    reply = openai_compat.from_openai_reply(completion(content))
    visible = "".join(block["text"] for block in reply["content"] if block["type"] == "text")
    assert visible == text and (reply["content"][:1] == [{"type": "thinking"}]) is cut
    if cut:
        assert SECRET not in json.dumps(reply)


def test_content_given_as_parts_or_null():
    parts = [{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo."}]
    assert openai_compat.from_openai_reply(completion(parts))["content"] == [
        {"type": "text", "text": "Hello."}
    ]
    assert openai_compat.from_openai_reply(completion(None))["content"] == []
    assert openai_compat.from_openai_reply(completion("  \n"))["content"] == []


@pytest.mark.parametrize(
    "raw, parsed",
    [
        ('{"sequence": "MKV"}', {"sequence": "MKV"}),
        ({"sequence": "MKV"}, {"sequence": "MKV"}),
        ("", {}),
        (None, {}),
        ("{not json", "{not json"),
        ('["MKV"]', ["MKV"]),
        ('"MKV"', "MKV"),
    ],
)
def test_tool_arguments_are_parsed_and_never_repaired(raw, parsed):
    payload = completion(
        None,
        [{"id": "c1", "type": "function", "function": {"name": "plm_profile", "arguments": raw}}],
        finish="tool_calls",
    )
    block = openai_compat.from_openai_reply(payload)["content"][0]
    assert block["input"] == parsed
    if not isinstance(parsed, dict):
        assert "JSON object" in agent.check_arguments(SPECS[0], block["input"])


def test_missing_and_repeated_call_ids_are_replaced():
    calls = [
        call("plm_profile", {}, "call_1"),
        call("fold_confidence", {}, "call_1"),
        {"type": "function", "function": {"name": "plm_profile", "arguments": "{}"}},
        call("plm_profile", {}, ""),
    ]
    reply = openai_compat.from_openai_reply(completion(None, calls, finish="tool_calls"), {"call_0", "old"})
    ids = [block["id"] for block in reply["content"]]
    assert ids[0] == "call_1" and len(set(ids)) == 4 and not set(ids) & {"call_0", "old", ""}
    reused = openai_compat.from_openai_reply(completion(None, [call("plm_profile", {}, "old")]), {"old"})
    assert reused["content"][0]["id"] != "old"


def test_usage_is_renamed_and_a_missing_one_stays_missing():
    payload = completion("a", usage=(900, 300))
    payload["usage"]["completion_tokens_details"] = {"reasoning_tokens": 250}
    payload["usage"]["prompt_tokens_details"] = {"cached_tokens": 800}
    usage = openai_compat.from_openai_reply(payload)["usage"]
    assert usage == {
        "input_tokens": 900,
        "output_tokens": 300,
        "output_tokens_details": {"thinking_tokens": 250},
    }
    assert llm._usage_record(usage)["thinking_tokens"] == 250
    assert openai_compat.from_openai_reply(completion("a", usage=None))["usage"] is None
    with pytest.raises(ValueError):
        llm.cost("claude-opus-5-5", None, batch=False)  # so the agent charges the worst case instead


@pytest.mark.parametrize(
    "payload",
    [
        {},
        [],
        {"choices": []},
        {"choices": ["x"]},
        {"choices": [{"finish_reason": "stop"}]},
        {"choices": [{"message": {"content": 5}}]},
        {"choices": [{"message": {"content": "a", "tool_calls": "x"}}]},
        {"choices": [{"message": {"content": "a", "tool_calls": [{"id": "c"}]}}]},
    ],
)
def test_what_is_not_a_chat_completion(payload):
    with pytest.raises(openai_compat.MalformedReply):
        openai_compat.from_openai_reply(payload)


# ------------------------------------------------------------------------------------------- failures


def raised(chat, **overrides):
    with pytest.raises(agent.ChatError) as err:
        chat.complete(**{**ARGS, **overrides})
    assert err.value.__cause__ is None and err.value.__context__ is None  # no transport exception rides along
    return err.value


@pytest.mark.parametrize(
    "status, billed",
    [(400, False), (401, False), (404, False), (422, False), (500, True), (502, True), (503, True)],
)
def test_http_errors_say_whether_the_call_may_be_billed(status, billed):
    chat, server, sleeps = client((status, {"error": {"message": "nope"}}))
    error = raised(chat)
    assert error.kind == "HTTPStatusError" and error.maybe_billed is billed
    assert f"HTTP {status}" in str(error) and "nope" in str(error)
    assert len(server.requests) == 1 and sleeps == []


def test_a_429_is_resent_once_it_has_waited():
    chat, server, sleeps = client((429, "slow down"), completion("Hello."))
    assert chat.complete(**ARGS)["content"][0]["text"] == "Hello."
    assert sleeps == [agent.RATE_LIMIT_WAITS_S[0]] and len(server.requests) == 2
    assert server.body(0) == server.body(1)


def test_a_429_that_stays_ends_unbilled_and_never_waits_past_the_time_limit():
    chat, server, sleeps = client((429, "a"), (429, "b"), (429, "c"))
    error = raised(chat)
    assert (
        error.maybe_billed is False and sleeps == list(agent.RATE_LIMIT_WAITS_S) and len(server.requests) == 3
    )
    chat, server, sleeps = client((429, "a"))
    raised(chat, timeout_s=20.0)
    assert sleeps == [] and len(server.requests) == 1


def test_transport_failures():
    chat, _, _ = client(httpx.ReadTimeout("no answer in time"))
    error = raised(chat)
    assert error.kind == "TimeoutError" and error.kind in judge.TIMEOUT_ERRORS and error.maybe_billed is True
    chat, _, _ = client(httpx.ConnectError("connection refused"))
    error = raised(chat)
    assert error.kind == "ConnectError" and error.maybe_billed is False
    chat, _, _ = client(httpx.ReadError("connection dropped"))
    error = raised(chat)
    assert error.kind == "ReadError" and error.maybe_billed is True


def test_a_reply_that_is_not_a_completion():
    chat, _, _ = client((200, "<html>proxy error</html>"))
    assert raised(chat).kind == "MalformedReply"
    chat, _, _ = client({"choices": []})
    error = raised(chat)
    assert error.kind == "MalformedReply" and error.maybe_billed is True


def test_nothing_is_sent_after_the_time_limit():
    clock = Clock()
    chat, server, _ = client(clock=clock)
    error = raised(chat, timeout_s=0.0)
    assert error.kind == "TimeoutError" and error.maybe_billed is False and server.requests == []


def test_the_key_is_cut_out_of_error_text():
    chat, _, _ = client((401, f"invalid key {KEY}"), api_key=KEY)
    error = raised(chat)
    assert KEY not in str(error) and "[redacted]" in str(error)
    assert chat.redact(f"x {KEY} y") == "x [redacted] y"


def test_a_long_error_body_is_cut():
    chat, _, _ = client((500, "x" * 5000))
    assert len(str(raised(chat))) < openai_compat.ERROR_BODY_CHARS + 200


# --------------------------------------------------------------------- the unchanged agent and judge


def limits(**kwargs):
    return agent.Limits(**{"per_item_cap_usd": 1.0, "max_tokens": 2000, **kwargs})


def tool_request(seq=SEQ, **kwargs):
    return completion(
        "Let me look.",
        [
            call("plm_profile", {"sequence": seq}, "call_1"),
            call("fold_confidence", {"sequence": seq}, "call_2"),
        ],
        finish="tool_calls",
        reasoning_content=SECRET,
        **kwargs,
    )


def test_the_agent_runs_a_tool_episode_through_the_wire_format(local_model):
    chat, server, _ = client(tool_request(), completion(ANSWER, usage=(900, 300), reasoning_content=SECRET))
    tools = Tools()
    episode = agent.Agent(chat, tools.provider, limits(), agent.Budget(1.0), Clock())
    record = episode.run_item("abc123", SEQ, local_model, 0)
    trace = record["trace"]
    assert trace["stop"] == "final" and trace["turns"] == 2 and trace["n_tool_calls"] == 2
    assert [entry["status"] for entry in trace["tool_calls"]] == ["ok", "ok"]
    assert tools.ran == [("plm_profile", SEQ), ("fold_confidence", SEQ)]
    assert trace["final_parse"]["ok"] and trace["final_parse"]["p_fold"] == 0.8
    assert record["custom_id"] == f"a_{TAG}_r0_abc123" and record["result_type"] == "succeeded"
    assert record["cost_usd"] == 0.0 and record["problems"] == []
    assert record["usage"]["input_tokens"] == 120 + 900 and record["text"] == ANSWER
    assert [entry["content_types"] for entry in trace["turn_log"]] == [
        ["thinking", "text", "tool_use", "tool_use"],
        ["thinking", "text"],
    ]

    first, second = server.body(0), server.body(1)
    assert first["messages"] == [{"role": "user", "content": agent.render_agent(SEQ)}]
    assert [tool["function"]["name"] for tool in first["tools"]] == ["fold_confidence", "plm_profile"]
    assert first["tools"] == second["tools"] and "tool_choice" not in first
    assert [message["role"] for message in second["messages"]] == ["user", "assistant", "tool", "tool"]
    assert second["messages"][0] == first["messages"][0]
    asked = second["messages"][1]
    assert asked["content"] == "Let me look."
    assert [(c["id"], c["function"]["name"]) for c in asked["tool_calls"]] == [
        ("call_1", "plm_profile"),
        ("call_2", "fold_confidence"),
    ]
    assert json.loads(asked["tool_calls"][0]["function"]["arguments"]) == {"sequence": SEQ}
    assert [message["tool_call_id"] for message in second["messages"][2:]] == ["call_1", "call_2"]
    assert json.loads(second["messages"][2]["content"])["mean_pll"] == -1.91
    # Reasoning text went nowhere: not into the record, not back to the server.
    assert SECRET not in json.dumps(record) and SECRET not in server.requests[1].content.decode()


def test_the_agent_closes_the_tools_at_its_limit_and_refuses_another_sequence(local_model):
    other = SEQ[1:] + SEQ[:1]
    chat, server, _ = client(tool_request(seq=other), completion(ANSWER))
    tools = Tools()
    episode = agent.Agent(chat, tools.provider, limits(max_turns=2), agent.Budget(1.0), Clock())
    record = episode.run_item("abc123", SEQ, local_model, 0)
    assert [entry["status"] for entry in record["trace"]["tool_calls"]] == ["other_sequence"] * 2
    assert tools.ran == []
    assert server.body(1)["tool_choice"] == "none"
    assert server.body(1)["messages"][2]["content"] == agent.OTHER_SEQUENCE


def test_a_tool_call_with_broken_arguments_is_answered_not_run(local_model):
    broken = completion(None, [call("plm_profile", '{"sequence": ', "call_1")], finish="tool_calls")
    chat, server, _ = client(broken, completion(ANSWER))
    tools = Tools()
    episode = agent.Agent(chat, tools.provider, limits(), agent.Budget(1.0), Clock())
    record = episode.run_item("abc123", SEQ, local_model, 0)
    assert [entry["status"] for entry in record["trace"]["tool_calls"]] == ["invalid_arguments"]
    assert tools.ran == [] and record["trace"]["stop"] == "final"
    sent_back = server.body(1)["messages"]
    assert sent_back[1]["tool_calls"][0]["function"]["arguments"] == '{"sequence": '
    assert "JSON object" in sent_back[2]["content"]


def test_a_server_error_ends_the_episode_as_a_record(local_model):
    chat, _, _ = client((500, "boom"))
    episode = agent.Agent(chat, Tools().provider, limits(), agent.Budget(1.0), Clock())
    record = episode.run_item("abc123", SEQ, local_model, 0)
    assert record["trace"]["stop"] == "error" and record["error_type"] == "HTTPStatusError"
    assert record["result_type"] == "errored"


def test_an_unregistered_model_is_refused_before_anything_is_sent():
    chat, server, _ = client()
    episode = agent.Agent(chat, Tools().provider, limits(), agent.Budget(1.0), Clock())
    with pytest.raises(KeyError):
        episode.run_item("abc123", SEQ, MODEL, 0)
    assert server.requests == []


def test_the_judge_answers_directly_and_through_the_agent(local_model):
    chat, server, _ = client(completion(ANSWER), tool_request(), completion(ANSWER))
    tools = Tools()
    served = judge.Judge(chat, tools.provider, limits(), agent.Budget(1.0), clock=Clock())
    direct = served.run("direct", local_model, SEQ)
    assert (
        direct.stop == "final" and direct.p_fold == 0.8 and direct.cost_usd == 0.0 and direct.problems == []
    )
    body = server.body(0)
    assert "tools" not in body and "tool_choice" not in body
    assert body["messages"] == [{"role": "user", "content": __import__("foldrecall").prompts.render(SEQ)}]
    through = served.run("agent", local_model, SEQ)
    assert through.stop == "final" and through.p_fold == 0.8 and through.turns == 2
    assert [c.name for c in through.tool_calls] == ["plm_profile", "fold_confidence"]
    assert SECRET not in through.model_dump_json()


def test_a_priced_endpoint_is_held_by_the_caps():
    models.register("gateway/big-model", "gwbig", input_usd_per_mtok=1000.0, output_usd_per_mtok=1000.0)
    try:
        chat, server, _ = client()
        episode = agent.Agent(
            chat, Tools().provider, limits(per_item_cap_usd=0.01), agent.Budget(1.0), Clock()
        )
        record = episode.run_item("abc123", SEQ, "gateway/big-model", 0)
        assert record["trace"]["stop"] == "budget_exhausted" and server.requests == []
    finally:
        models.unregister("gateway/big-model")
