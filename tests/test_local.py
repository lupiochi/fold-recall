"""The service with a self-served model behind /judge, offline: the model server is a function on httpx's
in-memory transport, the tools read the synthetic table of test_tools, and no key file outside the test's own
folder is touched.
"""

import json
import os

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
pytest.importorskip("langgraph")
from fastapi.testclient import TestClient  # noqa: E402
from test_service import assert_error  # noqa: E402
from test_tools import KNOWN, write_synthetic_cache  # noqa: E402

from foldrecall import llm, local, models, service, tools  # noqa: E402

TOKEN = "local-test-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
BASE = "http://model.test/v1"
MODEL = "Qwen/Qwen3-4B"
KEY = "sk-local-SECRET-0000-not-a-real-key"
SECRET = "SECRET-DRAFT p_fold 0.01"
ENV = {local.BASE_URL_ENV: BASE, local.MODEL_ENV: MODEL}


def answer_for(seq, p=0.7):
    n = len(seq)
    return f'I reason about it.\n{{"p_fold": {p}, "ss": "{"C" * n}", "contacts": [[2, {n}, 0.6]]}}'


def completion(content, calls=None, finish="stop", model=MODEL):
    message = {"role": "assistant", "content": content, "reasoning_content": SECRET}
    if calls:
        message["tool_calls"] = [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            for i, (name, arguments) in enumerate(calls)
        ]
    return {
        "id": "chatcmpl-1",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 800, "completion_tokens": 200},
    }


class Server:
    def __init__(self, *script):
        self.script = list(script)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        nxt = self.script.pop(0)
        status, payload = nxt if isinstance(nxt, tuple) else (200, nxt)
        return httpx.Response(status, json=payload)

    def body(self, index=-1):
        return json.loads(self.requests[index].content)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in list(os.environ):
        if name.startswith("FOLDRECALL_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv(service.TOKEN_ENV, TOKEN)
    yield
    for spec in models.added():
        models.unregister(spec.model)
    tools.configure(None)


@pytest.fixture()
def serve(tmp_path):
    def start(*script, **overrides):
        cache = tmp_path / "tool_cache.json"
        write_synthetic_cache(cache)
        server = Server(*script)
        settings = local.settings_from_env({**ENV, **overrides})
        app = local.create_app(settings, cache_path=str(cache), transport=httpx.MockTransport(server))
        return TestClient(app), server

    return start


# ------------------------------------------------------------------------------------------- settings


def test_the_two_required_settings_and_the_defaults():
    settings = local.settings_from_env(ENV)
    assert (settings.base_url, settings.model, settings.tag) == (BASE, MODEL, "qwen34b")
    assert settings.key_file is None and settings.extra_body == {}
    assert (settings.max_tokens, settings.timeout_s) == (local.DEFAULT_MAX_TOKENS, local.DEFAULT_TIMEOUT_S)
    assert (settings.input_usd_per_mtok, settings.output_usd_per_mtok) == (0.0, 0.0)
    assert settings.request_cap_usd == service.DEFAULT_REQUEST_CAP_USD
    for missing in (local.BASE_URL_ENV, local.MODEL_ENV):
        with pytest.raises(ValueError, match=missing):
            local.settings_from_env({k: v for k, v in ENV.items() if k != missing})


@pytest.mark.parametrize(
    "model, tag",
    [
        ("Qwen/Qwen3-8B", "qwen38b"),
        ("qwen3:4b", "qwen34b"),
        ("allenai/OLMo-2-1124-7B-Instruct", "olmo211247bi"),
        ("m", "m"),
    ],
)
def test_the_default_tag_is_made_of_the_models_own_letters_and_digits(model, tag):
    assert local.default_tag(model) == tag


def test_every_setting_is_read():
    settings = local.settings_from_env(
        {
            **ENV,
            local.TAG_ENV: "q3x4b",
            local.KEY_FILE_ENV: "/somewhere/key",
            local.MAX_TOKENS_ENV: "2048",
            local.EXTRA_BODY_ENV: '{"temperature": 0, "chat_template_kwargs": {"enable_thinking": false}}',
            local.TIMEOUT_ENV: "45",
            local.INPUT_PRICE_ENV: "0.5",
            local.OUTPUT_PRICE_ENV: "1.5",
            service.REQUEST_CAP_ENV: "0.1",
            service.GLOBAL_CAP_ENV: "3",
        }
    )
    assert settings.tag == "q3x4b" and settings.key_file == "/somewhere/key" and settings.max_tokens == 2048
    assert settings.extra_body == {"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    assert (settings.timeout_s, settings.input_usd_per_mtok, settings.output_usd_per_mtok) == (45.0, 0.5, 1.5)
    assert (settings.request_cap_usd, settings.global_cap_usd) == (0.1, 3.0)


@pytest.mark.parametrize(
    "name, value",
    [
        (local.EXTRA_BODY_ENV, "{not json"),
        (local.EXTRA_BODY_ENV, "[1, 2]"),
        (local.MAX_TOKENS_ENV, "0"),
        (local.MAX_TOKENS_ENV, "10.5"),
        (local.MAX_TOKENS_ENV, "many"),
        (local.TIMEOUT_ENV, "-3"),
        (local.INPUT_PRICE_ENV, "-1"),
        (local.OUTPUT_PRICE_ENV, "nan"),
        (service.GLOBAL_CAP_ENV, "0"),
        (service.REQUEST_CAP_ENV, "inf"),
    ],
)
def test_a_bad_setting_names_its_variable_and_not_its_value(name, value):
    with pytest.raises(ValueError) as err:
        local.settings_from_env({**ENV, name: value})
    assert name in str(err.value) and value not in str(err.value)


# ------------------------------------------------------------------------------------------- key file


def test_a_key_file_must_be_private_and_hold_one_key(tmp_path):
    path = tmp_path / "key"
    path.write_text(KEY + "\n")
    path.chmod(0o644)
    with pytest.raises(llm.HarnessError, match="readable by group or others") as err:
        local.read_key(path)
    assert KEY not in str(err.value)
    path.chmod(0o600)
    assert local.read_key(path) == KEY
    path.write_text(f"{KEY} {KEY}")
    with pytest.raises(llm.HarnessError, match="exactly one key") as err:
        local.read_key(path)
    assert KEY not in str(err.value)
    with pytest.raises(llm.HarnessError, match="cannot be read"):
        local.read_key(tmp_path / "missing")
    with pytest.raises(llm.HarnessError, match="not a regular file"):
        local.read_key(tmp_path)


def test_the_key_goes_to_the_model_server_and_nowhere_else(serve, tmp_path):
    path = tmp_path / "key"
    path.write_text(KEY)
    path.chmod(0o600)
    client, server = serve(completion(answer_for(KNOWN)), **{local.KEY_FILE_ENV: str(path)})
    response = client.post("/judge", json={"sequence": KNOWN, "mode": "direct", "model": MODEL}, headers=AUTH)
    assert response.status_code == 200 and KEY not in response.text
    assert server.requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in json.dumps(client.app.state.local_model)


# ------------------------------------------------------------------------------------------- the app


def test_a_direct_answer_from_the_self_served_model(serve):
    client, server = serve(
        completion(answer_for(KNOWN)),
        **{local.EXTRA_BODY_ENV: '{"temperature": 0}', local.MAX_TOKENS_ENV: "2048"},
    )
    response = client.post("/judge", json={"sequence": KNOWN, "mode": "direct", "model": MODEL}, headers=AUTH)
    assert response.status_code == 200
    result = response.json()
    assert (result["mode"], result["model"], result["stop"], result["turns"]) == ("direct", MODEL, "final", 1)
    assert result["p_fold"] == 0.7 and result["p_fold_ok"] and result["problems"] == []
    assert result["cost_usd"] == 0.0 and result["spent_total_usd"] == 0.0
    assert SECRET not in response.text
    request = server.requests[0]
    assert request.url.path == "/v1/chat/completions" and "authorization" not in request.headers
    body = server.body()
    assert body["model"] == MODEL and body["max_tokens"] == 2048 and body["temperature"] == 0
    assert "tools" not in body and len(body["messages"]) == 1


def test_an_agent_answer_runs_the_real_tools(serve):
    asks = completion(
        "Let me look.",
        [("plm_profile", {"sequence": KNOWN}), ("fold_confidence", {"sequence": KNOWN})],
        finish="tool_calls",
    )
    client, server = serve(asks, completion(answer_for(KNOWN, 0.3)))
    response = client.post("/judge", json={"sequence": KNOWN, "mode": "agent", "model": MODEL}, headers=AUTH)
    assert response.status_code == 200
    result = response.json()
    assert (result["stop"], result["turns"], result["p_fold"]) == ("final", 2, 0.3)
    assert [(c["name"], c["status"]) for c in result["tool_calls"]] == [
        ("plm_profile", "ok"),
        ("fold_confidence", "ok"),
    ]
    sent = server.body(1)["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool"]
    assert json.loads(sent[2]["content"])["length"] == len(KNOWN)
    assert SECRET not in response.text and SECRET not in server.requests[1].content.decode()


def test_the_service_rules_still_hold(serve):
    client, server = serve()
    body = {"sequence": KNOWN, "mode": "direct", "model": MODEL}
    assert_error(client.post("/judge", json=body), 401, "unauthorized")
    assert_error(
        client.post("/judge", json={**body, "model": "Qwen/Qwen3-8B"}, headers=AUTH), 422, "invalid_request"
    )
    assert client.get("/health").json()["judge"]["enabled"] is True
    names = client.get("/openapi.json").json()["components"]["schemas"]["JudgeRequest"]["properties"]["model"]
    assert MODEL in names["enum"] and "claude-opus-5-5" in names["enum"]
    assert server.requests == []


def test_a_model_server_that_is_down_is_a_result_not_a_crash(serve):
    client, _ = serve((503, {"error": "loading"}))
    response = client.post("/judge", json={"sequence": KNOWN, "mode": "direct", "model": MODEL}, headers=AUTH)
    assert response.status_code == 200
    result = response.json()
    assert result["stop"] == "error" and result["p_fold"] is None and "loading" not in response.text


def test_a_model_registered_after_the_service_was_imported_is_accepted_and_removed_again(serve):
    client, _ = serve(completion(answer_for(KNOWN)))
    body = {"sequence": KNOWN, "mode": "direct", "model": MODEL}
    assert client.post("/judge", json=body, headers=AUTH).status_code == 200
    models.unregister(MODEL)
    assert_error(client.post("/judge", json=body, headers=AUTH), 422, "invalid_request")


@pytest.mark.parametrize(
    "overrides",
    [
        {local.MODEL_ENV: "claude-opus-5-5"},
        {local.TAG_ENV: "o55"},
        {local.TAG_ENV: "bad_tag"},
        {local.BASE_URL_ENV: "model.test/v1"},
    ],
)
def test_what_cannot_be_served(serve, overrides):
    with pytest.raises(ValueError):
        serve(**overrides)
