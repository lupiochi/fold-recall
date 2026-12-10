"""The HTTP service end to end through FastAPI's TestClient, on the synthetic cache of test_tools."""

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from test_tools import KNOWN, OTHER, UNCACHED, write_synthetic_cache  # noqa: E402

from foldrecall import llm, service, tools  # noqa: E402

TOKEN = "service-test-token-0123456789abcdef"


def no_key(key_file):
    raise AssertionError("no test in this file may build the API client or read a key file")


@pytest.fixture(autouse=True)
def no_judging_from_the_environment(tmp_path, monkeypatch):
    """Judging is off unless a test turns it on, and the key file can never be read from here."""
    for name in (service.TOKEN_ENV, service.REQUEST_CAP_ENV, service.GLOBAL_CAP_ENV, "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(service.KEY_FILE_ENV, str(tmp_path / "no_key_here"))
    monkeypatch.setattr(llm, "make_client", no_key)


@pytest.fixture()
def cache_path(tmp_path, monkeypatch):
    monkeypatch.delenv(tools.LIVE_ENV, raising=False)
    path = tmp_path / "tool_cache.json"
    write_synthetic_cache(path)
    yield path
    tools.configure(None)


@pytest.fixture()
def client(cache_path):
    with TestClient(service.create_app(cache_path=str(cache_path))) as c:
        yield c


def assert_error(r, status: int, code: str) -> dict:
    """Every error has the same shape and never carries a stack trace."""
    assert r.status_code == status, r.text
    body = r.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message", "details"}
    assert body["error"]["code"] == code and isinstance(body["error"]["message"], str)
    assert "Traceback" not in r.text and 'File "' not in r.text
    return body["error"]


def test_health_reports_cache_and_counts_requests(client):
    first = client.get("/health").json()
    assert first["status"] == "ok" and first["cache"] == {"available": True, "sequences": 20}
    assert first["live"] is False and first["requests"] == {"total": 0, "errors": 0}
    assert first["judge"] == {"enabled": False, "mode_available": ["direct", "agent"]}
    client.get("/tools")
    client.post("/profile", json={"sequence": "nope"})
    assert client.get("/health").json()["requests"] == {"total": 3, "errors": 1}


def test_tools_lists_both_descriptions(client):
    specs = {t["name"]: t for t in client.get("/tools").json()}
    assert specs["plm_profile"]["description"] == tools.PLM_DESCRIPTION
    assert specs["fold_confidence"]["description"] == tools.FOLD_DESCRIPTION
    assert specs["plm_profile"]["input_schema"]["properties"]["sequence"]["pattern"] == tools.SEQUENCE_PATTERN


def test_profile_returns_both_tool_outputs(client):
    for seq in (KNOWN, OTHER):
        r = client.post("/profile", json={"sequence": seq})
        assert r.status_code == 200
        want = json.loads(
            json.dumps({"plm_profile": tools.plm_profile(seq), "fold_confidence": tools.fold_confidence(seq)})
        )
        assert r.json() == want
        assert client.post("/profile", json={"sequence": seq}).json() == want  # deterministic


@pytest.mark.parametrize(
    "body",
    [
        {"sequence": KNOWN.lower()},
        {"sequence": KNOWN[:10] + "X" + KNOWN[11:]},
        {"sequence": KNOWN[:19]},
        {"sequence": "A" * 121},
        {"sequence": KNOWN, "item_id": "eefbc590821a"},
        {},
        {"sequence": 42},
        {"sequence": [KNOWN]},
        {"seq": KNOWN},
    ],
)
def test_invalid_requests_are_refused_with_one_error_shape(client, body):
    err = assert_error(client.post("/profile", json=body), 422, "invalid_request")
    assert err["details"] and all(set(d) == {"loc", "msg", "type"} for d in err["details"])


def test_malformed_json_is_refused(client):
    r = client.post("/profile", content=b"{not json", headers={"content-type": "application/json"})
    assert_error(r, 422, "invalid_request")


def test_uncached_sequence_is_a_404_with_a_reason(client):
    err = assert_error(client.post("/profile", json={"sequence": UNCACHED}), 404, "not_cached")
    assert "no precomputed result" in err["message"]


def test_oversized_bodies_are_refused_before_parsing(client):
    big = json.dumps({"sequence": KNOWN, "pad": "A" * (service.MAX_BODY_BYTES + 10)}).encode()
    assert_error(
        client.post("/profile", content=big, headers={"content-type": "application/json"}),
        413,
        "payload_too_large",
    )

    def chunks():
        for _ in range(10):
            yield b"A" * (service.MAX_BODY_BYTES // 4)

    assert_error(
        client.post("/profile", content=chunks(), headers={"content-type": "application/json"}),
        413,
        "payload_too_large",
    )


def test_judge_is_off_by_default_and_validates_when_on(cache_path, monkeypatch):
    # The full behaviour of /judge is in test_judge.py; here: off by default, and the same strict validation.
    ok = {"sequence": KNOWN, "mode": "direct", "model": "claude-opus-5-5"}
    bad = [
        {**ok, "mode": "oracle"},
        {**ok, "label": "broken"},
        {**ok, "model": "a b"},
        {**ok, "model": "claude-opus-9"},
        {**ok, "sequence": KNOWN.lower()},
    ]
    with TestClient(service.create_app(cache_path=str(cache_path))) as c:
        for body in (ok, *bad):
            err = assert_error(c.post("/judge", json=body), 403, "judge_disabled")
            assert "token" in err["message"]
    monkeypatch.setenv(service.TOKEN_ENV, TOKEN)
    with TestClient(service.create_app(cache_path=str(cache_path))) as c:
        assert c.get("/health").json()["judge"]["enabled"] is True
        for body in bad:
            r = c.post("/judge", json=body, headers={"Authorization": f"Bearer {TOKEN}"})
            assert_error(r, 422, "invalid_request")
            assert TOKEN not in r.text


def test_unknown_routes_and_methods_use_the_error_shape(client):
    assert_error(client.get("/nowhere"), 404, "not_found")
    assert_error(client.get("/profile"), 405, "method_not_allowed")


def test_a_crash_says_only_internal_error(cache_path, monkeypatch):
    def boom(sequence):
        raise RuntimeError("secret detail 7f3a")

    monkeypatch.setattr(tools, "plm_profile", boom)
    with TestClient(service.create_app(cache_path=str(cache_path)), raise_server_exceptions=False) as c:
        r = c.post("/profile", json={"sequence": KNOWN})
        err = assert_error(r, 500, "internal_error")
        assert err["message"] == "internal error" and "7f3a" not in r.text
        assert c.get("/health").json()["requests"] == {"total": 1, "errors": 1}


def test_missing_cache_is_a_503_and_no_path_leaks(tmp_path):
    with TestClient(service.create_app(cache_path=str(tmp_path / "absent.json"))) as c:
        r = c.post("/profile", json={"sequence": KNOWN})
        assert_error(r, 503, "cache_unavailable")
        health = c.get("/health")
        assert health.json()["cache"] == {"available": False, "sequences": 0}
        for resp in (r, health, c.get("/tools")):
            assert str(tmp_path) not in resp.text
    tools.configure(None)
