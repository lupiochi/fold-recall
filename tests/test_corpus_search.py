"""Offline tests of the infini-gram client and the window arithmetic. No network: httpx.MockTransport only."""

import json

import httpx
import pytest

from foldrecall import corpus_search as cs

INDEX = "v4_test_llama"


class FakeClock:
    """A clock that only moves when the client sleeps, so pacing and backoff are exact and instant."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _ok(count=3, **extra):
    return httpx.Response(200, json={"count": count, "approx": False, "latency": 1.5, **extra})


def _client(handler, tmp_path=None, clock=None, **kwargs):
    clock = clock or FakeClock()
    kwargs.setdefault("rate", 2.0)  # the ceiling, so backoff sleeps are not mixed with pacing sleeps
    cache = None if tmp_path is None else tmp_path / "cache.jsonl"
    return cs.InfiniGramClient(
        cache, transport=httpx.MockTransport(handler), clock=clock.clock, sleep=clock.sleep, **kwargs
    ), clock


def test_payload_shape_and_headers():
    seen = []

    def handler(request):
        seen.append(request)
        return _ok(7, tokens=["▁M", "Q"], token_ids=[341, 29984])

    client, _ = _client(handler)
    out = client.count(cs.Query(INDEX, text="MQ"))
    out_ids = client.count(cs.Query(INDEX, ids=(29984, 6545)))
    assert [r.method for r in seen] == ["POST", "POST"]
    assert str(seen[0].url) == cs.API_URL
    assert json.loads(seen[0].content) == {"index": INDEX, "query_type": "count", "query": "MQ"}
    assert json.loads(seen[1].content) == {"index": INDEX, "query_type": "count", "query_ids": [29984, 6545]}
    agent = seen[0].headers["user-agent"]
    assert agent == cs.USER_AGENT and "@" not in agent
    assert out.ok and out.count == 7 and out.approx is False and out.tokens == ["▁M", "Q"]
    assert out_ids.count == 7 and out_ids.query_ids == [29984, 6545]


def test_cnt_field_is_accepted():
    client, _ = _client(lambda request: httpx.Response(200, json={"cnt": 4, "approx": True}))
    out = client.count(cs.Query(INDEX, text="MQIF"))
    assert out.count == 4 and out.approx is True


def test_empty_queries_are_refused():
    # the service answers an empty query with the corpus size; it must never be sent
    for bad in ("", "   ", "\n"):
        with pytest.raises(ValueError):
            cs.Query(INDEX, text=bad)
    with pytest.raises(ValueError):
        cs.Query(INDEX, ids=())
    with pytest.raises(ValueError):
        cs.Query(INDEX)
    with pytest.raises(ValueError):
        cs.Query(INDEX, text="A", ids=(1,))


def test_cache_key_depends_on_index_and_form():
    keys = {
        cs.Query(INDEX, text="MQIF").key,
        cs.Query(INDEX, text="\nMQIF").key,
        cs.Query("v4_other", text="MQIF").key,
        cs.Query(INDEX, ids=(1, 2)).key,
    }
    assert len(keys) == 4
    assert cs.Query(INDEX, ids=(1, 2)).key == cs.Query(INDEX, ids=(1, 2)).key


def test_cache_hit_sends_nothing_and_survives_a_restart(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return _ok(5)

    client, _ = _client(handler, tmp_path)
    first = client.count(cs.Query(INDEX, text="MQIF"))
    second = client.count(cs.Query(INDEX, text="MQIF"))
    assert len(calls) == 1 and client.requests_sent == 1 and client.cache_hits == 1
    assert not first.cached and second.cached and second.count == 5
    again, _ = _client(handler, tmp_path)
    assert again.count(cs.Query(INDEX, text="MQIF")).count == 5
    assert len(calls) == 1 and again.requests_sent == 0


def test_truncated_cache_line_is_skipped(tmp_path):
    client, _ = _client(lambda request: _ok(2), tmp_path)
    client.count(cs.Query(INDEX, text="MQIF"))
    with (tmp_path / "cache.jsonl").open("a") as handle:
        handle.write('{"key": "abc", "cou')
    again, _ = _client(lambda request: _ok(2), tmp_path)
    assert again.bad_cache_lines == 1 and len(again.cache) == 1
    again.count(cs.Query(INDEX, text="CCCC"))  # appended after the cut line, not onto it
    third, _ = _client(lambda request: _ok(2), tmp_path)
    assert third.bad_cache_lines == 1 and len(third.cache) == 2


def test_pacing_with_a_fake_clock():
    client, clock = _client(lambda request: _ok(1), rate=2.0)
    for text in ("AAAA", "CCCC", "DDDD"):
        client.count(cs.Query(INDEX, text=text))
    assert clock.sleeps == [pytest.approx(0.5), pytest.approx(0.5)]
    with pytest.raises(ValueError):
        _client(lambda request: _ok(1), rate=5.0)


def test_pacing_does_not_sleep_when_time_has_passed():
    client, clock = _client(lambda request: _ok(1), rate=2.0)
    client.count(cs.Query(INDEX, text="AAAA"))
    clock.now += 3.0
    client.count(cs.Query(INDEX, text="CCCC"))
    assert clock.sleeps == []


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_retry_on_429_and_5xx_then_success(status):
    replies = [httpx.Response(status, text="busy"), _ok(9)]
    client, clock = _client(lambda request: replies.pop(0), backoff_s=2.0)
    out = client.count(cs.Query(INDEX, text="MQIF"))
    assert out.ok and out.count == 9 and out.attempts == 2 and client.requests_sent == 2
    assert 2.0 in clock.sleeps


def test_retry_after_header_is_honoured():
    replies = [httpx.Response(429, headers={"Retry-After": "7"}), _ok(1)]
    client, clock = _client(lambda request: replies.pop(0), backoff_s=1.0)
    client.count(cs.Query(INDEX, text="MQIF"))
    assert 7.0 in clock.sleeps


def test_retry_on_network_error():
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            raise httpx.ConnectError("refused", request=request)
        return _ok(4)

    client, _ = _client(handler)
    out = client.count(cs.Query(INDEX, text="MQIF"))
    assert out.ok and out.count == 4 and out.attempts == 2


def test_exhausted_retries_are_an_error_not_a_zero(tmp_path):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    client, clock = _client(handler, tmp_path, max_retries=3, backoff_s=1.0, max_backoff_s=3.0)
    out = client.count(cs.Query(INDEX, text="MQIF"))
    assert out.count is None and not out.ok and out.transient and out.attempts == 4
    assert "ReadTimeout" in out.error and client.requests_sent == 4
    backoffs = [s for s in clock.sleeps if s >= 1.0]
    assert backoffs == [1.0, 2.0, 3.0]  # doubling, capped, none after the last attempt
    # transient failures are not cached: a later run asks again
    assert out.key not in client.cache and not (tmp_path / "cache.jsonl").exists()


def test_api_error_is_recorded_without_retry_and_cached(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400, json={"error": "[Flask] Invalid index: v4_nope"})

    client, _ = _client(handler, tmp_path)
    out = client.count(cs.Query("v4_nope", text="MQIF"))
    assert out.count is None and "Invalid index" in out.error and not out.transient and len(calls) == 1
    assert client.count(cs.Query("v4_nope", text="MQIF")).cached and len(calls) == 1


def test_default_rate_is_one_request_every_four_seconds():
    clock = FakeClock()
    client = cs.InfiniGramClient(
        None, transport=httpx.MockTransport(lambda request: _ok(1)), clock=clock.clock, sleep=clock.sleep
    )
    client.count(cs.Query(INDEX, text="AAAA"))
    client.count(cs.Query(INDEX, text="CCCC"))
    assert client.rate == cs.DEFAULT_RATE and clock.sleeps == [pytest.approx(4.0)]


def test_refusal_stops_the_run_at_once_and_is_not_cached(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(403, json={"message": "Forbidden"})

    client, _ = _client(handler, tmp_path)
    with pytest.raises(cs.ServiceRefused, match="403"):
        client.count(cs.Query(INDEX, text="MQIF"))
    assert len(calls) == 1 and not client.cache and not (tmp_path / "cache.jsonl").exists()


def test_consecutive_failures_stop_the_run():
    client, _ = _client(lambda request: httpx.Response(502), max_retries=0, max_consecutive_errors=3)
    assert client.count(cs.Query(INDEX, text="AAAA")).error
    assert client.count(cs.Query(INDEX, text="CCCC")).error
    with pytest.raises(cs.ServiceRefused, match="3 queries in a row"):
        client.count(cs.Query(INDEX, text="DDDD"))


def test_a_success_resets_the_failure_count():
    replies = [httpx.Response(502), _ok(1), httpx.Response(502), httpx.Response(502), _ok(1)]
    client, _ = _client(lambda request: replies.pop(0), max_retries=0, max_consecutive_errors=3)
    outs = [client.count(cs.Query(INDEX, text=t)) for t in ("AAAA", "CCCC", "DDDD", "EEEE", "FFFF")]
    assert [o.ok for o in outs] == [False, True, False, False, True]


def test_unreusable_cached_errors_are_asked_again(tmp_path):
    query = cs.Query(INDEX, text="MQIF")
    old = cs.Outcome(
        key=query.key,
        index=INDEX,
        query="MQIF",
        query_ids=None,
        count=None,
        approx=None,
        tokens=None,
        token_ids=None,
        error="http 403 without an error message",
        transient=False,
        status=403,
        attempts=1,
        latency_ms=None,
        at="then",
    )
    (tmp_path / "cache.jsonl").write_text(json.dumps(old.record()) + "\n")
    calls = []

    def handler(request):
        calls.append(request)
        return _ok(6)

    client, _ = _client(handler, tmp_path)
    assert client.ignored_cache_errors == 1
    assert client.count(query).count == 6 and len(calls) == 1


def test_error_key_in_a_200_reply_is_an_error():
    client, _ = _client(lambda request: httpx.Response(200, json={"error": "query too long", "count": 0}))
    out = client.count(cs.Query(INDEX, text="MQIF"))
    assert out.count is None and "query too long" in out.error


def test_reply_without_a_count_is_an_error_and_not_cached(tmp_path):
    client, _ = _client(lambda request: httpx.Response(200, json={"approx": False}), tmp_path)
    out = client.count(cs.Query(INDEX, text="MQIF"))
    assert out.count is None and out.transient and out.key not in client.cache


def test_budget_is_enforced():
    client, _ = _client(lambda request: _ok(1), max_requests=2)
    client.count(cs.Query(INDEX, text="AAAA"))
    client.count(cs.Query(INDEX, text="CCCC"))
    client.count(cs.Query(INDEX, text="AAAA"))  # cached: free
    with pytest.raises(cs.BudgetExceeded):
        client.count(cs.Query(INDEX, text="DDDD"))


def test_letter_windows():
    assert cs.letter_windows(10, 4) == [(i, i + 4) for i in range(7)]
    assert cs.letter_windows(10, 4, stride=3) == [(0, 4), (3, 7), (6, 10)]
    assert cs.letter_windows(10, 4, stride=4) == [(0, 4), (4, 8), (6, 10)]  # the end is always covered
    assert cs.letter_windows(10, 10, stride=5) == [(0, 10)]
    assert cs.letter_windows(3, 4) == []
    with pytest.raises(ValueError):
        cs.letter_windows(10, 0)


def test_surface_forms():
    assert cs.surface("MQIF", "text") == "MQIF"
    assert cs.surface("MQIF", "newline") == "\nMQIF"
    with pytest.raises(ValueError):
        cs.surface("MQIF", "ids")


def test_token_letter_spans():
    assert cs.token_letter_spans(["MQ", "IF", "V", "KTL"]) == [(0, 2), (2, 4), (4, 5), (5, 8)]
    for bad in (["▁M", "Q"], ["<0x0A>", "MQ"], [""]):
        with pytest.raises(ValueError):
            cs.token_letter_spans(bad)


def _newline_outcome(tokens, ids):
    return cs.Outcome(
        key="k",
        index=INDEX,
        query="\n" + "".join(tokens),
        query_ids=None,
        count=0,
        approx=False,
        tokens=[cs.NEWLINE_TOKEN, *tokens],
        token_ids=[13, *ids],
        error=None,
        transient=False,
        status=200,
        attempts=1,
        latency_ms=1.0,
        at="now",
    )


def test_run_tokenisation_and_interior_spans():
    tokens = ["MQ", "IF", "V", "K", "T", "LT", "G", "K"]  # MQIFVKTLTGK, 11 letters
    ids = [101, 102, 103, 104, 105, 106, 107, 108]
    got_ids, spans = cs.run_tokenisation("MQIFVKTLTGK", _newline_outcome(tokens, ids))
    assert got_ids == ids
    assert spans == [(0, 2), (2, 4), (4, 5), (5, 6), (6, 7), (7, 9), (9, 10), (10, 11)]
    # window [0, 8): tokens wholly inside are 0..5, the first is dropped by the margin -> IF V K T
    assert cs.interior_span(ids, spans, 0, 8) == ((102, 103, 104, 105), 2, 7)
    # window [3, 11): token 1 (IF, letters 2-4) straddles the edge; the last token is dropped by the margin
    assert cs.interior_span(ids, spans, 3, 11) == ((103, 104, 105, 106, 107), 4, 10)
    assert cs.interior_span(ids, spans, 0, 8, margin=0) == ((101, 102, 103, 104, 105), 0, 7)
    assert cs.interior_span(ids, spans, 0, 4) is None  # only IF is left
    with pytest.raises(ValueError):
        cs.run_tokenisation("MQIFVKTLTGA", _newline_outcome(tokens, ids))


def test_longest_covered():
    assert cs.longest_covered([]) == 0
    assert cs.longest_covered([(0, 8), (4, 12), (20, 28)]) == 12
    assert cs.longest_covered([(0, 8), (8, 16)]) == 16  # touching windows join
    assert cs.longest_covered([(20, 30), (0, 5), (3, 6)]) == 10


def test_summarise_hand_example():
    W = cs.WindowResult
    results = [
        W("text", 8, 0, 8, 0, 8, "a", 5, None),
        W("text", 8, 4, 12, 4, 12, "b", 0, None),
        W("text", 8, 8, 16, 8, 16, "c", 3, None),
        W("text", 8, 12, 20, 12, 20, "d", None, "http 503"),
        W("ids", 8, 0, 8, 2, 7, None, None, None, skipped="fewer than 2 interior tokens"),
        W("ids", 8, 4, 12, 5, 11, "e", 0, None),
    ]
    rows = {(r["form"], r["w"]): r for r in cs.summarise(results)}
    text = rows[("text", 8)]
    assert (text["n_windows"], text["n_counted"], text["n_error"], text["n_nonzero"]) == (4, 3, 1, 2)
    assert text["frac_nonzero"] == pytest.approx(2 / 3)
    assert text["max_count"] == 5 and text["median_count"] == 3 and text["longest_covered"] == 16
    ids = rows[("ids", 8)]
    assert (ids["n_counted"], ids["n_skipped"], ids["frac_nonzero"], ids["longest_covered"]) == (1, 1, 0.0, 0)


def test_search_sequence_end_to_end():
    seq = "MQIFVKTLTGKT"  # 12 letters
    tokens = ["MQ", "IF", "V", "K", "T", "LT", "G", "K", "T"]
    ids = [101, 102, 103, 104, 105, 106, 107, 108, 109]
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        if body.get("query") == "\n" + seq:
            return _ok(0, tokens=[cs.NEWLINE_TOKEN, *tokens], token_ids=[13, *ids])
        if "query_ids" in body:
            return _ok(11 if 102 in body["query_ids"] else 0)  # IF, letters 2-4
        if body.get("query") == "MQIFVKTL":
            return httpx.Response(503)
        return _ok(2 if body["query"].startswith("M") or body["query"].startswith("\nM") else 0)

    client, _ = _client(handler, max_retries=0)
    found = cs.search_sequence(client, INDEX, seq, windows=(8,), stride=4)
    assert found.full_text.count == 2 and found.full_newline.count == 0 and found.tokenisation_error is None
    by = {(r.form, r.start): r for r in found.windows}
    assert sorted({r.start for r in found.windows}) == [0, 4]
    assert by[("text", 0)].error and by[("text", 0)].count is None  # 503, no retries: an error
    assert by[("newline", 0)].count == 2 and by[("text", 4)].count == 0
    assert by[("ids", 0)].count == 11 and (by[("ids", 0)].q_start, by[("ids", 0)].q_end) == (2, 7)
    assert by[("ids", 4)].count == 0 and (by[("ids", 4)].q_start, by[("ids", 4)].q_end) == (4, 11)
    rows = {(r["form"], r["w"]): r for r in cs.summarise(found.windows)}
    assert rows[("text", 8)]["n_error"] == 1 and rows[("text", 8)]["n_counted"] == 1
    assert len(sent) == 2 + 2 + 2 + 2  # two whole-sequence queries, two windows in each of three forms


def test_search_sequence_refuses_non_protein():
    client, _ = _client(lambda request: _ok(1))
    with pytest.raises(ValueError):
        cs.search_sequence(client, INDEX, "MQIF VK")
    with pytest.raises(ValueError):
        cs.search_sequence(client, INDEX, "MQIF", forms=("space",))
