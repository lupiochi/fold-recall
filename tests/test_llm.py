"""Tests of the batch harness. No test here reaches the network or reads a real key.

Two kinds of stand-in are used: a small hand-written client that mimics only the SDK calls the harness makes
(its return values are built by validating plain dicts against the real SDK classes, so a wrong field name
fails here), and, for one end-to-end pass, the real SDK client wired to an in-memory transport.
"""

import importlib.util
import json
import pathlib
import re

import anthropic
import pytest
from anthropic.types import Message, Usage
from anthropic.types.messages import MessageBatch, MessageBatchIndividualResponse

from foldrecall import llm, prompts

FAKE_KEY = "sk-ant-FAKE-0000-not-a-real-key-0000"
FABLE, OPUS, SONNET = "claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5"
SEQ = "MKVLAAGIVGLLRPDEFTWY" * 2
ITEMS = [(f"{i:012x}", SEQ[i:] + SEQ[:i]) for i in range(1, 7)]
ANSWER = 'Reasoning.\n{"p_fold": 0.8, "ss": "' + "H" * 40 + '", "contacts": [[3, 30, 0.9]]}'
SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "steps" / "llm_run.py"


# ---------------------------------------------------------------------------------------------- fakes


def _usage(n_in=400, n_out=3000, thinking=2500, tier="batch"):
    usage = {"input_tokens": n_in, "output_tokens": n_out, "service_tier": tier}
    if thinking is not None:
        usage["output_tokens_details"] = {"thinking_tokens": thinking}
    return usage


def _message(model, text=ANSWER, stop_reason="end_turn", usage=None, stop_details=None):
    content = []
    if stop_reason != "refusal":
        content = [
            {"type": "thinking", "thinking": '{"p_fold": 0.01} secret draft', "signature": "sig"},
            {"type": "text", "text": text[:10]},
            {"type": "text", "text": text[10:]},
        ]
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "stop_details": stop_details,
        "usage": usage or _usage(),
    }


def _succeeded(model, **kwargs):
    return {"type": "succeeded", "message": _message(model, **kwargs)}


def _errored(kind="invalid_request_error", message="max_tokens: too large"):
    return {
        "type": "errored",
        "error": {"type": "error", "request_id": "req_01", "error": {"type": kind, "message": message}},
    }


def _batch(batch_id, status, n, ended=False):
    counts = {
        "processing": 0 if ended else n,
        "succeeded": n if ended else 0,
        "errored": 0,
        "canceled": 0,
        "expired": 0,
    }
    return MessageBatch.model_validate(
        {
            "id": batch_id,
            "type": "message_batch",
            "processing_status": status,
            "request_counts": counts,
            "created_at": "2026-12-08T10:00:00Z",
            "expires_at": "2026-12-09T10:00:00Z",
            "ended_at": "2026-12-08T11:00:00Z" if ended else None,
            "archived_at": None,
            "cancel_initiated_at": None,
            "results_url": f"https://api.anthropic.com/v1/messages/batches/{batch_id}/results"
            if ended
            else None,
        }
    )


class FakeStream:
    def __init__(self, message):
        self._message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._message


class FakeBatches:
    def __init__(self, owner):
        self.owner = owner

    def create(self, *, requests):
        owner = self.owner
        owner.create_calls += 1
        if owner.fail_create_on == owner.create_calls:
            raise RuntimeError(f"connection reset while sending Authorization: Bearer {FAKE_KEY}")
        batch_id = f"msgbatch_{len(owner.batches) + 1:03d}"
        owner.batches[batch_id] = json.loads(json.dumps(list(requests)))
        return _batch(batch_id, "in_progress", len(owner.batches[batch_id]))

    def retrieve(self, message_batch_id):
        owner = self.owner
        owner.retrieve_calls.append(message_batch_id)
        ended = message_batch_id in owner.ended
        return _batch(
            message_batch_id,
            "ended" if ended else "in_progress",
            len(owner.batches[message_batch_id]),
            ended=ended,
        )

    def results(self, message_batch_id):
        owner = self.owner
        if message_batch_id in owner.broken_results:
            raise RuntimeError(f"results are gone; request carried {FAKE_KEY}")
        lines = [
            MessageBatchIndividualResponse.model_validate(
                {"custom_id": request["custom_id"], "result": owner.responder(request)}
            )
            for request in owner.batches[message_batch_id]
        ]
        return iter(reversed(lines))  # the API does not promise request order


class FakeMessages:
    def __init__(self, owner):
        self.owner = owner
        self.batches = FakeBatches(owner)

    def stream(self, **params):
        self.owner.stream_calls.append(params)
        if self.owner.fail_stream:
            raise RuntimeError(f"stream broke; header {FAKE_KEY}")
        return FakeStream(
            Message.model_validate(
                _message(params["model"], usage=_usage(tier="standard"), stop_reason=self.owner.stream_stop)
            )
        )


class FakeClient:
    """Only what the harness touches: api_key, with_options, messages.batches.*, messages.stream."""

    def __init__(self):
        self.api_key = FAKE_KEY
        self.batches = {}
        self.ended = set()
        self.broken_results = set()
        self.create_calls = 0
        self.fail_create_on = None
        self.retrieve_calls = []
        self.stream_calls = []
        self.fail_stream = False
        self.stream_stop = "end_turn"
        self.options = []
        self.responder = lambda request: _succeeded(request["params"]["model"])
        self.messages = FakeMessages(self)

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    def end_all(self):
        self.ended = set(self.batches)


def _requests(models=(OPUS,), items=ITEMS, replicates=(1,), max_tokens=8000, kind="main"):
    return [
        llm.build_request(item_id, seq, model, replicate, max_tokens, kind=kind)
        for model in models
        for replicate in replicates
        for item_id, seq in items
    ]


def _submit(client, tmp_path, requests=None, name="pilot", cap=100.0, **kwargs):
    return llm.submit(client, requests or _requests(), name, tmp_path, cap, 500, 4000, **kwargs)


def _files_text(folder):
    return "".join(p.read_text() for p in pathlib.Path(folder).rglob("*") if p.is_file())


# ----------------------------------------------------------------------------------------------- cost


def test_prices_are_the_registered_standard_prices():
    assert llm.PRICES == {
        FABLE: {"input": 8.0, "output": 40.0},
        OPUS: {"input": 4.0, "output": 20.0},
        SONNET: {"input": 2.0, "output": 10.0},
    }
    assert llm.BATCH_DISCOUNT == 0.5


def test_cost_matches_hand_computed_numbers():
    # opus: 1000 in at $4/M = 0.004, 2000 out at $20/M = 0.040; batch halves the sum
    assert llm.cost(OPUS, {"input_tokens": 1000, "output_tokens": 2000}) == pytest.approx(0.022)
    assert llm.cost(OPUS, {"input_tokens": 1000, "output_tokens": 2000}, batch=False) == pytest.approx(0.044)
    # fable: one million in ($8) and one million out ($40), batch -> $24
    assert llm.cost(FABLE, {"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == pytest.approx(24.0)
    # sonnet: 500 in = 0.001, 1500 out = 0.015 -> 0.016, batch 0.008
    assert llm.cost(SONNET, {"input_tokens": 500, "output_tokens": 1500}) == pytest.approx(0.008)
    assert llm.cost(SONNET, {"input_tokens": 0, "output_tokens": 0}) == 0.0


def test_cost_reads_the_real_sdk_usage_object_and_does_not_double_count_thinking():
    usage = Usage.model_validate(_usage(n_in=1000, n_out=2000, thinking=1500))
    assert usage.output_tokens_details.thinking_tokens == 1500
    assert llm.cost(OPUS, usage) == pytest.approx(0.022)
    assert llm.cost(OPUS, usage, batch=False) == pytest.approx(0.044)


def test_cost_prices_cache_tokens_on_top_of_input_tokens():
    # opus input $4/M: 100 plain = 400; 1000 written (5 min, x1.25) = 5000; 2000 read (x0.05) = 400; per 1e6
    usage = {
        "input_tokens": 100,
        "output_tokens": 0,
        "cache_creation_input_tokens": 1000,
        "cache_read_input_tokens": 2000,
    }
    assert llm.cost(OPUS, usage, batch=False) == pytest.approx(0.0058)
    assert llm.cost(OPUS, usage) == pytest.approx(0.0029)
    # with the breakdown: 600 at x1.25 = 3000, 400 at x2 = 3200 -> 400 + 3000 + 3200 + 400 = 7000 per 1e6
    usage["cache_creation"] = {"ephemeral_5m_input_tokens": 600, "ephemeral_1h_input_tokens": 400}
    assert llm.cost(OPUS, usage, batch=False) == pytest.approx(0.007)
    assert llm.cost(OPUS, Usage.model_validate(usage), batch=False) == pytest.approx(0.007)
    # fable reads at x0.025: 2000 * 8 * 0.025 = 400 per 1e6
    assert llm.cost(
        FABLE, {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 2000}, batch=False
    ) == pytest.approx(0.0004)


def test_cost_refuses_unknown_models_and_bad_usage():
    with pytest.raises(KeyError):
        llm.cost("claude-opus-9", {"input_tokens": 1, "output_tokens": 1})
    with pytest.raises(KeyError):
        llm.estimate_cost(["gpt-5"], 100, 100)
    for usage in (
        {"input_tokens": 10},
        {"input_tokens": -1, "output_tokens": 1},
        None,
        {"input_tokens": True, "output_tokens": 1},
        {"input_tokens": "10", "output_tokens": 1},
    ):
        with pytest.raises(ValueError):
            llm.cost(OPUS, usage)


def test_estimate_is_the_registered_formula():
    # per request, 500 in and 4000 out, batch: fable (4000 + 160000)/2e6 = 0.082; opus 0.041; sonnet 0.0205
    models = [FABLE] * 10 + [OPUS] * 10 + [SONNET] * 10
    assert llm.estimate_cost(models, 500, 4000) == pytest.approx(10 * (0.082 + 0.041 + 0.0205))
    assert llm.estimate_cost([OPUS] * 7, 500, 4000) == pytest.approx(7 * (500 * 4 + 4000 * 20) / 1e6 * 0.5)
    for bad in (0, -5, float("nan"), float("inf"), None, "500"):
        with pytest.raises(ValueError):
            llm.estimate_cost([OPUS], bad, 4000)


# ------------------------------------------------------------------------------------------ custom_id


def test_custom_id_round_trip_and_allowed_characters():
    rule = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
    seen = set()
    for model in llm.PRICES:
        for kind in ("main", "probe"):
            for replicate in (0, 1, 2, 17):
                for item_id in ("3f9a0c1b2d4e", "abc_def-01", "A", "x" * 50):
                    custom_id = llm.make_custom_id(item_id, model, replicate, kind)
                    assert rule.match(custom_id)
                    assert llm.parse_custom_id(custom_id) == (item_id, model, replicate, kind)
                    seen.add(custom_id)
    assert len(seen) == 3 * 2 * 4 * 4


def test_custom_id_holds_only_kind_model_replicate_and_item():
    assert llm.make_custom_id("3f9a0c1b2d4e", FABLE, 1) == "m_f52_r1_3f9a0c1b2d4e"
    assert llm.make_custom_id("3f9a0c1b2d4e", SONNET, 2, "probe") == "p_s55_r2_3f9a0c1b2d4e"
    key = llm.parse_custom_id("m_o55_r1_3f9a0c1b2d4e")
    assert key.item_id == "3f9a0c1b2d4e" and key.model == OPUS and key.replicate == 1 and key.kind == "main"


def test_custom_id_is_never_truncated_or_guessed():
    with pytest.raises(ValueError):
        llm.make_custom_id("x" * 60, OPUS, 1)
    for bad in ("has space", "dot.dot", "", "é", None):
        with pytest.raises(ValueError):
            llm.make_custom_id(bad, OPUS, 1)
    for bad in (-1, 1.0, True, "1"):
        with pytest.raises(ValueError):
            llm.make_custom_id("abc", OPUS, bad)
    with pytest.raises(KeyError):
        llm.make_custom_id("abc", "claude-opus-9", 1)
    with pytest.raises(ValueError):
        llm.make_custom_id("abc", OPUS, 1, "other")
    for bad in (
        "",
        "abc",
        "m_o55_r1",
        "x_o55_r1_abc",
        "m_zzz_r1_abc",
        "m_o55_1_abc",
        "m_o55_r01_abc",
        "m_o55_r1_a b",
        None,
    ):
        with pytest.raises(ValueError):
            llm.parse_custom_id(bad)


def test_build_request_has_exactly_the_registered_shape():
    request = llm.build_request("3f9a0c1b2d4e", SEQ, OPUS, 1, 8000)
    assert request == {
        "custom_id": "m_o55_r1_3f9a0c1b2d4e",
        "params": {
            "model": OPUS,
            "max_tokens": 8000,
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": prompts.render(SEQ)}],
        },
    }
    probe = llm.build_request("3f9a0c1b2d4e", SEQ, FABLE, 1, 2000, kind="probe")
    assert probe["custom_id"] == "p_f52_r1_3f9a0c1b2d4e"
    assert probe["params"]["messages"] == [{"role": "user", "content": prompts.render_probe(SEQ)}]
    for bad in (0, -1, 2.5, True, None):
        with pytest.raises(ValueError):
            llm.build_request("abc", SEQ, OPUS, 1, bad)
    with pytest.raises(KeyError):
        llm.build_request("abc", SEQ, "claude-opus-9", 1, 100)
    with pytest.raises(ValueError):
        llm.build_request("abc", "mkv", OPUS, 1, 100)


# --------------------------------------------------------------------------------------------- submit


def test_submit_refuses_above_the_cap_before_any_call(tmp_path):
    client = FakeClient()
    requests = _requests(models=(FABLE, OPUS, SONNET))  # 6 each
    estimate = 6 * (0.082 + 0.041 + 0.0205)
    with pytest.raises(llm.CapExceeded) as err:
        llm.submit(client, requests, "pilot", tmp_path, estimate - 0.01, 500, 4000)
    assert "nothing was sent" in str(err.value)
    assert client.create_calls == 0 and client.options == []
    assert list(tmp_path.iterdir()) == []
    for bad in (0, -1, float("nan"), float("inf"), None, "10", True):
        with pytest.raises(llm.HarnessError):
            llm.submit(client, requests, "pilot", tmp_path, bad, 500, 4000)
    assert client.create_calls == 0
    # exactly at the cap is allowed
    cap = llm.estimate_cost([r["params"]["model"] for r in requests], 500, 4000)
    manifest = llm.submit(client, requests, "pilot", tmp_path, cap, 500, 4000)
    assert manifest["state"] == "submitted" and client.create_calls == 3


def test_submit_writes_the_manifest_and_the_requests(tmp_path):
    client = FakeClient()
    requests = _requests(models=(FABLE, OPUS), replicates=(1, 2))
    returned = _submit(client, tmp_path, requests, cap=12.5)
    manifest = json.loads((tmp_path / "pilot" / "manifest.json").read_text())
    assert manifest == returned
    assert manifest["state"] == "submitted" and manifest["error"] is None
    assert manifest["n_requests"] == 24 and manifest["models"] == {FABLE: 12, OPUS: 12}
    assert manifest["n_items"] == 6 and manifest["replicates"] == [1, 2] and manifest["max_tokens"] == [8000]
    assert manifest["kinds"] == ["main"] and manifest["prompt_version"] == {"main": "v1"}
    assert manifest["prompt_sha256"] == {"main": prompts.template_sha256("main")}
    assert manifest["effort"] == "high" and manifest["cap_usd"] == 12.5
    assert manifest["created_at"].startswith("20") and manifest["sdk_version"] == anthropic.__version__
    estimate = manifest["estimate"]
    assert estimate["est_tokens_in"] == 500 and estimate["est_tokens_out"] == 4000
    assert estimate["cost_usd"] == pytest.approx(12 * 0.082 + 12 * 0.041)
    assert estimate["cost_usd_by_model"] == pytest.approx({FABLE: 12 * 0.082, OPUS: 12 * 0.041})
    # worst case: 500 in, 8000 out -> fable (4000 + 320000)/2e6 = 0.162, opus 0.081
    assert estimate["worst_case_usd_if_every_answer_hits_max_tokens"] == pytest.approx(
        12 * 0.162 + 12 * 0.081
    )
    assert [(b["index"], b["model"], b["n_requests"], b["batch_id"]) for b in manifest["batches"]] == [
        (0, FABLE, 12, "msgbatch_001"),
        (1, OPUS, 12, "msgbatch_002"),
    ]
    assert all(b["processing_status"] == "in_progress" and b["created_at"] for b in manifest["batches"])
    lines = [json.loads(x) for x in (tmp_path / "pilot" / "requests.jsonl").read_text().splitlines()]
    assert [{"custom_id": x["custom_id"], "params": x["params"]} for x in lines] == requests
    assert [x["batch_index"] for x in lines] == [0] * 12 + [1] * 12
    assert client.batches["msgbatch_001"] == requests[:12] and client.batches["msgbatch_002"] == requests[12:]
    assert client.options == [{"max_retries": 0}]  # a retried create could bill a batch twice
    assert FAKE_KEY not in _files_text(tmp_path)


def test_submit_refuses_to_resubmit_unless_forced(tmp_path):
    client = FakeClient()
    _submit(client, tmp_path)
    with pytest.raises(llm.ManifestExists):
        _submit(client, tmp_path)
    assert client.create_calls == 1
    forced = _submit(client, tmp_path, force=True)
    assert client.create_calls == 2
    assert forced["batches"][0]["batch_id"] == "msgbatch_002" and forced["superseded"] == ["superseded_1"]
    old = json.loads((tmp_path / "pilot" / "superseded_1" / "manifest.json").read_text())
    assert old["batches"][0]["batch_id"] == "msgbatch_001"  # the paid batch stays findable
    assert (tmp_path / "pilot" / "superseded_1" / "requests.jsonl").exists()
    _submit(client, tmp_path, name="other")  # another name is another run
    assert client.create_calls == 3


def test_submit_checks_names_and_requests(tmp_path):
    client = FakeClient()
    for name in ("", "../x", "a/b", ".hidden", "with space"):
        with pytest.raises(llm.HarnessError):
            _submit(client, tmp_path, name=name)
    with pytest.raises(llm.HarnessError):
        llm.submit(client, [], "pilot", tmp_path, 10, 500, 4000)
    requests = _requests()
    with pytest.raises(llm.HarnessError):
        _submit(client, tmp_path, requests + requests[:1])  # repeated custom_id
    wrong = json.loads(json.dumps(requests))
    wrong[0]["params"]["model"] = FABLE  # id says opus
    with pytest.raises(llm.HarnessError):
        _submit(client, tmp_path, wrong)
    with pytest.raises(llm.HarnessError):
        _submit(client, tmp_path, force=True, resume=True)
    assert client.create_calls == 0 and list(tmp_path.iterdir()) == []


def test_submit_splits_batches_by_count_and_by_bytes(tmp_path):
    client = FakeClient()
    requests = _requests(models=(FABLE, OPUS), items=ITEMS[:4]) + _requests(models=(OPUS,), items=ITEMS[4:5])
    manifest = _submit(client, tmp_path, requests, max_requests=3)
    assert [(b["model"], b["n_requests"]) for b in manifest["batches"]] == [
        (FABLE, 3),
        (FABLE, 1),
        (OPUS, 3),
        (OPUS, 2),
    ]
    sent = [r for batch in client.batches.values() for r in batch]
    assert sorted(r["custom_id"] for r in sent) == sorted(r["custom_id"] for r in requests)
    for batch in client.batches.values():
        assert len({r["params"]["model"] for r in batch}) == 1 and len(batch) <= 3

    client = FakeClient()
    one = len(json.dumps(requests[0]).encode()) + 2
    manifest = _submit(client, tmp_path, _requests(), name="bytes", max_bytes=int(2.5 * one))
    assert [b["n_requests"] for b in manifest["batches"]] == [2, 2, 2]
    with pytest.raises(llm.HarnessError):
        _submit(client, tmp_path, _requests(), name="tiny", max_bytes=one - 10)
    assert (
        llm.MAX_BATCH_REQUESTS == 100_000 and llm.SAFE_BATCH_BYTES < llm.MAX_BATCH_BYTES == 256 * 1024 * 1024
    )


def test_failed_submit_records_what_was_created_hides_the_key_and_can_resume(tmp_path):
    client = FakeClient()
    client.fail_create_on = 2
    requests = _requests(models=(FABLE, OPUS, SONNET))
    with pytest.raises(llm.HarnessError) as err:
        _submit(client, tmp_path, requests)
    assert FAKE_KEY not in str(err.value) and "[redacted]" in str(err.value)
    assert err.value.__cause__ is None and err.value.__context__ is None
    assert "1 batch(es) were created" in str(err.value)
    manifest = json.loads((tmp_path / "pilot" / "manifest.json").read_text())
    assert manifest["state"] == "failed" and manifest["error"]["batch_index"] == 1
    assert [b["batch_id"] for b in manifest["batches"]] == ["msgbatch_001", None, None]
    assert FAKE_KEY not in _files_text(tmp_path)

    with pytest.raises(llm.ManifestExists):  # a failed run is still not resubmitted
        _submit(client, tmp_path, requests)
    with pytest.raises(llm.HarnessError):  # resume needs the same requests
        _submit(client, tmp_path, requests[:-1], resume=True)
    assert client.create_calls == 2
    resumed = _submit(client, tmp_path, requests, resume=True)
    assert resumed["state"] == "submitted" and resumed["error"] is None
    assert [b["batch_id"] for b in resumed["batches"]] == ["msgbatch_001", "msgbatch_002", "msgbatch_003"]
    assert client.batches["msgbatch_001"] == requests[:6] and client.batches["msgbatch_003"] == requests[12:]
    assert client.create_calls == 4
    with pytest.raises(llm.ManifestExists):
        _submit(client, tmp_path, requests, resume=True)
    with pytest.raises(llm.HarnessError):
        _submit(client, tmp_path, requests, name="never", resume=True)


# ------------------------------------------------------------------------------------ status, collect


def test_status_reports_each_batch(tmp_path):
    client = FakeClient()
    manifest = _submit(client, tmp_path, _requests(models=(FABLE, OPUS)))
    before = llm.status(client, manifest)
    assert not before["all_ended"] and before["request_counts"]["processing"] == 12
    assert [b["processing_status"] for b in before["batches"]] == ["in_progress", "in_progress"]
    client.ended = {"msgbatch_001"}
    assert not llm.status(client, tmp_path / "pilot")["all_ended"]
    client.end_all()
    after = llm.status(client, tmp_path / "pilot" / "manifest.json")
    assert after["all_ended"] and after["request_counts"]["succeeded"] == 12
    assert all(b["has_results"] and b["ended_at"] for b in after["batches"])
    assert client.retrieve_calls == ["msgbatch_001", "msgbatch_002"] * 3


def _mixed(request):
    """One result of every kind, chosen by item."""
    item = llm.parse_custom_id(request["custom_id"]).item_id
    return {
        ITEMS[0][0]: _succeeded(OPUS),
        ITEMS[1][0]: _succeeded(
            OPUS, text=ANSWER[:40], stop_reason="max_tokens", usage=_usage(n_out=8000, thinking=7900)
        ),
        ITEMS[2][0]: _succeeded(
            OPUS,
            stop_reason="refusal",
            usage=_usage(n_out=0, thinking=None),
            stop_details={"type": "refusal", "category": "bio", "explanation": "policy"},
        ),
        ITEMS[3][0]: _errored(),
        ITEMS[4][0]: {"type": "expired"},
        ITEMS[5][0]: {"type": "canceled"},
    }[item]


def test_collect_keeps_every_kind_of_result(tmp_path):
    client = FakeClient()
    client.responder = _mixed
    manifest = _submit(client, tmp_path)
    client.end_all()
    out = tmp_path / "responses.jsonl"
    totals = llm.collect(client, manifest, out)
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["custom_id"] for r in records] == sorted(f"m_o55_r1_{item_id}" for item_id, _ in ITEMS)
    by_item = {r["item_id"]: r for r in records}
    assert all(r["model"] == OPUS and r["replicate"] == 1 and r["kind"] == "main" for r in records)
    assert all(r["batch_id"] == "msgbatch_001" for r in records)

    good = by_item[ITEMS[0][0]]
    assert good["result_type"] == "succeeded" and good["stop_reason"] == "end_turn"
    assert good["text"] == ANSWER  # text blocks joined, thinking left out
    assert "secret draft" not in json.dumps(good)
    assert good["content_types"] == ["thinking", "text", "text"]
    assert good["usage"]["input_tokens"] == 400 and good["usage"]["output_tokens"] == 3000
    assert good["thinking_tokens"] == 2500 and good["usage"]["service_tier"] == "batch"
    assert good["cost_usd"] == pytest.approx(0.0308)  # (400*4 + 3000*20)/1e6 * 0.5
    assert good["response_model"] == OPUS and good["problems"] == []
    assert not good["refused"] and not good["truncated"] and good["error_type"] is None
    assert prompts.parse(good["text"], 40).ok

    cut = by_item[ITEMS[1][0]]
    assert cut["result_type"] == "succeeded" and cut["stop_reason"] == "max_tokens" and cut["truncated"]
    assert cut["cost_usd"] == pytest.approx(0.0808)  # (400*4 + 8000*20)/1e6 * 0.5
    assert not prompts.parse(cut["text"], 40).ok

    refused = by_item[ITEMS[2][0]]
    assert (
        refused["result_type"] == "succeeded" and refused["stop_reason"] == "refusal" and refused["refused"]
    )
    assert refused["stop_details"] == {"type": "refusal", "category": "bio", "explanation": "policy"}
    assert refused["text"] == "" and refused["thinking_tokens"] is None
    assert refused["cost_usd"] == pytest.approx(0.0008)  # 400*4/1e6 * 0.5

    failed = by_item[ITEMS[3][0]]
    assert failed["result_type"] == "errored" and failed["error_type"] == "invalid_request_error"
    assert failed["error_message"] == "max_tokens: too large" and failed["cost_usd"] == 0.0
    assert failed["text"] is None and failed["stop_reason"] is None and failed["usage"] is None
    assert by_item[ITEMS[4][0]]["result_type"] == "expired" and by_item[ITEMS[4][0]]["cost_usd"] == 0.0
    assert by_item[ITEMS[5][0]]["result_type"] == "canceled" and by_item[ITEMS[5][0]]["cost_usd"] == 0.0

    assert totals["n_records"] == 6 and totals["succeeded"] == 3 and totals["errored"] == 1
    assert totals["canceled"] == 1 and totals["expired"] == 1 and totals["other"] == 0
    assert totals["refused"] == 1 and totals["truncated"] == 1 and totals["answered"] == 1
    assert totals["empty_text"] == 0 and totals["cost_unknown"] == 0 and totals["with_problems"] == 0
    assert totals["stop_reasons"] == {"end_turn": 1, "max_tokens": 1, "refusal": 1}
    assert totals["error_types"] == {"invalid_request_error": 1}
    assert totals["cost_usd"] == pytest.approx(0.0308 + 0.0808 + 0.0008)
    assert totals["cost_usd_refused"] == pytest.approx(0.0008)
    assert totals["input_tokens"] == 1200 and totals["output_tokens"] == 11000
    assert totals["thinking_tokens"] == 10400
    assert totals["complete"] and totals["n_missing_from_file"] == 0 and totals["n_new_records"] == 6
    assert totals["batches_pending"] == [] and totals["batches_failed"] == [] and totals["anomalies"] == []
    assert FAKE_KEY not in out.read_text()

    first = out.read_bytes()
    again = llm.collect(client, tmp_path / "pilot", out)
    assert out.read_bytes() == first  # idempotent, byte for byte
    assert again["n_new_records"] == 0
    assert {k: v for k, v in again.items() if k != "n_new_records"} == {
        k: v for k, v in totals.items() if k != "n_new_records"
    }
    assert not list(tmp_path.glob("*.tmp"))


def test_collect_is_incremental_and_survives_a_batch_that_cannot_be_read(tmp_path):
    client = FakeClient()
    manifest = _submit(client, tmp_path, _requests(models=(FABLE, OPUS, SONNET)))
    out = tmp_path / "deep" / "responses.jsonl"
    nothing = llm.collect(client, manifest, out)
    assert nothing["n_records"] == 0 and not nothing["complete"] and out.read_text() == ""
    assert nothing["batches_pending"] == ["msgbatch_001", "msgbatch_002", "msgbatch_003"]

    client.ended = {"msgbatch_001", "msgbatch_002"}
    client.broken_results = {"msgbatch_002"}
    part = llm.collect(client, manifest, out)
    assert part["n_records"] == 6 and part["succeeded"] == 6 and not part["complete"]
    assert part["batches_pending"] == ["msgbatch_003"] and part["n_missing_from_file"] == 12
    assert [b["batch_id"] for b in part["batches_failed"]] == ["msgbatch_002"]
    assert FAKE_KEY not in json.dumps(part) and "[redacted]" in part["batches_failed"][0]["error"]
    assert part["cost_usd"] == pytest.approx(6 * (400 * 8 + 3000 * 40) / 1e6 * 0.5)

    client.broken_results = set()
    client.end_all()
    full = llm.collect(client, manifest, out)
    assert full["n_records"] == 18 and full["complete"] and full["n_new_records"] == 12
    # per item over the three models: input 400 * (8 + 4 + 2), output 3000 * (40 + 20 + 10)
    assert full["cost_usd"] == pytest.approx(6 * (400 * 14 + 3000 * 70) / 1e6 * 0.5)
    lines = out.read_text().splitlines()
    assert lines == sorted(lines, key=lambda x: json.loads(x)["custom_id"]) and len(lines) == 18


def test_collect_never_drops_an_odd_line(tmp_path):
    client = FakeClient()
    manifest = _submit(client, tmp_path, _requests(items=ITEMS[:3]))
    client.end_all()
    odd = [
        MessageBatchIndividualResponse.construct(custom_id="m_o55_r1_" + ITEMS[0][0], result=None),
        MessageBatchIndividualResponse.construct(
            custom_id="m_o55_r1_" + ITEMS[1][0],
            result={
                "type": "succeeded",
                "message": {
                    "content": [{"type": "text", "text": "hi"}],
                    "model": "claude-other-1",
                    "stop_reason": "end_turn",
                },
            },
        ),
        MessageBatchIndividualResponse.construct(custom_id="not-ours", result={"type": "mystery"}),
        MessageBatchIndividualResponse.construct(custom_id="not-ours", result={"type": "mystery"}),
    ]
    client.messages.batches.results = lambda batch_id: iter(odd)
    totals = llm.collect(client, manifest, tmp_path / "r.jsonl")
    records = {r["custom_id"]: r for r in map(json.loads, (tmp_path / "r.jsonl").read_text().splitlines())}
    assert set(records) == {"m_o55_r1_" + ITEMS[0][0], "m_o55_r1_" + ITEMS[1][0], "not-ours"}
    assert records["m_o55_r1_" + ITEMS[0][0]]["result_type"] is None
    partial = records["m_o55_r1_" + ITEMS[1][0]]
    assert partial["text"] == "hi" and partial["cost_usd"] is None
    assert any("cost not computed" in p for p in partial["problems"])
    assert any("claude-other-1" in p for p in partial["problems"])
    assert any("not made by this harness" in p for p in records["not-ours"]["problems"])
    assert totals["other"] == 2 and totals["succeeded"] == 1 and totals["cost_unknown"] == 1
    assert totals["with_problems"] == 3 and not totals["complete"]
    assert len(totals["anomalies"]) == 1 and "returned twice" in totals["anomalies"][0]


# ----------------------------------------------------------------------------------------------- live


def test_live_streams_and_returns_the_same_record_shape(tmp_path):
    client = FakeClient()
    record = llm.live(client, OPUS, prompts.render(SEQ), 8000)
    assert client.stream_calls == [
        {
            "model": OPUS,
            "max_tokens": 8000,
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": prompts.render(SEQ)}],
        }
    ]
    assert record["result_type"] == "succeeded" and record["text"] == ANSWER and record["model"] == OPUS
    assert record["cost_usd"] == pytest.approx(0.0616)  # (400*4 + 3000*20)/1e6, no batch discount
    assert record["thinking_tokens"] == 2500 and record["custom_id"] is None and record["problems"] == []
    client.responder = _mixed
    manifest = _submit(client, tmp_path)
    client.end_all()
    llm.collect(client, manifest, tmp_path / "r.jsonl")
    collected = json.loads((tmp_path / "r.jsonl").read_text().splitlines()[0])
    assert set(record) == set(collected)

    client.stream_stop = "refusal"
    assert llm.live(client, FABLE, "hello", 100)["refused"]
    with pytest.raises(KeyError):
        llm.live(client, "claude-opus-9", "hello", 100)
    with pytest.raises(ValueError):
        llm.live(client, OPUS, "  ", 100)
    assert len(client.stream_calls) == 2
    client.fail_stream = True
    with pytest.raises(llm.HarnessError) as err:
        llm.live(client, OPUS, "hello", 100)
    assert FAKE_KEY not in str(err.value) and err.value.__context__ is None


# ------------------------------------------------------------------------------------------------ key


def _key_file(tmp_path, content=FAKE_KEY + "\n", mode=0o600):
    path = tmp_path / "key"
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    path.chmod(mode)
    return path


def test_make_client_reads_the_key_and_ignores_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-ENV-must-not-be-used")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "env-token-must-not-be-used")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.invalid")
    client = llm.make_client(_key_file(tmp_path))
    assert isinstance(client, anthropic.Anthropic)
    assert client.api_key == FAKE_KEY and client.auth_token is None
    assert str(client.base_url).rstrip("/") == "https://api.anthropic.com"


@pytest.mark.parametrize(
    "content, mode",
    [
        (FAKE_KEY, 0o644),
        (FAKE_KEY, 0o640),
        (FAKE_KEY, 0o604),
        ("", 0o600),
        ("  \n", 0o600),
        (FAKE_KEY + " extra", 0o600),
        (FAKE_KEY + "\n" + FAKE_KEY, 0o600),
        (b"\xff\xfe" + FAKE_KEY.encode(), 0o600),
    ],
)
def test_make_client_errors_never_show_the_key(tmp_path, content, mode):
    path = _key_file(tmp_path, content, mode)
    with pytest.raises(llm.HarnessError) as err:
        llm.make_client(path)
    assert FAKE_KEY not in str(err.value) and "FAKE" not in str(err.value)
    assert str(path) in str(err.value)
    assert err.value.__cause__ is None and err.value.__context__ is None


def test_make_client_missing_file_or_folder(tmp_path):
    for path in (tmp_path / "absent", tmp_path):
        with pytest.raises(llm.HarnessError) as err:
            llm.make_client(path)
        assert str(path) in str(err.value)


# ------------------------------------------------------------------- real SDK, in-memory transport


SSE = "".join(
    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
    for event in [
        {
            "type": "message_start",
            "message": {
                "id": "msg_live",
                "type": "message",
                "role": "assistant",
                "model": OPUS,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "hello "}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "world"}},
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 7, "output_tokens_details": {"thinking_tokens": 3}},
        },
        {"type": "message_stop"},
    ]
)


def _sdk_client(calls, fail_create=False):
    """The real SDK client talking to a handler in this process. Nothing leaves the machine."""
    httpx2 = pytest.importorskip("httpx2")
    state = {"requests": []}

    def batch_json(ended):
        n = len(state["requests"])
        return {
            "id": "msgbatch_sdk",
            "type": "message_batch",
            "processing_status": "ended" if ended else "in_progress",
            "request_counts": {
                "processing": 0 if ended else n,
                "succeeded": n if ended else 0,
                "errored": 0,
                "canceled": 0,
                "expired": 0,
            },
            "created_at": "2026-12-08T10:00:00Z",
            "expires_at": "2026-12-09T10:00:00Z",
            "ended_at": "2026-12-08T11:00:00Z" if ended else None,
            "archived_at": None,
            "cancel_initiated_at": None,
            "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_sdk/results"
            if ended
            else None,
        }

    def handler(request):
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        calls.append({"method": request.method, "path": path, "body": body, "headers": dict(request.headers)})
        if request.method == "POST" and path == "/v1/messages/batches":
            if fail_create:
                return httpx2.Response(
                    500, json={"type": "error", "error": {"type": "api_error", "message": "x"}}
                )
            state["requests"] = body["requests"]
            return httpx2.Response(200, json=batch_json(False))
        if request.method == "GET" and path == "/v1/messages/batches/msgbatch_sdk":
            return httpx2.Response(200, json=batch_json(True))
        if request.method == "GET" and path == "/v1/messages/batches/msgbatch_sdk/results":
            lines = [
                json.dumps({"custom_id": r["custom_id"], "result": _succeeded(r["params"]["model"])})
                for r in state["requests"]
            ]
            return httpx2.Response(
                200,
                content=("\n".join(lines) + "\n").encode(),
                headers={"content-type": "application/x-jsonl"},
            )
        if request.method == "POST" and path == "/v1/messages":
            return httpx2.Response(200, content=SSE.encode(), headers={"content-type": "text/event-stream"})
        return httpx2.Response(
            404, json={"type": "error", "error": {"type": "not_found_error", "message": path}}
        )

    return anthropic.Anthropic(
        api_key=FAKE_KEY,
        base_url="https://api.anthropic.com",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )


def test_real_sdk_round_trip_over_an_in_memory_transport(tmp_path):
    calls = []
    client = _sdk_client(calls)
    requests = _requests(items=ITEMS[:3])
    manifest = _submit(client, tmp_path, requests)
    assert manifest["batches"][0]["batch_id"] == "msgbatch_sdk"
    assert manifest["batches"][0]["created_at"].startswith("2026-12-08T10:00:00")
    create = calls[0]
    assert (create["method"], create["path"]) == ("POST", "/v1/messages/batches")
    assert create["body"] == {"requests": requests}  # what the SDK really puts on the wire
    assert any(FAKE_KEY in value for value in create["headers"].values())
    assert FAKE_KEY not in _files_text(tmp_path)

    state = llm.status(client, manifest)
    assert state["all_ended"] and state["request_counts"]["succeeded"] == 3
    totals = llm.collect(client, manifest, tmp_path / "r.jsonl")
    assert totals["complete"] and totals["succeeded"] == 3 and totals["answered"] == 3
    assert totals["cost_usd"] == pytest.approx(3 * 0.0308) and totals["thinking_tokens"] == 7500
    records = [json.loads(line) for line in (tmp_path / "r.jsonl").read_text().splitlines()]
    assert all(r["text"] == ANSWER and r["problems"] == [] for r in records)

    n_before = len(calls)
    record = llm.live(client, OPUS, prompts.render(SEQ), 8000)
    assert len(calls) == n_before + 1
    sent = calls[-1]
    assert (sent["method"], sent["path"]) == ("POST", "/v1/messages")
    assert sent["body"] == {  # the batch request shape plus the stream flag, nothing else
        "model": OPUS,
        "max_tokens": 8000,
        "output_config": {"effort": "high"},
        "messages": [{"role": "user", "content": prompts.render(SEQ)}],
        "stream": True,
    }
    assert set(sent["body"]) == set(requests[0]["params"]) | {"stream"}
    assert record["text"] == "hello world" and record["content_types"] == ["thinking", "text"]
    assert record["stop_reason"] == "end_turn" and record["thinking_tokens"] == 3
    assert record["usage"]["input_tokens"] == 10 and record["usage"]["output_tokens"] == 7
    assert record["cost_usd"] == pytest.approx((10 * 4 + 7 * 20) / 1e6)


def test_real_sdk_failed_create_is_sent_once_and_reported_without_the_key(tmp_path):
    calls = []
    client = _sdk_client(calls, fail_create=True)
    assert client.max_retries >= 1  # the default would retry a 500
    with pytest.raises(llm.HarnessError) as err:
        _submit(client, tmp_path, _requests(items=ITEMS[:2]))
    assert len(calls) == 1  # no retry: a second create could bill twice
    assert FAKE_KEY not in str(err.value) and err.value.__context__ is None
    manifest = json.loads((tmp_path / "pilot" / "manifest.json").read_text())
    assert manifest["state"] == "failed" and manifest["batches"][0]["batch_id"] is None
    assert FAKE_KEY not in _files_text(tmp_path)


# ------------------------------------------------------------------------------------------------ CLI


def _cli():
    spec = importlib.util.spec_from_file_location("llm_run_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _items_csv(tmp_path, items=ITEMS, header="item_id,seq,length", extra=""):
    path = tmp_path / "items_public.csv"
    path.write_text(header + "\n" + "".join(f"{i},{s},{len(s)}{extra}\n" for i, s in items))
    return path


def _no_client(*args, **kwargs):
    raise AssertionError("the key file must not be touched here")


def test_cli_build_writes_a_preview_and_never_touches_the_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(llm, "make_client", _no_client)
    cli = _cli()
    items = _items_csv(tmp_path)
    split = tmp_path / "wt.csv"
    split.write_text("item_id,note\n" + "".join(f"{i},x\n" for i, _ in ITEMS[:2]))
    out = tmp_path / "preview.jsonl"
    code = cli.main(
        [
            "build",
            "--items",
            str(items),
            "--max-tokens",
            f"{FABLE}=9000,{OPUS}=8000,{SONNET}=7000",
            "--replicates",
            "2",
            "--only-split",
            str(split),
            "--kind",
            "probe",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(lines) == 3 * 2 * 2
    assert lines[0] == llm.build_request(ITEMS[0][0], ITEMS[0][1], FABLE, 1, 9000, kind="probe")
    assert {x["params"]["max_tokens"] for x in lines if x["params"]["model"] == SONNET} == {7000}
    assert {llm.parse_custom_id(x["custom_id"]).replicate for x in lines} == {1, 2}
    printed = capsys.readouterr().out
    assert "requests: 12 | items: 2" in printed and "nothing was sent" in printed
    # 4 requests per model, input ceil(len(prompt)/2.5), output 9000 (the largest max_tokens)
    n_in = -(-len(prompts.render_probe(SEQ)) // 2.5)
    expected = 4 * sum((n_in * p["input"] + 9000 * p["output"]) / 1e6 * 0.5 for p in llm.PRICES.values())
    assert f"estimated batch cost: ${expected:.2f}" in printed


def test_cli_submit_is_a_dry_run_without_yes_and_obeys_the_cap(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(llm, "make_client", _no_client)
    cli = _cli()
    items = _items_csv(tmp_path)
    base = [
        "submit",
        "--items",
        str(items),
        "--models",
        OPUS,
        "--max-tokens",
        "8000",
        "--name",
        "pilot",
        "--run-dir",
        str(tmp_path / "runs"),
        "--est-tokens-in",
        "500",
        "--est-tokens-out",
        "4000",
    ]
    assert cli.main(base + ["--cap-usd", "5"]) == 0
    assert "DRY RUN" in capsys.readouterr().out and not (tmp_path / "runs").exists()
    assert cli.main(base + ["--cap-usd", "0.2", "--yes"]) == 2  # estimate 6 * 0.041 = 0.246
    assert "REFUSED" in capsys.readouterr().out and not (tmp_path / "runs").exists()
    with pytest.raises(SystemExit):
        cli.main(base)  # --cap-usd is mandatory
    capsys.readouterr()

    client = FakeClient()
    monkeypatch.setattr(llm, "make_client", lambda key_file: client)
    assert cli.main(base + ["--cap-usd", "0.25", "--yes"]) == 0
    manifest = json.loads((tmp_path / "runs" / "pilot" / "manifest.json").read_text())
    assert manifest["state"] == "submitted" and manifest["cap_usd"] == 0.25 and manifest["n_requests"] == 6
    assert manifest["estimate"]["cost_usd"] == pytest.approx(0.246)
    assert cli.main(base + ["--cap-usd", "0.25", "--yes"]) == 1  # already submitted
    assert "already exists" in capsys.readouterr().err and client.create_calls == 1

    assert cli.main(["status", "--manifest", str(tmp_path / "runs" / "pilot")]) == 0
    assert cli.main(["collect", "--manifest", str(tmp_path / "runs" / "pilot")]) == 3  # still running
    client.end_all()
    assert cli.main(["collect", "--manifest", str(tmp_path / "runs" / "pilot" / "manifest.json")]) == 0
    assert len((tmp_path / "runs" / "pilot" / "responses.jsonl").read_text().splitlines()) == 6


def test_cli_refuses_bad_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(llm, "make_client", _no_client)
    cli = _cli()
    out = str(tmp_path / "p.jsonl")

    def build(items, *extra):
        code = cli.main(["build", "--items", str(items), "--max-tokens", "8000", "--out", out, *extra])
        return code, capsys.readouterr().err

    code, err = build(_items_csv(tmp_path, header="item_id,seq,length,cls", extra=",broken"))
    assert code == 1 and "private item file" in err
    code, err = build(_items_csv(tmp_path, items=[("abc", SEQ), ("abc", SEQ)]))
    assert code == 1 and "repeated" in err
    code, err = build(_items_csv(tmp_path, items=[("abc", SEQ[:-1] + "X")]))
    assert code == 1 and "20 amino acids" in err
    bad = tmp_path / "items_public.csv"
    bad.write_text(f"item_id,seq,length\nabc,{SEQ},39\n")
    code, err = build(bad)
    assert code == 1 and "does not match" in err
    items = _items_csv(tmp_path)
    split = tmp_path / "split.csv"
    split.write_text("item_id\nnot_there\n")
    code, err = build(items, "--only-split", str(split))
    assert code == 1 and "are not in" in err
    code, err = build(items, "--models", "claude-opus-9")
    assert code == 1 and "--models" in err
    code, err = build(items, "--max-tokens", f"{OPUS}=8000")
    assert code == 1 and "--max-tokens" in err
    code, err = build(items, "--replicates", "0")
    assert code == 1 and "--replicates" in err
    assert not pathlib.Path(out).exists()


def test_effort_can_be_set_per_batch_and_is_validated():
    req = llm.build_request(
        "a" * 12, "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY", "claude-opus-5-5", 1, 16000, effort="low"
    )
    assert req["params"]["output_config"] == {"effort": "low"}
    default = llm.build_request(
        "a" * 12, "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY", "claude-opus-5-5", 1, 16000
    )
    assert default["params"]["output_config"] == {"effort": llm.EFFORT} == {"effort": "high"}
    assert llm._efforts([req]) == "low" and llm._efforts([req, default]) == ["high", "low"]
    with pytest.raises(ValueError):
        llm.build_request("a" * 12, "ACDEFGHIKLMNPQRSTVWY" * 2, "claude-opus-5-5", 1, 16000, effort="turbo")


def test_cli_accepts_the_mask_letter_only_with_allow_mask(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(llm, "make_client", _no_client)
    cli = _cli()
    masked = SEQ[:5] + "X" + SEQ[6:]
    items = _items_csv(tmp_path, items=[("abc-p", masked)])
    out = tmp_path / "preview.jsonl"
    base = ["build", "--items", str(items), "--models", SONNET, "--max-tokens", "7000", "--out", str(out)]
    assert cli.main(base) == 1  # the default is unchanged: letters of the 20 only
    assert "outside the 20 amino acids" in capsys.readouterr().err and not out.exists()
    assert cli.main([*base, "--allow-mask"]) == 0
    request = json.loads(out.read_text().splitlines()[0])
    assert request == llm.build_request("abc-p", masked, SONNET, 1, 7000)  # the registered prompt, unchanged
    assert "X" in request["params"]["messages"][0]["content"]
    other = _items_csv(tmp_path, items=[("abc-q", SEQ[:5] + "B" + SEQ[6:])])
    assert (
        cli.main(
            [
                "build",
                "--items",
                str(other),
                "--models",
                SONNET,
                "--max-tokens",
                "7000",
                "--out",
                str(out),
                "--allow-mask",
            ]
        )
        == 1
    )  # only X is allowed, not any letter
