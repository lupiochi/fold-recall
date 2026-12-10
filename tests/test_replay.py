"""The replay device must refuse any situation that differs from the recording, and the shipped demo must run."""

import importlib.util
import json
from pathlib import Path

import pytest

from foldrecall import agent, replay

DEMO = Path(__file__).resolve().parents[1] / "demo"
EPISODE = DEMO / "episode_broken.json"


def _first_messages(episode):
    return [{"role": "user", "content": agent.render_agent(episode["sequence"])}]


def _call(chat, episode, messages, model=None):
    return chat.complete(
        model=model or episode["model"],
        max_tokens=16000,
        messages=messages,
        tools=[],
        tool_choice=None,
        effort="high",
        timeout_s=60,
    )


def test_replays_in_order_and_checks_tool_results():
    episode = replay.load_episode(EPISODE)
    chat = replay.ReplayChat(episode)
    messages = _first_messages(episode)
    first = _call(chat, episode, messages)
    assert first["stop_reason"] == "tool_use"
    uses = [b for b in first["content"] if b["type"] == "tool_use"]
    assert uses and all(b["name"] in ("plm_profile", "fold_confidence") for b in uses)
    messages += [
        {"role": "assistant", "content": first["content"]},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": b["id"], "content": "x"} for b in uses],
        },
    ]
    last = _call(chat, episode, messages)
    assert last["stop_reason"] == "end_turn"
    with pytest.raises(replay.ReplayMismatch, match="no further reply"):
        _call(chat, episode, messages)


def test_refuses_another_prompt_model_or_tool_results():
    episode = replay.load_episode(EPISODE)
    chat = replay.ReplayChat(episode)
    other = [{"role": "user", "content": agent.render_agent("A" * 40)}]
    with pytest.raises(replay.ReplayMismatch, match="prompt differs"):
        _call(chat, episode, other)
    with pytest.raises(replay.ReplayMismatch, match="recording is of"):
        _call(chat, episode, _first_messages(episode), model="claude-sonnet-5-5")
    messages = _first_messages(episode)
    first = _call(chat, episode, messages)
    wrong = messages + [
        {"role": "assistant", "content": first["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_other", "content": "x"}]},
    ]
    with pytest.raises(replay.ReplayMismatch, match="do not answer"):
        _call(chat, episode, wrong)


def test_reset_rewinds():
    episode = replay.load_episode(EPISODE)
    chat = replay.ReplayChat(episode)
    _call(chat, episode, _first_messages(episode))
    chat.reset()
    assert _call(chat, episode, _first_messages(episode))["stop_reason"] == "tool_use"


def test_a_replay_returns_copies():
    episode = replay.load_episode(EPISODE)
    chat = replay.ReplayChat(episode)
    reply = _call(chat, episode, _first_messages(episode))
    reply["content"].clear()
    assert episode["replies"][0]["content"], "mutating a reply must not damage the recording"


def test_the_shipped_episodes_are_clean():
    """The demo files carry no thinking text, key or path, and the recorded prompt still matches the code."""
    for name in ("episode_broken.json", "episode_tolerated.json"):
        text = (DEMO / name).read_text(encoding="utf-8")
        episode = json.loads(text)
        assert replay.prompt_sha256(agent.render_agent(episode["sequence"])) == episode["prompt_sha256"]
        for forbidden in ("sk-ant", "thinking", "/srv/", "/home/"):
            assert forbidden not in text
        assert all(b["type"] in ("text", "tool_use") for r in episode["replies"] for b in r["content"])


def test_demo_runs_offline_and_scores_the_pair(capfd):  # capfd: the MCP subprocess needs a real stderr
    spec = importlib.util.spec_from_file_location("run_demo", DEMO / "run_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 0
    out = capfd.readouterr().out
    assert "pair score = 1.0" in out
    assert "No API call was made" in out
    assert "tool results identical to those the live model saw: True" in out


def test_the_retrieval_episode_is_clean_and_matches_the_three_tool_prompt():
    """The live three-tool episode is recorded for a development item only, with the three-tool wording."""
    text = (DEMO / "episode_rag_broken.json").read_text(encoding="utf-8")
    episode = json.loads(text)
    assert replay.prompt_sha256(agent.render_agent(episode["sequence"], 3)) == episode["prompt_sha256"]
    assert replay.prompt_sha256(agent.render_agent(episode["sequence"])) != episode["prompt_sha256"]
    assert episode["tools"] == ["fold_confidence", "plm_profile", "retrieve_homologs"]
    for forbidden in ("sk-ant", "thinking", "/srv/", "/home/"):
        assert forbidden not in text
    assert all(b["type"] in ("text", "tool_use") for r in episode["replies"] for b in r["content"])
    cache = json.loads((DEMO / "retrieval_cache_demo.json").read_text(encoding="utf-8"))
    assert (
        len(cache["entries"]) == 1 and "/home/" not in json.dumps(cache) and "/srv/" not in json.dumps(cache)
    )


def test_retrieval_demo_runs_offline_and_serves_no_parent(capfd):  # capfd: two MCP subprocesses
    spec = importlib.util.spec_from_file_location("rag_demo", DEMO / "rag_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 0
    out = capfd.readouterr().out
    assert "three tools are available" in out and "retrieve_homologs(" in out
    assert "the server's cap is 90%" in out and "50.8% identical" in out
    assert "tool results identical to those the live model saw: True" in out


def test_deployed_demo_has_a_landing_page_and_judge_stays_locked():
    """What a visitor of the public demo service sees, and the one endpoint that could spend stays closed."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    spec = importlib.util.spec_from_file_location("serve_demo", DEMO / "serve_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = TestClient(module.build_demo_app())
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "no API key" in page.text and "/docs" in page.text
    assert client.get("/health").status_code == 200
    body = {
        "sequence": json.loads((DEMO / "episode_broken.json").read_text())["sequence"],
        "mode": "agent",
        "model": "claude-opus-5-5",
    }
    assert client.post("/judge", json=body).status_code == 401
    assert "/" not in client.get("/openapi.json").json()["paths"]  # the landing page is not part of the API


def test_library_picks_the_episode_by_question_and_refuses_unknown_ones():
    episodes = [
        replay.load_episode(DEMO / "episode_broken.json"),
        replay.load_episode(DEMO / "episode_tolerated.json"),
    ]
    library = replay.ReplayLibrary(episodes)
    for episode in episodes:
        reply = library.complete(
            model=episode["model"],
            max_tokens=16000,
            messages=_first_messages(episode),
            tools=[],
            tool_choice=None,
            effort="high",
            timeout_s=60,
        )
        assert reply["stop_reason"] == "tool_use"
    unknown = [{"role": "user", "content": agent.render_agent("A" * 40)}]
    with pytest.raises(replay.ReplayMismatch, match="no recorded episode"):
        library.complete(
            model=episodes[0]["model"],
            max_tokens=16000,
            messages=unknown,
            tools=[],
            tool_choice=None,
            effort="high",
            timeout_s=60,
        )
    with pytest.raises(ValueError, match="share a prompt"):
        replay.ReplayLibrary([episodes[0], episodes[0]])


def test_service_demo_runs_offline_and_judges_both_variants(capfd):
    spec = importlib.util.spec_from_file_location("service_demo", DEMO / "service_demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main() == 0
    out = capfd.readouterr().out
    assert '"p_fold": 0.25' in out and '"p_fold": 0.85' in out
    assert out.count("HTTP 401") == 2
    assert "No API call was made." in out
