"""The MCP server driven through a real MCP client: in process (direct dispatch and JSON-RPC over memory
streams) and as a subprocess over stdio, the way an agent or a desktop assistant starts it."""

import asyncio
import json
import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters  # noqa: E402
from test_tools import KNOWN, OTHER, UNCACHED, write_synthetic_cache  # noqa: E402

from foldrecall import mcp_server, tools  # noqa: E402

SRC = str(pathlib.Path(tools.__file__).resolve().parents[1])
# auto: in-process direct dispatch; legacy: initialize handshake and JSON-RPC framing over memory streams.
MODES = ["auto", "legacy"]


@pytest.fixture()
def cache_path(tmp_path, monkeypatch):
    monkeypatch.delenv(tools.LIVE_ENV, raising=False)
    path = tmp_path / "tool_cache.json"
    write_synthetic_cache(path)
    tools.configure(path)
    yield path
    tools.configure(None)


def session(target, mode, work):
    """Open a client on target, run work(client), close."""

    async def go():
        async with Client(target, mode=mode) as c:
            return await work(c)

    return asyncio.run(go())


def text_of(result) -> str:
    return "\n".join(getattr(b, "text", "") for b in result.content)


def call(target, name, args, mode="auto"):
    return session(target, mode, lambda c: c.call_tool(name, args))


def listed(target, mode="auto"):
    async def work(c):
        return (await c.list_tools()).tools

    return {t.name: t for t in session(target, mode, work)}


@pytest.mark.parametrize("mode", MODES)
def test_two_tools_with_descriptions_and_schemas(cache_path, mode):
    specs = listed(mcp_server.build_server(), mode)
    assert set(specs) == {"plm_profile", "fold_confidence"}
    assert specs["plm_profile"].description == tools.PLM_DESCRIPTION
    assert specs["fold_confidence"].description == tools.FOLD_DESCRIPTION
    for t in specs.values():
        schema = t.input_schema
        assert schema["required"] == ["sequence"] and set(schema["properties"]) == {"sequence"}
        seq = schema["properties"]["sequence"]
        assert (seq["type"], seq["pattern"], seq["minLength"], seq["maxLength"]) == (
            "string",
            tools.SEQUENCE_PATTERN,
            tools.MIN_LENGTH,
            tools.MAX_LENGTH,
        )
        assert seq["description"] == tools.SEQUENCE_DESCRIPTION
        assert t.annotations.read_only_hint and t.annotations.idempotent_hint
    assert {"length", "mean_pll", "lowest_positions", "calibration"} <= set(
        specs["plm_profile"].output_schema["properties"]
    )
    assert {"length", "mean_plddt", "low_confidence_segments", "calibration"} <= set(
        specs["fold_confidence"].output_schema["properties"]
    )


@pytest.mark.parametrize("mode", MODES)
def test_a_call_returns_exactly_the_tool_output(cache_path, mode):
    srv = mcp_server.build_server()
    for name, fn in (("plm_profile", tools.plm_profile), ("fold_confidence", tools.fold_confidence)):
        for seq in (KNOWN, OTHER):
            r = call(srv, name, {"sequence": seq}, mode)
            want = json.loads(json.dumps(fn(seq)))
            assert not r.is_error
            assert r.structured_content == want
            assert json.loads(text_of(r)) == want


@pytest.mark.parametrize("mode", MODES)
def test_errors_reach_the_client_as_readable_text(cache_path, mode):
    srv = mcp_server.build_server()
    cases = [
        ("plm_profile", {"sequence": KNOWN.lower()}, "outside the 20 standard amino acids"),
        ("fold_confidence", {"sequence": KNOWN[:10] + "X" + KNOWN[11:]}, "first at position 11"),
        ("plm_profile", {"sequence": "ACDE"}, "length 4"),
        ("fold_confidence", {"sequence": UNCACHED}, "no precomputed result"),
        ("plm_profile", {}, "sequence"),  # missing argument (schema validation)
        ("plm_profile", {"sequence": 12345}, "sequence"),  # wrong type
    ]
    for name, args, needle in cases:
        r = call(srv, name, args, mode)
        assert r.is_error, (name, args)
        assert needle in text_of(r), (needle, text_of(r))
        assert "Traceback" not in text_of(r)


def test_a_crash_keeps_its_text_on_the_server(cache_path, monkeypatch):
    def boom(sequence):
        raise RuntimeError("internal detail 7f3a")

    monkeypatch.setattr(tools, "plm_profile", boom)
    r = call(mcp_server.build_server(), "plm_profile", {"sequence": KNOWN})
    assert r.is_error and text_of(r).startswith("Error executing tool plm_profile")
    assert "7f3a" not in text_of(r)


def test_allow_list_refuses_every_other_sequence_the_same_way(cache_path):
    srv = mcp_server.build_server(allowed_sequences=[KNOWN])
    assert not call(srv, "plm_profile", {"sequence": KNOWN}).is_error
    cached, uncached = (
        call(srv, "plm_profile", {"sequence": OTHER}),
        call(srv, "plm_profile", {"sequence": UNCACHED}),
    )
    assert cached.is_error and uncached.is_error
    assert text_of(cached) == text_of(uncached)  # cache membership is not revealed
    assert mcp_server.NOT_ALLOWED in text_of(cached)
    bad = call(srv, "fold_confidence", {"sequence": "xyz"})
    assert bad.is_error and "invalid sequence" in text_of(bad)


def _stdio(cache: pathlib.Path) -> StdioServerParameters:
    env = {"PYTHONPATH": SRC, "PYTHONDONTWRITEBYTECODE": "1", tools.CACHE_ENV: str(cache)}
    return StdioServerParameters(command=sys.executable, args=["-m", "foldrecall.mcp_server"], env=env)


def test_stdio_entry_point_serves_results_and_errors(cache_path):
    params = _stdio(cache_path)

    async def work(c):
        names = sorted(t.name for t in (await c.list_tools()).tools)
        ok = await c.call_tool("fold_confidence", {"sequence": KNOWN})
        bad = await c.call_tool("plm_profile", {"sequence": UNCACHED})
        return names, ok, bad

    names, ok, bad = session(params, "auto", work)
    assert names == ["fold_confidence", "plm_profile"]
    assert not ok.is_error and json.loads(text_of(ok)) == json.loads(json.dumps(tools.fold_confidence(KNOWN)))
    assert bad.is_error and "no precomputed result" in text_of(bad)


def test_stdio_entry_point_refuses_to_start_without_a_cache(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in (tools.CACHE_ENV, "FOLDRECALL_RUNS")}
    env.update(PYTHONPATH=SRC, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(
        [sys.executable, "-m", "foldrecall.mcp_server"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 2 and "not available" in r.stderr
