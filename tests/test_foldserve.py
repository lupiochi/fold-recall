"""fold_sequence over MCP (in process) and over HTTP (TestClient), with a fake engine."""

import asyncio

import numpy as np
import pytest

pytest.importorskip("mcp")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from mcp import Client  # noqa: E402

from foldrecall import fold3_templates as ft  # noqa: E402
from foldrecall import foldserve, foldtool  # noqa: E402

SEQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"


def make_tool() -> foldtool.FoldTool:
    coef = np.zeros(len(ft.FEATURES))
    return foldtool.FoldTool(
        foldtool.FakeEngine(),
        foldtool.TableTemplates({}),
        ft.Router(coef, 0.0, (), ()),
        (np.array([0.0, 100.0]), np.array([0.2, 0.9]), "cal0"),
        pool_hash="p",
    )


def test_http_fold_and_errors():
    with TestClient(foldserve.create_app(make_tool())) as c:
        ok = c.post("/fold", json={"sequence": SEQ})
        assert ok.status_code == 200
        body = ok.json()
        assert (
            body["length"] == len(SEQ)
            and body["source"] == "engine"
            and body["format"] == foldtool.TOOL_FORMAT
        )
        again = c.post("/fold", json={"sequence": SEQ}).json()
        assert again["cache_key"] == body["cache_key"] and c.get("/health").json()["cache_hits"] == 1
        bad = c.post("/fold", json={"sequence": "ACDXZ" * 10})
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_sequence"
        assert c.post("/fold", json={"sequence": SEQ, "extra": 1}).status_code == 422


def test_mcp_lists_one_read_only_tool_and_calls_it():
    server = foldserve.build_server(make_tool())

    async def go():
        async with Client(server, mode="auto") as client:
            listed = await client.list_tools()
            result = await client.call_tool("fold_sequence", {"sequence": SEQ})
            return listed, result

    listed, result = asyncio.run(go())
    tools_ = listed.tools if hasattr(listed, "tools") else listed
    assert [t.name for t in tools_] == ["fold_sequence"]
    assert tools_[0].annotations.read_only_hint is True
    text = "".join(getattr(b, "text", "") for b in result.content)
    assert '"source"' in text and '"engine"' in text
