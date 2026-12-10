"""`fold_sequence` served two ways: an MCP server and a small FastAPI app.

Both are separate from `mcp_server.py` and `service.py` on purpose: the part-1 agent must never be handed a tool that names the
template of a sequence (it would reveal a benchmark protein). The tools here are read-only and need a `foldtool.FoldTool`.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from . import foldtool as ftool
from .tools import ToolError

SERVER_NAME = "foldrecall-fold-sequence"
DESCRIPTION = (
    "Predict the C-alpha structure of one protein sequence (20-400 standard amino acids). Returns the coordinates, the per-residue "
    "and mean pLDDT, a calibrated predicted TM-score, which source made the structure (the engine alone, or the template-completed "
    "model when the router predicts a gain), the router's features and decision, and the template used (identity, E-value, "
    "coverage). A near-identical template in the pool is flagged: then the answer is recall, not prediction. Read-only."
)
READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
SequenceArg = Annotated[
    str,
    Field(
        description="one-letter amino-acid codes, upper case, standard 20 letters",
        json_schema_extra={"minLength": ftool.HARD_MIN, "maxLength": ftool.HARD_MAX},
    ),
]
STATUS = {
    "invalid_sequence": 422,
    "engine_unavailable": 503,
    "template_search_unavailable": 503,
    "artefact_mismatch": 500,
}


def build_server(tool: ftool.FoldTool) -> MCPServer:
    srv = MCPServer(SERVER_NAME, instructions=DESCRIPTION)

    @srv.tool(name="fold_sequence", description=DESCRIPTION, annotations=READ_ONLY)
    def fold_sequence(sequence: SequenceArg, templates: bool = True) -> ftool.FoldResult:
        try:
            return tool.fold_sequence(sequence, templates=templates)
        except ToolError as error:
            raise McpToolError(str(error)) from error

    return srv


class FoldRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sequence: str = Field(min_length=1, max_length=2000)
    templates: bool = True


def create_app(tool: ftool.FoldTool) -> FastAPI:
    app = FastAPI(title="foldrecall fold_sequence", version="1", description=DESCRIPTION)

    @app.exception_handler(ToolError)
    async def tool_error(_: Request, exc: ToolError) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": exc.code, "message": str(exc)}}, status_code=STATUS.get(exc.code, 400)
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": {"id": tool.engine.id, "version": tool.engine.version},
            "calibration": tool.calibration,
            "cache_hits": tool.cache_hits,
        }

    @app.post("/fold", response_model=ftool.FoldResult)
    def fold(req: FoldRequest) -> ftool.FoldResult:
        return tool.fold_sequence(req.sequence, templates=req.templates)

    return app
