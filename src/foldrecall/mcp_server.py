"""MCP server exposing the two protein-evidence tools (tools.plm_profile, tools.fold_confidence).

Run it (stdio):  FOLDRECALL_TOOL_CACHE=/path/tool_cache.json python -m foldrecall.mcp_server
tools.ToolError is re-raised as mcp's ToolError, the only exception whose text MCP shows the caller. With
allowed_sequences, every other valid sequence gets one and the same refusal, so an agent cannot learn from
"not precomputed" that an edited sequence is a benchmark sequence.
"""

import logging
import sys
from collections.abc import Callable, Iterable
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as McpToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import tools

SERVER_NAME = "foldrecall-protein-tools"
INSTRUCTIONS = (
    "Two read-only tools that describe one protein sequence with protein-model outputs: plm_profile "
    "(likelihoods from the ESM-2 protein language model) and fold_confidence (confidence of the ESMFold "
    "structure predictor). Each takes a sequence of "
    f"{tools.MIN_LENGTH}-{tools.MAX_LENGTH} upper-case one-letter amino-acid codes, and the result depends "
    "only on that sequence."
)
NOT_ALLOWED = "this server answers only for the sequence(s) it was started for"

# The constraint is published in the schema and enforced by tools.validate_sequence, so the caller gets one
# clear message rather than pydantic's validation dump.
SequenceArg = Annotated[
    str,
    Field(
        description=tools.SEQUENCE_DESCRIPTION,
        json_schema_extra={
            "pattern": tools.SEQUENCE_PATTERN,
            "minLength": tools.MIN_LENGTH,
            "maxLength": tools.MAX_LENGTH,
        },
    ),
]
READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


def build_server(allowed_sequences: Iterable[str] | None = None) -> MCPServer:
    """The server; tools read the cache configured in tools (tools.configure or the environment)."""
    allowed = None if allowed_sequences is None else frozenset(allowed_sequences)
    srv = MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)

    def answer(fn: Callable[[str], dict[str, Any]], sequence: str) -> dict[str, Any]:
        """Validate, apply the allow-list, call; anticipated failures become readable MCP errors."""
        try:
            seq = tools.validate_sequence(sequence)
            if allowed is not None and seq not in allowed:
                raise McpToolError(NOT_ALLOWED)
            return fn(seq)
        except tools.ToolError as e:
            raise McpToolError(str(e)) from e

    @srv.tool(name="plm_profile", description=tools.PLM_DESCRIPTION, annotations=READ_ONLY)
    def plm_profile(sequence: SequenceArg) -> tools.PlmProfile:
        return tools.PlmProfile.model_validate(answer(tools.plm_profile, sequence))

    @srv.tool(name="fold_confidence", description=tools.FOLD_DESCRIPTION, annotations=READ_ONLY)
    def fold_confidence(sequence: SequenceArg) -> tools.FoldConfidence:
        return tools.FoldConfidence.model_validate(answer(tools.fold_confidence, sequence))

    return srv


def main() -> None:
    """stdio entry point. The cache is loaded before the server starts, so a missing or broken cache stops
    the process with a message on stderr instead of failing every call."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    try:
        tools.get_cache()
    except tools.ToolError as e:
        print(f"foldrecall.mcp_server: {e} (see the warning above; set {tools.CACHE_ENV})", file=sys.stderr)
        raise SystemExit(2) from None
    build_server().run("stdio")


if __name__ == "__main__":
    main()
