"""HTTP API over the protein-evidence tools, plus a guarded /judge endpoint that spends API credit.

    GET /health, GET /tools, POST /profile {"sequence"}, POST /judge {"sequence", "mode", "model"}

Run with ONE worker (the spending ledger lives in the process):
    FOLDRECALL_TOOL_CACHE=/path/tool_cache.json FOLDRECALL_SERVICE_TOKEN=<16+ chars> \\
        uvicorn --factory foldrecall.service:create_app --workers 1
/judge is off (403) without a token, needs a Bearer token and answers 402 when the cap cannot pay.
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
from typing import Any, Literal

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import agent, llm, tools
from .judge import MODES, Judge, JudgeBusy, JudgeResult, build_judge

log = logging.getLogger(__name__)

MAX_BODY_BYTES = 4096  # a 120-residue request is about 150 bytes
TOOL_ERROR_STATUS = {
    "invalid_sequence": 422,
    "not_cached": 404,
    "cache_unavailable": 503,
    "live_unavailable": 503,
}
HTTP_CODES = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    422: "invalid_request",
    501: "not_implemented",
}

TOKEN_ENV = "FOLDRECALL_SERVICE_TOKEN"
MIN_TOKEN_CHARS = 16
KEY_FILE_ENV = "FOLDRECALL_KEY_FILE"
DEFAULT_KEY_FILE = "~/.config/fold-recall/anthropic_key"
REQUEST_CAP_ENV = "FOLDRECALL_JUDGE_REQUEST_CAP_USD"
DEFAULT_REQUEST_CAP_USD = 0.25
GLOBAL_CAP_ENV = "FOLDRECALL_JUDGE_CAP_USD"
DEFAULT_GLOBAL_CAP_USD = 1.00
JUDGE_TIMEOUT_S = 120.0


class SequenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sequence: str = Field(
        pattern=tools.SEQUENCE_PATTERN,
        min_length=tools.MIN_LENGTH,
        max_length=tools.MAX_LENGTH,
        description=tools.SEQUENCE_DESCRIPTION,
    )


def _model_names(schema: dict[str, Any]) -> None:
    """The documented choices: the models that have a price when the schema is written."""
    schema["enum"] = sorted(llm.PRICES)


class JudgeRequest(SequenceRequest):
    mode: Literal["direct", "agent"]
    model: str = Field(
        max_length=200,
        json_schema_extra=_model_names,
        description="a model with a registered price: a Claude model of the study, or a model the server "
        "added with foldrecall.models (a self-hosted one, see foldrecall.local)",
    )

    @field_validator("model")
    @classmethod
    def _has_a_price(cls, value: str) -> str:
        # Checked at request time so models registered after import are accepted; the refused name is not echoed.
        if value not in llm.PRICES:
            raise ValueError("not a model with a registered price")
        return value


class ProfileResponse(BaseModel):
    plm_profile: tools.PlmProfile
    fold_confidence: tools.FoldConfidence


class RequestCounter:
    """Requests seen by this process (all paths, rejected ones included), and how many ended in an error."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total = 0
        self.errors = 0

    def add(self, status: int) -> None:
        with self._lock:
            self.total += 1
            self.errors += status >= 400

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"total": self.total, "errors": self.errors}


def error_body(code: str, message: str, details: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The one error shape of this service."""
    return {"error": {"code": code, "message": message, "details": details or []}}


class ServiceError(Exception):
    """A refusal with its own status and code, written for the client (no path, no secret, no trace)."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
        details: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.headers, self.details = headers, details


class GuardMiddleware:
    """Counts every request and refuses bodies over max_bytes (by Content-Length, or while a chunked body
    arrives) before any parsing. Pure ASGI: the body is read once, bounded, then replayed to the app."""

    def __init__(self, app: ASGIApp, max_bytes: int, counter: RequestCounter):
        self.app, self.max_bytes, self.counter = app, max_bytes, counter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        status = {"code": 500}

        async def counted_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            length = dict(scope.get("headers", [])).get(b"content-length")
            too_big = length is not None and (not length.isdigit() or int(length) > self.max_bytes)
            body, more = b"", not too_big
            while more:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body += message.get("body", b"")
                more = message.get("more_body", False)
                too_big = len(body) > self.max_bytes
                more = more and not too_big
            if too_big:
                resp = JSONResponse(
                    error_body("payload_too_large", f"request body over {self.max_bytes} bytes"),
                    status_code=413,
                )
                await resp(scope, receive, counted_send)
                return
            replayed = False

            async def replay() -> Message:
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay, counted_send)
        finally:
            self.counter.add(status["code"])


def service_token() -> str:
    """The /judge token from the environment, or "" (judging off) when it is unset, blank or too short."""
    token = os.environ.get(TOKEN_ENV, "").strip()
    if token and len(token) < MIN_TOKEN_CHARS:
        log.warning("%s is shorter than %d characters, so /judge stays disabled", TOKEN_ENV, MIN_TOKEN_CHARS)
        return ""
    return token


def dollars_from_env(name: str, default: float) -> float:
    """A positive, finite dollar amount from the environment, or the default when the variable is unset."""
    text = os.environ.get(name, "").strip()
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not 0 < value < float("inf"):
        raise ValueError(f"{name} must be a positive number of US dollars")
    return value


def create_app(cache_path: str | None = None, judge: Judge | None = None) -> FastAPI:
    """The app. cache_path, if given, re-points the tools at that cache (tests); judge, if given, serves /judge.

    Nothing is loaded until the first request; the token and caps are read here, the key file is not.
    """
    if cache_path is not None:
        tools.configure(cache_path)
    token = service_token()
    limits: agent.Limits | None = None
    global_cap = DEFAULT_GLOBAL_CAP_USD
    if judge is None and token:
        limits = agent.Limits(
            per_item_cap_usd=dollars_from_env(REQUEST_CAP_ENV, DEFAULT_REQUEST_CAP_USD),
            timeout_s=JUDGE_TIMEOUT_S,
        )
        global_cap = dollars_from_env(GLOBAL_CAP_ENV, DEFAULT_GLOBAL_CAP_USD)
    app = FastAPI(
        title="foldrecall protein tools",
        version="1",
        description="Precomputed ESM-2 and ESMFold evidence for one protein sequence, and a "
        "guarded endpoint that asks a Claude model the registered question about it.",
    )
    counter = RequestCounter()
    app.state.counter = counter
    judges: dict[str, Judge | None] = {"judge": judge}
    app.state.judges = judges
    build_lock = threading.Lock()
    app.add_middleware(GuardMiddleware, max_bytes=MAX_BODY_BYTES, counter=counter)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Location, message and type only: the rejected input is not echoed back.
        details = [
            {
                "loc": [str(p) for p in e.get("loc", ())],
                "msg": str(e.get("msg", "")),
                "type": str(e.get("type", "")),
            }
            for e in exc.errors()
        ]
        return JSONResponse(
            error_body("invalid_request", "the request does not match the schema", details), status_code=422
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "request refused"
        return JSONResponse(
            error_body(HTTP_CODES.get(exc.status_code, "http_error"), message),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(tools.ToolError)
    async def tool_error(_: Request, exc: tools.ToolError) -> JSONResponse:
        return JSONResponse(error_body(exc.code, str(exc)), status_code=TOOL_ERROR_STATUS.get(exc.code, 400))

    @app.exception_handler(ServiceError)
    async def service_error(_: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            error_body(exc.code, exc.message, exc.details), status_code=exc.status, headers=exc.headers
        )

    @app.exception_handler(Exception)
    async def crash(request: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
        return JSONResponse(error_body("internal_error", "internal error"), status_code=500)

    expected = token.encode("utf-8", "surrogateescape")

    def require_token(request: Request) -> None:
        """Runs before the body is validated. Says nothing about the token beyond missing-or-wrong."""
        if not token:
            raise ServiceError(
                403, "judge_disabled", "judging is disabled on this server (no service token is configured)"
            )
        scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
        given = supplied.strip().encode("utf-8", "surrogateescape")
        if scheme.lower() != "bearer" or not hmac.compare_digest(given, expected):
            log.info("refused a /judge request: missing or wrong bearer token")
            raise ServiceError(
                401,
                "unauthorized",
                "this endpoint needs the header 'Authorization: Bearer <token>'",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def current_judge() -> Judge:
        """The judge, built on first use. A failed build is not remembered: the next request tries again."""
        with build_lock:
            if judges["judge"] is None:
                assert limits is not None  # set whenever a token is configured
                key_file = os.environ.get(KEY_FILE_ENV) or DEFAULT_KEY_FILE
                try:
                    judges["judge"] = build_judge(key_file, limits, global_cap)
                except llm.HarnessError as exc:
                    # The message names the path and the reason, never the key; it stays in the server log.
                    log.warning("judging unavailable: %s", exc)
                    raise ServiceError(
                        503,
                        "judge_unavailable",
                        "judging is not available on this server: no usable API key is configured",
                    ) from None
            return judges["judge"]

    @app.get("/health")
    def health() -> dict[str, Any]:
        try:
            cache = tools.get_cache()
            cache_state = {"available": True, "sequences": len(cache.entries)}
        except tools.ToolError:
            cache_state = {"available": False, "sequences": 0}
        # Judging is reported from the configuration alone: this never builds the client or reads the key.
        return {
            "status": "ok",
            "cache": cache_state,
            "live": tools.live_enabled(),
            "judge": {"enabled": bool(token), "mode_available": list(MODES)},
            "requests": counter.snapshot(),
        }

    @app.get("/tools")
    def list_tools() -> list[dict[str, Any]]:
        return tools.tool_specs()

    @app.post("/profile", response_model=ProfileResponse)
    def profile(req: SequenceRequest) -> dict[str, Any]:
        return {
            "plm_profile": tools.plm_profile(req.sequence),
            "fold_confidence": tools.fold_confidence(req.sequence),
        }

    @app.post(
        "/judge",
        response_model=JudgeResult,
        dependencies=[Depends(require_token)],
        responses={
            401: {"description": "unauthorized: missing or wrong bearer token"},
            402: {"description": "budget_exhausted: the server's spending cap cannot pay for the next call"},
            403: {"description": "judge_disabled: no service token is configured"},
            429: {"description": "busy: another judging request is running"},
            503: {"description": "judge_unavailable: no usable API key on the server"},
        },
    )
    def judge_sequence(req: JudgeRequest) -> JudgeResult:
        """Ask a Claude model the registered question about one sequence; costs API credit.

        mode "direct": one call, the registered main prompt, no tools. mode "agent": the tool-arm agent (plm_profile,
        fold_confidence; at most 6 model and 6 tool calls). Tools answer only for sequences with a precomputed result
        unless FOLDRECALL_TOOLS_LIVE=1 (needs a GPU). A stop other than "final" is still a 200; only the server-wide
        cap turns into an error (402).
        """
        try:
            result = current_judge().run(req.mode, req.model, req.sequence)
        except JudgeBusy:
            raise ServiceError(
                429, "busy", "another judging request is running; try again when it has finished"
            ) from None
        if result.stop == "global_budget_exhausted":
            spent = {
                "stop": result.stop,
                "turns": result.turns,
                "cost_usd": result.cost_usd,
                "spent_total_usd": result.spent_total_usd,
            }
            raise ServiceError(
                402,
                "budget_exhausted",
                "the server's spending cap for judging cannot pay for another model call",
                details=[spent],
            )
        return result

    return app
