"""The service with a self-served model behind /judge (any OpenAI-format server): no Anthropic key.

    FOLDRECALL_OPENAI_BASE_URL=http://127.0.0.1:11434/v1  FOLDRECALL_OPENAI_MODEL=qwen3:4b \\
    FOLDRECALL_TOOL_CACHE=demo/tool_cache_demo.json  FOLDRECALL_SERVICE_TOKEN=<16 characters or more> \\
        uvicorn --factory foldrecall.local:create_app --workers 1

Optional env: FOLDRECALL_OPENAI_TAG, _KEY_FILE, _EXTRA_BODY, _MAX_TOKENS, _TIMEOUT_S, _INPUT_USD_PER_MTOK and
_OUTPUT_USD_PER_MTOK (default 0, so spending caps never bind). Agent mode needs a server that returns
`tool_calls`. """

from __future__ import annotations

import json
import logging
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from foldrecall import agent, llm, models, service
from foldrecall.judge import Judge
from foldrecall.openai_compat import OpenAICompatChat

log = logging.getLogger(__name__)

BASE_URL_ENV = "FOLDRECALL_OPENAI_BASE_URL"
MODEL_ENV = "FOLDRECALL_OPENAI_MODEL"
TAG_ENV = "FOLDRECALL_OPENAI_TAG"
KEY_FILE_ENV = "FOLDRECALL_OPENAI_KEY_FILE"
EXTRA_BODY_ENV = "FOLDRECALL_OPENAI_EXTRA_BODY"
MAX_TOKENS_ENV = "FOLDRECALL_OPENAI_MAX_TOKENS"
TIMEOUT_ENV = "FOLDRECALL_OPENAI_TIMEOUT_S"
INPUT_PRICE_ENV = "FOLDRECALL_OPENAI_INPUT_USD_PER_MTOK"
OUTPUT_PRICE_ENV = "FOLDRECALL_OPENAI_OUTPUT_USD_PER_MTOK"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TIMEOUT_S = 300.0
TAG_CHARS = 12


@dataclass(frozen=True)
class Settings:
    """One self-served model behind /judge."""

    base_url: str
    model: str
    tag: str
    key_file: str | None = None
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_s: float = DEFAULT_TIMEOUT_S
    input_usd_per_mtok: float = 0.0
    output_usd_per_mtok: float = 0.0
    request_cap_usd: float = service.DEFAULT_REQUEST_CAP_USD
    global_cap_usd: float = service.DEFAULT_GLOBAL_CAP_USD


def default_tag(model: str) -> str:
    """The letters and digits of the model's own name, without the organisation: Qwen/Qwen3-8B -> qwen38b."""
    return re.sub(r"[^A-Za-z0-9]", "", model.rsplit("/", 1)[-1]).lower()[:TAG_CHARS]


def _number(env: Mapping[str, str], name: str, default: float, minimum: float) -> float:
    text = env.get(name, "").strip()
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        value = float("nan")
    if not minimum <= value < float("inf"):
        raise ValueError(f"{name} must be a number, {minimum:g} or more")
    return value


def settings_from_env(env: Mapping[str, str] | None = None) -> Settings:
    """The settings the environment describes. A ValueError names the variable, never its value."""
    env = os.environ if env is None else env
    base_url, model = env.get(BASE_URL_ENV, "").strip(), env.get(MODEL_ENV, "").strip()
    for name, value in ((BASE_URL_ENV, base_url), (MODEL_ENV, model)):
        if not value:
            raise ValueError(f"{name} is not set")
    extra: Any = {}
    if env.get(EXTRA_BODY_ENV, "").strip():
        try:
            extra = json.loads(env[EXTRA_BODY_ENV])
        except ValueError:
            extra = None
        if not isinstance(extra, dict):
            raise ValueError(f"{EXTRA_BODY_ENV} must be a JSON object")
    max_tokens = _number(env, MAX_TOKENS_ENV, DEFAULT_MAX_TOKENS, 1)
    if max_tokens != int(max_tokens):
        raise ValueError(f"{MAX_TOKENS_ENV} must be a whole number")
    timeout_s = _number(env, TIMEOUT_ENV, DEFAULT_TIMEOUT_S, 1)
    request_cap = _number(env, service.REQUEST_CAP_ENV, service.DEFAULT_REQUEST_CAP_USD, 0)
    global_cap = _number(env, service.GLOBAL_CAP_ENV, service.DEFAULT_GLOBAL_CAP_USD, 0)
    for name, value in ((service.REQUEST_CAP_ENV, request_cap), (service.GLOBAL_CAP_ENV, global_cap)):
        if value <= 0:
            raise ValueError(f"{name} must be a positive number of US dollars")
    return Settings(
        base_url=base_url,
        model=model,
        tag=env.get(TAG_ENV, "").strip() or default_tag(model),
        key_file=env.get(KEY_FILE_ENV, "").strip() or None,
        extra_body=extra,
        max_tokens=int(max_tokens),
        timeout_s=timeout_s,
        input_usd_per_mtok=_number(env, INPUT_PRICE_ENV, 0.0, 0),
        output_usd_per_mtok=_number(env, OUTPUT_PRICE_ENV, 0.0, 0),
        request_cap_usd=request_cap,
        global_cap_usd=global_cap,
    )


def read_key(key_file: str | Path) -> str:
    """The one key in a key file, under the rules of llm.make_client: a regular file nobody else can read,
    holding exactly one word. Errors name the path and the reason, never the content."""
    path = Path(key_file).expanduser()
    text = None
    failure = None
    try:
        mode = path.stat().st_mode
        if not stat.S_ISREG(mode):
            failure = "is not a regular file"
        elif mode & 0o077:
            failure = f"is readable by group or others; run: chmod 600 {path}"
        else:
            text = path.read_text(encoding="utf-8")
    except Exception as exc:
        failure = f"cannot be read ({type(exc).__name__})"  # only the type: no bytes of the file
    if failure is None and (not text or len(text.split()) != 1):
        failure = "must contain exactly one key and nothing else"
    if failure is not None or text is None:
        raise llm.HarnessError(f"key file {path} {failure}")
    return text.strip()


def build_judge(settings: Settings, transport: Any = None) -> Judge:
    """Register the model and build the Judge that asks it. `transport` replaces the network in tests.

    Raises ValueError when the model or its tag cannot be registered (a name or tag of the study's own models,
    a tag in use) and llm.HarnessError for an unusable key file.
    """
    models.register(settings.model, settings.tag, settings.input_usd_per_mtok, settings.output_usd_per_mtok)
    key = read_key(settings.key_file) if settings.key_file else None
    chat = OpenAICompatChat(settings.base_url, key, extra_body=dict(settings.extra_body), transport=transport)
    limits = agent.Limits(
        per_item_cap_usd=settings.request_cap_usd,
        max_tokens=settings.max_tokens,
        timeout_s=settings.timeout_s,
    )
    return Judge(
        chat,
        agent.InProcessTools.from_module("foldrecall.tools"),
        limits,
        agent.Budget(settings.global_cap_usd),
    )


def create_app(settings: Settings | None = None, cache_path: str | None = None, transport: Any = None):
    """The app of foldrecall.service with the self-served model behind /judge.

    Unlike the Claude service, the model client is built here, not on the first request: a server that
    cannot ask its only model should fail when it starts.
    """
    settings = settings_from_env() if settings is None else settings
    judge = build_judge(settings, transport)
    app = service.create_app(cache_path=cache_path, judge=judge)
    describe = judge.chat.describe()  # type: ignore[attr-defined]
    app.state.local_model = {"model": settings.model, "tag": settings.tag, **describe}
    log.info("judging with %s (tag %s) at %s", settings.model, settings.tag, describe["base_url"])
    return app
