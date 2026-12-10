"""The FastAPI service of the repository with a replayed model behind /judge: no API key, no credit, no GPU.

    python demo/serve_demo.py            # serves http://127.0.0.1:8000 (Ctrl-C to stop; HOST, PORT to change)
    bash   demo/curl_demo.sh             # in a second terminal: the requests of demo/DEMO.md

Only the model's replies are replayed (src/foldrecall/replay.py); the demo token is public and protects
nothing."""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

DEMO_TOKEN = "demo-token-for-local-use-only"
os.environ.setdefault("FOLDRECALL_SERVICE_TOKEN", DEMO_TOKEN)

from foldrecall import agent, replay, service, tools  # noqa: E402
from foldrecall.judge import Judge  # noqa: E402

CACHE = HERE / "tool_cache_demo.json"
EPISODES = [HERE / "episode_broken.json", HERE / "episode_tolerated.json"]


LANDING = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>fold-recall demo service</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#222}
code,pre{background:#f3f3f3;border-radius:3px}code{padding:0 .25em}pre{padding:.75em;overflow-x:auto}</style></head>
<body><h1>fold-recall demo service</h1>
<p>A FastAPI service over two protein-model tools, with a guarded <code>/judge</code> endpoint that runs a tool-using
agent. <strong>This is the offline demo:</strong> the model's replies are recordings of a real run, there is no API key
on this server and nothing here can spend money. Only the two recorded sequences are answered.</p>
<ul><li><a href="/docs">/docs</a>: the API, with its schemas</li><li><a href="/health">/health</a>: is it up</li>
<li><a href="/tools">/tools</a>: the two tools</li></ul>
<p>Ask for a recorded judgement (the demo token is public and protects nothing):</p>
<pre>curl -sS -X POST $URL/judge -H "Authorization: Bearer demo-token-for-local-use-only" \\
  -H "Content-Type: application/json" \\
  -d '{"sequence": "SISSRVKSKRIQLGLNQAELAQKVGTTQQSIEQLENGKTKRPRFLPELDSALGVSVDWLLN", "mode": "agent",
       "model": "claude-opus-5-5"}'</pre>
<p>Code, protocol and results: see the project's README.</p></body></html>
"""


def build_demo_app():
    """The real app over the demo tool table, with a Judge whose model is the recording."""
    from fastapi.responses import HTMLResponse

    tools.configure(CACHE)
    chat = replay.ReplayLibrary([replay.load_episode(p) for p in EPISODES])
    judge = Judge(
        chat,
        agent.InProcessTools.from_module("foldrecall.tools"),
        agent.Limits(per_item_cap_usd=1.0),
        agent.Budget(5.0),
    )
    app = service.create_app(judge=judge)

    @app.get("/", include_in_schema=False, response_class=HTMLResponse)
    def landing() -> str:
        return LANDING

    return app


def main() -> int:
    import uvicorn

    print(f"demo token: {os.environ['FOLDRECALL_SERVICE_TOKEN']}   (see demo/DEMO.md for requests)")
    # 127.0.0.1 unless HOST says otherwise (the container image sets 0.0.0.0, behind a port published on localhost)
    uvicorn.run(
        build_demo_app(),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
