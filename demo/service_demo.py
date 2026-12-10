"""Send the requests of demo/DEMO.md in one process with FastAPI's test client (no server, no socket).

    python demo/service_demo.py

Same application as demo/serve_demo.py, replayed model, no API call; the output is the text in
demo/expected_service_output.txt.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import serve_demo  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from foldrecall import replay  # noqa: E402


def show(title: str, response, keep=None, width: int = 700) -> None:
    body = response.json()
    if keep:
        body = {k: body[k] for k in keep if k in body}
    text = json.dumps(body, ensure_ascii=False)
    print(f"\n{title}\n  -> HTTP {response.status_code} {text[:width]}{' ...' if len(text) > width else ''}")


def main() -> int:
    client = TestClient(serve_demo.build_demo_app())
    broken = replay.load_episode(serve_demo.EPISODES[0])["sequence"]
    tolerated = replay.load_episode(serve_demo.EPISODES[1])["sequence"]
    auth = {"Authorization": f"Bearer {serve_demo.DEMO_TOKEN}"}
    model = "claude-opus-5-5"

    print("fold-recall service demo: the real FastAPI app, a replayed model behind /judge (no API call)")
    show("GET /health", client.get("/health"))
    names = [t["name"] for t in client.get("/tools").json()]
    print(f"\nGET /tools\n  -> the two tools and their JSON schemas: {names}")
    r = client.post("/profile", json={"sequence": tolerated})
    body = r.json()
    print(
        f"\nPOST /profile (a sequence in the demo table)\n  -> HTTP {r.status_code}; ESM-2 mean log-likelihood "
        f"{body['plm_profile']['mean_pll']}, ESMFold mean pLDDT {body['fold_confidence']['mean_plddt']}"
    )
    show("POST /profile with an invalid sequence", client.post("/profile", json={"sequence": "ACD*"}))
    show(
        "POST /judge without a token",
        client.post("/judge", json={"sequence": broken, "mode": "agent", "model": model}),
    )
    show(
        "POST /judge with a wrong token",
        client.post(
            "/judge",
            headers={"Authorization": "Bearer nope-nope-nope-nope"},
            json={"sequence": broken, "mode": "agent", "model": model},
        ),
    )
    keep = [
        "mode",
        "model",
        "p_fold",
        "p_fold_ok",
        "turns",
        "stop",
        "cost_usd",
        "spent_total_usd",
        "problems",
    ]
    for label, seq in (("broken variant", broken), ("tolerated variant", tolerated)):
        r = client.post("/judge", headers=auth, json={"sequence": seq, "mode": "agent", "model": model})
        show(f"POST /judge (agent mode, the {label})", r, keep)
        calls = [(c["name"], c["status"]) for c in r.json()["tool_calls"]]
        print(f"  tool calls the model made: {calls}")
    show(
        "POST /judge for a sequence nobody recorded (the replay refuses)",
        client.post("/judge", headers=auth, json={"sequence": "A" * 40, "mode": "agent", "model": model}),
        keep,
    )
    show("GET /health again (the ledger and request counter moved)", client.get("/health"))
    print("\nNo API call was made.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
