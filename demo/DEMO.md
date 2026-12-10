# Demo: a tool-using Claude agent, a guarded API and an MCP tool server, offline in a minute

Nothing here calls the Anthropic API, needs a key, a GPU or the stability data. The model's replies are
**recordings of a real run** (2026-12-08, `claude-opus-5-5`, two development items of the 434 repressor domain);
everything around them is the real code.

```bash
pip install -e ".[agent]"          # Python >= 3.11
python demo/run_demo.py            # the agent, over a real MCP tool server (about 5 s)
python demo/service_demo.py        # the FastAPI service, all requests in one process (about 3 s)
```

![architecture](../results/figures/fig_architecture.png)

## 1. The agent (`python demo/run_demo.py`)

A matched pair: the same new amino acid (aspartate) at two positions of the same domain. Experiment says one
position breaks the domain (A49D, stability -0.61 kcal/mol, wild type +3.17) and one does not (E32D, +2.92).
For each variant the demo starts the MCP tool server as a subprocess, runs the LangGraph agent and prints what
happens (full output: [`expected_output.txt`](expected_output.txt)):

```
Item 'broken': SISSRVKSKR... (61 residues), model claude-opus-5-5
Turn 1: the model asks for 2 tool call(s)  [454 output tokens]
   -> fold_confidence(sequence=SISSRVKSKR...)  [ok]
      ESMFold mean pLDDT 83.1 (folded reference 81.3, shuffled 52.1); low-confidence segments: none
   -> plm_profile(sequence=SISSRVKSKR...)  [ok]
      ESM-2 mean log-likelihood -1.48 per residue (folded reference domains -1.93, shuffled -2.88);
        least likely residues: D49 -11.9, S1 -6.0
Turn 2: the model gives its final answer  [1426 output tokens]
Final answer, read with the same parser as the main experiment: p_fold = 0.25
...
pair score = 1.0  (1: the tolerated variant is rated above the broken one; chance level is 0.5)
```

The model never saw the wild type, yet the tool told it that residue 49 is wildly unlikely for ESM-2 (log-probability
-11.9) and it reasoned from there that an aspartate sits where the family has a buried hydrophobic residue. The demo
also shows what the model reads when a tool cannot answer (a sequence outside the table, an invalid sequence).

One pair, taken from two development items because it shows the mechanism; it says nothing about accuracy (the
measured accuracy is in the README).

## 2. The service (`python demo/service_demo.py`, or a real server)

```bash
python demo/serve_demo.py          # terminal 1: http://127.0.0.1:8000   (PORT=... to change)
bash   demo/curl_demo.sh           # terminal 2: the same requests with curl
```

| request | what it shows |
|---|---|
| `GET /health` | cache readable, judge enabled (a token is configured), request counters |
| `GET /tools` | the two tools with their JSON schemas (also served over MCP) |
| `POST /profile` | ESM-2 and ESMFold evidence for one sequence, validated, one error shape |
| `POST /judge` without a token | 401: the only endpoint that spends money is locked down |
| `POST /judge` with the token | the agent runs; the answer, its tool calls, the cost and the server ledger come back |
| `POST /judge` for a sequence nobody recorded | the replay refuses; the ledger charges the worst case of a call whose bill is unknown |

Output: [`expected_service_output.txt`](expected_service_output.txt). The demo token is public and protects nothing.
In the real service the token comes from `FOLDRECALL_SERVICE_TOKEN` (at least 16 characters; unset means `/judge` is off),
there is a per-request and a server-wide dollar cap, and only one judging request runs at a time.

## 3. What is real, what is replayed

| real | replayed |
|---|---|
| LangGraph graph (guard, model, tools, finalize), limits and budget checks | the model's two replies per item |
| MCP server over stdio, tool schemas, readable tool errors | |
| ESM-2 650M and ESMFold v1 numbers (precomputed table, 198 sequences) | |
| answer parser, cost accounting (from the recorded token counts) | |
| FastAPI validation, bearer token, ledger, error shape | |

The replay (`src/foldrecall/replay.py`) refuses any request that differs from the recording: another prompt, another
model, another number of turns, tool results that do not answer the recorded tool calls. A replay that answered
anything would prove nothing. `tests/test_replay.py` covers it, and checks that the shipped files carry no thinking
text, key or path.

## 4. The same thing live (needs an Anthropic key and the tool table)

Everything that spends has a dry run first and hard caps.

```bash
# the arm of the study: dry run by default, --yes to spend
python scripts/05_retrieval_agent.py run_agent_arm --items items_public.csv --models claude-sonnet-5-5 \
       --global-cap-usd 1 --per-item-cap-usd 0.25 --out arm_t.jsonl

# the service with a real model
export FOLDRECALL_TOOL_CACHE=/path/to/tool_cache.json FOLDRECALL_SERVICE_TOKEN=<16+ random characters>
export FOLDRECALL_KEY_FILE=~/.config/fold-recall/anthropic_key          # mode 600; read on the first /judge call
uvicorn --factory foldrecall.service:create_app --workers 1             # one worker: the ledger lives in the process
curl -sS -X POST http://127.0.0.1:8000/judge -H "Authorization: Bearer $FOLDRECALL_SERVICE_TOKEN" \
     -H 'Content-Type: application/json' \
     -d '{"sequence":"<20-120 residues>","mode":"direct","model":"claude-sonnet-5-5"}'
```

The tool table of the study (`steps/build_tool_cache.py`, needs a GPU and the stability data) is not in the
repository; `tool_cache_demo.json` here is its small subset (198 sequences) cut by `steps/make_demo_cache.py`.

## 5. With a model you serve yourself (no Anthropic key, no bill)

The same service, agent, tools, prompts and answer parser, with an open-weight model behind `/judge`. Only the object
that carries a request to a model changes: `foldrecall.openai_compat` speaks the OpenAI chat-completions format that
vLLM, Ollama and the llama.cpp server share, and translates messages, tool definitions, tool calls and stop reasons
both ways.

```bash
ollama serve & ollama pull qwen3:4b                                      # or any OpenAI-compatible server
export FOLDRECALL_OPENAI_BASE_URL=http://127.0.0.1:11434/v1 FOLDRECALL_OPENAI_MODEL=qwen3:4b
export FOLDRECALL_TOOL_CACHE=demo/tool_cache_demo.json FOLDRECALL_SERVICE_TOKEN=<16+ random characters>
uvicorn --factory foldrecall.local:create_app --workers 1
curl -sS -X POST http://127.0.0.1:8000/judge -H "Authorization: Bearer $FOLDRECALL_SERVICE_TOKEN" \
     -H 'Content-Type: application/json' -d '{"sequence":"<a sequence of the tool table>","mode":"agent","model":"qwen3:4b"}'
```

What differs from the Claude service is listed in the docstring of `src/foldrecall/local.py`: no effort level is
sent, sampling is the server's default unless you set it, a model's reasoning text is dropped before anything is
parsed or stored, and with a price of zero the limits that bound a request are the turn limit, the tool-call limit
and the wall clock. A small model often breaks the answer format; the response then says so (`p_fold_ok` false and
`problems`), it is not repaired.

**Status: tested against the documented wire format only.** The unit tests replay the format through an in-memory
HTTP transport; the client has not yet been run against a live server. `.github/workflows/live-model.yml` (started by
hand) does that on a GitHub runner with Ollama and a small model, and has not been run yet.

## 6. In a container

```bash
docker compose up --build demo                        # the replayed demo service on http://127.0.0.1:8000
bash demo/curl_demo.sh                                # the requests of section 2

FOLDRECALL_SERVICE_TOKEN=<16+ random characters> docker compose --profile local up --build
# adds Ollama, pulls FOLDRECALL_OPENAI_MODEL (default qwen3:4b) and serves /judge with it on http://127.0.0.1:8001
```

The image holds the package, the pinned dependencies (`requirements-lock.txt`) and `demo/`; it runs as a user
without privileges and carries no key. **Status: the Dockerfile and `compose.yaml` were written on a machine without
Docker and have never been built there; the `docker` job of `.github/workflows/ci.yml` builds the image, starts it
and checks the two demo answers, and is their first build.**

## Files

| file | what |
|---|---|
| `run_demo.py` | the agent demo |
| `serve_demo.py`, `curl_demo.sh`, `service_demo.py` | the service demo (real server, curl, in-process); `serve_demo.py` reads `HOST` and `PORT` |
| `episode_broken.json`, `episode_tolerated.json` | the two recorded episodes (`steps/make_demo_episode.py`) |
| `tool_cache_demo.json` | tool table: reference-scale sequences and the two demo sequences |
| `expected_output.txt`, `expected_service_output.txt` | what the demos print |
