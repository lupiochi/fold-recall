# Putting the replayed demo service online

What goes online is the **offline demo** of `demo/serve_demo.py`: the real FastAPI service, tool servers and agent,
with recorded model replies. The container holds no API key and no model, so nothing it serves can spend money; only
the two recorded sequences are answered and `/judge` refuses anything else. (A visitor who sends many unrecorded
sequences uses up the demo's small in-process ledger, after which `/judge` answers "budget exhausted" until the
container restarts. No money is involved.)

## On Hugging Face Spaces (free, Docker, no card)

1. Make a free account at huggingface.co, then **New Space** -> SDK **Docker** -> **Blank**, public. Name it as you
   like; the page will be `https://<account>-<space>.hf.space`.
2. Assemble the files (a plain copy; nothing is pushed or built):

   ```bash
   bash deploy/make_space.sh /tmp/fold-recall-space
   ```

3. Push them to the Space (it is a git repository; the first push asks for your Hugging Face login and an access
   token with write rights):

   ```bash
   cd /tmp/fold-recall-space && git init -b main && git add . && git commit -m "replayed demo service"
   git remote add space https://huggingface.co/spaces/<account>/<space>
   git push space main
   ```

4. The Space builds the `Dockerfile` (a few minutes). Open its URL: `/` explains the service, `/docs` is the API, and the
   `curl` command on `/` returns a recorded judgement.

## Checked and not checked

Checked here: the exact start command of the container (`python demo/serve_demo.py` with `HOST=0.0.0.0`) answers
`/`, `/health`, `/tools` and `/judge` (401 without the token, a recorded answer with it, a refusal for an unrecorded
sequence), and the server process has no key in its environment; the tests of the landing page and the locked
`/judge` are in `tests/test_replay.py`.

Not checked: **the image has never been built** (there is no Docker where this was written), so the Space's first
build is the first build. If it fails on file permissions, change `useradd --uid 10001` in the `Dockerfile` to
`--uid 1000`, which is the user Spaces run containers as. A free Space goes to sleep after a period without visits and
wakes on the next request, which takes about a minute.

## Anywhere else

Any host that runs a Dockerfile works (Render, Fly.io, Railway, a VPS): build the repository's `Dockerfile` as it is.
The service listens on `$PORT` (default 8000) on `0.0.0.0`.
