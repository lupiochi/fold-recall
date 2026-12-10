---
title: fold-recall demo service
emoji: 🧬
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
short_description: Replayed demo of a tool-using protein agent behind FastAPI
---

# fold-recall demo service

A FastAPI service over two protein-model tools (ESM-2 pseudo-likelihood, ESMFold confidence) with a guarded
`/judge` endpoint that runs a tool-using Claude agent. **This is the offline demo:** the model's replies are
recordings of a real run, the container holds no API key, and nothing here can spend money. Only the two recorded
sequences are answered; anything else is refused.

Open `/` for a short page, `/docs` for the API.

Source, protocol and results: the project repository (this Space is built from its `Dockerfile`).
