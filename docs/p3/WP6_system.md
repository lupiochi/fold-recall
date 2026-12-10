# WP6: system and tool architecture for the structure-prediction tool (design only)

Status: design, nothing built or run. Tags: VERIFIED = seen in a file or a page; INFERRED = my reasoning or an assumption.

## 1. What exists (VERIFIED, read-only)

| piece | file | relevant fact |
|---|---|---|
| tool cache | `src/foldrecall/tools.py` | sequence-only tools; cache keyed by sha256(sequence); entries have a fixed field set (`ENTRY_FIELDS`); loader recomputes calibration from its keys; `ToolError(code, message)`; live mode off by default (`FOLDRECALL_TOOLS_LIVE=1`) |
| MCP server | `src/foldrecall/mcp_server.py` | FastMCP-style tools with read-only annotations; `allowed_sequences` allow-list gives one refusal for every other sequence |
| HTTP service | `src/foldrecall/service.py` | `/health`, `/tools`, `/profile`, `/judge`; one error shape; 4 KB body cap; judge behind bearer token and dollar caps |
| agent | `src/foldrecall/agent.py` | LangGraph `guard -> model -> tools -> finalize`; limits checked before each call; conversation append-only |
| replay | `src/foldrecall/replay.py` | `ReplayChat` replays a recorded episode and refuses on any mismatch (prompt hash, turn count, tool results) |
| open models | `openai_compat.py`, `models.py`, `local.py` | any OpenAI-chat-format server (vLLM, Ollama, llama.cpp) through one interface |
| part-3 pieces | `fold3.py`, `fold3_templates.py` | `thread(qlen, qstart, tstart, qaln, taln, tcoords)` places query CA from an alignment; `complete` superposes the engine on the placed core; `Router` is OLS with a threshold at 0 |
| engine runner | `steps/p3_esmfold.py` | ESMFold v1 CA from atom14 slot 1 of the last layer; refuses chains whose CA step is not about 3.8 A |
| protocol | `PROTOCOL.md` ~l.1016-1075 | 10:54 and 10:59 amendments: engines, template channel, router features, isotonic confidence, `fold_sequence` exposed through MCP and FastAPI |

`scripts/build_p3_data.py` and the mmseqs command are NOT in the repo yet (VERIFIED by absence in `scripts/`; the protocol names the script only).

## 2. Conflicts to resolve before building (VERIFIED from the files)

1. **Leakage through provenance.** The amendment requires template identity and E-value in the answer. In the part-1 agent (arm T), a template hit for a Tsuboyama wild type would reveal that the sequence is a benchmark item, which is the exact leak `mcp_server.py` is built to prevent. Decision: `fold_sequence` is NOT given to arm-T items. It is a separate server (or a separate tool set) with its own pool; the part-1 agent keeps only `plm_profile` and `fold_confidence`.
2. **Live computation needs a GPU.** Job <job-1> ends 10 Dec 17:40 and no other GPU is available (INFERRED from the shared context). After that, `fold_sequence` can answer only sequences precomputed in a table, exactly as the existing tools do. Live mode is an option, not a demo dependency.
3. **Engine identity.** Registered engine = ESMFold v1 (`facebook/esmfold_v1`). colabfold-cuda's `cf-ef2` runs ESMFold2 (different model). Its page and README say `cf-ef2` is ESMFold2 and that weights are about 350 MB (VERIFIED, WebFetch of the GitHub repo, 9 Dec). It must be labelled as its own engine and is not a registered arm.
4. **Release date.** Template search filters by release date for the benchmark, but a user-supplied sequence has no release date. Rule: the pool is fixed (training entries up to 2023-12-31) and the tool reports any pool hit with identity above 0.99 as `exact_pool_match`.

## 3. Contract

```
fold_sequence(sequence: str, engines: list[EngineId] = ["esmfold_v1"], templates: bool = True) -> FoldResult
```

Pydantic v2 models, `extra="forbid"`, frozen:

- `FoldResult`: `length`; `ca` (L x 3, floats, no NaN; NaN is an error); `backbone` (optional, present only if the engine returns N, CA, C, O); `plddt` (L, 0-100); `mean_plddt`; `predicted_tm` (calibrated, see below) with `calibration_version`; `source` enum `engine:<id>` | `template_completed`; `router` = {features (the six, named), d_hat, threshold 0.0, template_used: bool, reason}; `template` (null or {`target_id`, `pident`, `evalue`, `query_coverage`, `release_date`}); `engine` = {`id`, `version`, `weights_sha256`}; `warnings: list[Warning]` with codes `low_confidence`, `no_relatives`, `exact_pool_match`, `length_out_of_range` (outside 30-256), `short_template_coverage`; `cache` = {`hit`, `key`}.
- Errors: `ToolError` codes reused (`invalid_sequence` 422, `not_cached` 404, `engine_unavailable` 503, `template_search_unavailable` 503); same JSON error shape as `service.py`.
- Determinism: same key gives the same bytes; coordinates rounded to 3 decimals.

## 4. Adapters and artefacts

- `EngineAdapter` protocol: `id`, `version`, `weights_sha256`, `predict(sequence) -> EngineOutput(ca, backbone|None, plddt)`. Implementations: `ESMFoldV1` (transformers, one sequence, no padding, as `p3_esmfold.py`); `ColabfoldCudaEF2` (subprocess `./cf-ef2 --sequence=$SEQ --out=<tmp>.pdb`, parse CA and B-factor; confidence file names NOT stated on the page, so parsing is INFERRED and must be tested on one real output); `FakeEngine` (deterministic coordinates from a seed, for tests). `cf-af2` needs `--search` (a network MSA server): excluded from the tool.
- `TemplateSearch`: `mmseqs easy-search query.fasta pool.fasta aln.m8 tmp -e 1e-3 -s 7.5 --max-seqs 300 --format-output "query,target,pident,alnlen,qstart,qend,tstart,tend,evalue,qlen,tlen,qaln,taln"` (INFERRED from mmseqs2 documentation; not run). Parse the m8 columns by name, then `fold3_templates.thread` with `qstart`/`tstart` (1-based, as in the module) and the template CA from the pool `npz`. Pool = `train_pool.fasta` + `pool_coords.npz`, keyed by chain id; hash of both recorded.
- Router artefact `router_v1.json`: `features` (order), `coef`, `intercept`, `dropped`, `fit_on` = sha256 of the validation chain list, `fit_code_sha256`, `threshold` 0.0. Loader refuses a router whose validation hash does not match the list it is told to use.
- Calibrator artefact `calibrator_v1.json`: isotonic knots and values (pLDDT to predicted TM), same hash rule.
- Cache: key = sha256(canonical JSON of {sequence, engine id, engine version, weights sha, pool hash, router hash, calibrator hash, code version}). Stored like `tools.ToolCache` (format string, checked entries, no ids or labels).

## 5. Integration

- **MCP**: a second server module `mcp_fold.py` (or a second tool set) registering `fold_sequence`; same `answer()` wrapper and `ToolError` mapping as `mcp_server.py`; read-only annotations stay true because the cache is read-only.
- **FastAPI**: `POST /fold` in `service.py` (or a second app factory) with the same `SequenceRequest` plus an `engines` enum field; responses are the `FoldResult` schema; coordinates are large, so the body cap is raised for this route only.
- **LangGraph** (`agent.py`): a new graph `fold -> assess -> explain -> check -> finalize`:
  - `fold` (deterministic): calls the tool.
  - `assess` (deterministic): applies fixed rules to the result (warnings, `predicted_tm` band, `source`). No LLM.
  - `explain` (LLM): writes prose from the tool JSON only.
  - `check` (deterministic): extracts every number in the prose and requires each to equal a field of the tool output (after the same rounding) or a fixed constant from the prompt; on failure it retries once, then falls back to a template sentence built from the fields. The LLM never produces a structure number.
- **Open-weight LLM**: Qwen3 or OLMo served by vLLM behind `openai_compat.py`. Serving needs a GPU, which is not available after 10 Dec 17:40 (INFERRED). Until then, the graph is tested with `FakeChat`.
- **Replay and demo**: a recorded `foldrecall-episode/1` file holds the tool JSON as recorded; `ReplayChat` replays it offline (the existing mechanism). A replay is labelled as a replay in the UI. Recording a new episode needs a live model, so it waits.

## 6. Test plan (no GPU)

- Schema: every `FoldResult` field validated; NaN coordinates rejected; extra fields rejected; golden JSON file per fake engine.
- Determinism: two calls, same bytes; cache key changes when any input (engine version, pool hash, router hash) changes.
- Symmetry: a rigid rotation and translation of the engine output leaves TM-score and `predicted_tm` unchanged; the template-completed model superposes correctly (Kabsch round trip).
- Router property: `template_used` is True only when a template exists with E <= 1e-3 and coverage > 0; with no hit the output source is the engine, for any features.
- Router artefact: a changed validation list hash is refused.
- Cache: a second call is a hit; a hit returns the same bytes; a corrupted entry is refused at load.
- Leakage: the part-1 MCP server exposes no template or fold tool (assert on `tools/list`).
- LLM check: a fabricated number in the prose fails the check; a correct one passes.
- Replay: a mismatched prompt or tool result raises `ReplayMismatch`.

Smoke plan (needs a GPU, after WP1 frees it): `FakeEngine` replaced by `ESMFoldV1` on 5 validation chains; the output must match `esmfold_*.npz` within 0.01 A; one `cf-ef2` run on one 120-residue chain to check the output parser (INFERRED timing: a few seconds per chain, from the page's 1.5-8.8 s figure for 512 tokens).

## 7. Work plan (hours are estimates)

| order | file | effort | can start | waits for |
|---|---|---|---|---|
| 1 | `fold_contract.py` (schemas, errors, cache key) | 3 | now | nothing |
| 2 | `fold_adapters.py` (protocol, Fake, ESMFold, cf-ef2 parser) | 5 | now (Fake); ESMFold after engine run | WP2 for ESMFold outputs |
| 3 | `template_search.py` (m8 parse, pool files) | 4 | now | pool build (WP3) |
| 4 | `router_artefacts.py` (fit once, hash, load/refuse) | 3 | interface now | validation outputs (WP2/WP3) |
| 5 | `fold_router.py` (decision, isotonic calibrator) | 2 | now | 4 |
| 6 | `mcp_fold.py`, `service.py` route | 3 | after 1, 5 | nothing |
| 7 | LangGraph fold/assess/explain/check nodes | 5 | after 1 | open LLM serving (optional) |
| 8 | tests (sections 6) | 5 | with each file | nothing |
| 9 | demo replay episode, provenance panel, calibration plot | 4 | after 6 | a live run or replay |
| 10 | reproducibility script | 2 | last | all |

Total about 36 hours (INFERRED, one engineer, no GPU work).

Interfaces other work packages must respect: WP2 (engine ops) writes `esmfold_<split>.npz` with `ca_<id>`, `plddt_<id>` and runs `p3_esmfold.py` unchanged; WP3 (benchmark) provides the validation chain list (hashed), the pool and the stratum; WP4 (paper) cites the router and calibrator versions and the hashes; no WP may change `tools.py` or `agent.py` for arm T.

## 8. Reviewer value without overclaiming, and what to cut

Keep: provenance panel (source, template identity, E-value, coverage, release date); calibration plot (predicted vs observed TM on test, with the n and interval); leakage warning when a pool hit is near identical; reproducibility script that rebuilds the router and checks its hash; a private demo that says which parts are replayed.

Cut: colabfold-cuda live adapter (keep the subprocess stub and parser test only, unless it is registered); SimpleFold; any multi-engine oracle in the UI; CUDA training code; `/judge` changes; any claim beyond the FoldBench head-to-head rule in the protocol.

## 9. Confidence and what would change my mind

Confidence: high on the leakage and GPU-timing conflicts (both from files); medium on the contract; low on effort numbers. Would change my mind: if the router fit on validation shows no gain over ESMFold (then the tool is ESMFold with provenance, and the design holds but the headline changes); if `cf-ef2` output cannot be parsed for pLDDT, drop that adapter.

Not checked: the `cf-ef2` output files (page does not name them); the mmseqs command (not run); whether `FastMCP` `tools/list` can be asserted in the current `mcp` version without a running server.
