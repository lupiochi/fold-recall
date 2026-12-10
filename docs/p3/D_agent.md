# D_agent: an LLM chooses ENGINE or TEMPLATE_COMPLETED (part 3 agent arm)

Question: does an LLM choose between the engine model and the template-completed model better than the fitted six-feature OLS router of `steps/p3_score.py`? Tags: VERIFIED = run or read; INFERRED = reasoning.

## Built
- `src/foldrecall/foldcached.py`: `PrecomputedEngine` (ESMFold C-alpha and pLDDT from `esmfold_<split>.npz`) and `PrecomputedTemplates` (best counted hit from `hits_<split>.csv`, template C-alpha from `coords_train.npz`), both looked up by chain sequence. A `foldtool.FoldTool` built from them, with `router.json` and `calibration.json`, runs on the real chains.
- `src/foldrecall/foldagent.py`: LangGraph `fold -> assess -> decide -> explain -> check -> finalize`. The decide prompt holds only the tool's numbers in words (mean pLDDT, length, identity, query coverage, E-value, share aligned) and a fixed definition of the two choices. Never a TM-score, label, d-hat or router decision. Variants DIRECT and REASON. Explain sees the same numbers and the agent's choice. Check requires every prose number to be a tool number at its display precision; one retry, then a fixed sentence. Prompt constants are hashed (`PROMPTS_SHA256`) into every output. Backends: `OpenAIText` (via `openai_compat`), `LocalText` (transformers, batched, greedy), `FakeText`; `Batcher` groups concurrent chains into batches.
- `steps/p3_agent_eval.py`: `run` (chains with a hit; writes `decisions.csv`, `manifest.json`); `score` (offline against `per_chain_<split>.csv`: paired differences with Holm, agreements, parse failures, faithfulness, by stratum); `fit-validation` (smoke only).
- `tests/test_foldagent.py`: 14 tests, including router consistency with the p3_score table and an end-to-end run and score on the synthetic folder.

## Verified
- 16 tests pass on the cluster (`test_foldagent.py` + `test_fold3_score.py`, venv `~/fr_agent_env`). Lint clean. Nothing committed.
- Smoke on <node-1>, one process, Qwen3-14B (largest cached candidate that fits; OLMo-2-13B-Instruct not tested), REASON, 20 validation chains: 11.1 s for 20 decisions and 20 explanations, model load excluded.
- Format: 15/20 replies ended with a bare decision line; the 5 failures put it at the end of a paragraph (parse failure, so ENGINE). Explanations: 13 ok, 7 retried, 0 fallback.

## Open
- Only one variant and one model were smoked. DIRECT's format compliance is untested; it is the cheaper choice and the one I would expect to keep the format.
- The smoke used a validation-only router (marked `SMOKE_VALIDATION_ONLY`); no score was computed.
- `OpenAIText` is tested only on the wire format, not live. bf16 decisions can depend on batch composition; batch sizes are in the manifest.
- A parse failure defaults to ENGINE, which can bias the agent toward ENGINE if the format fails often.

## Command for the full run (after the test ESMFold run ends, ~12:15)
Code: `$CODE/fold_recall_w_D_agent` (freeze a copy first). `<TABLES>` is the p3_score output folder (needs router.json, calibration.json, per_chain_test.csv). On <node-1>:
`cd $CODE/fold_recall_w_D_agent && PYTHONPATH=src timeout 3000 ~/fr_agent_env/bin/python scripts/06_structure_recall.py p3_agent_eval run --data $E/fold-recall/p3 --tables <TABLES> --split test --backend local --model /tmp/<user>-hf/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18 --variant REASON --batch 32 --threads 32 --out <OUT>`
Score (frontend): `~/fr_agent_env/bin/python scripts/06_structure_recall.py p3_agent_eval score --data $E/fold-recall/p3 --tables <TABLES> --split test --out <OUT>`.
Expected: 1,916 test chains with a hit; about 15 to 25 minutes for REASON, about 5 for DIRECT, plus load (INFERRED from the smoke).
