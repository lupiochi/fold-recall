# Reproducing the study, step by step

Every command below is one the study used (arguments from each step's own usage line; `$R` is
`$FOLDRECALL_RUNS`, `$D` is `$FOLDRECALL_DATA`). `python scripts/NN_stage.py <step> ARGS` runs `steps/<step>.py` unchanged
(`docs/SCRIPTS.md` maps every old path to its command). Items, baselines and arm outputs are written under `$R`. Steps that call
the Anthropic API show their cost; each one is a dry run until `--yes`, and every one needs `--cap-usd` (batch) or
`--global-cap-usd` (agent). The whole study cost about $83.

```bash
export FOLDRECALL_DATA=/path/to/zenodo        # Processed_K50_dG_datasets.zip, AlphaFold_model_PDBs.zip (Zenodo 7992926)
export FOLDRECALL_RUNS=/path/to/runs
pip install -e ".[agent,dev,gpu,plots]"
```

## 1. Items (CPU)

```bash
python scripts/01_build_items.py inspect_data                                   # unpack the tables once
python scripts/01_build_items.py audit_labels                                   # label audit of the two protease readouts
python scripts/01_build_items.py build_items 8 50 20261208 items_v3            # 8 dev + 50 natural + 50 designed test domains, seed 20261208
python scripts/01_build_items.py make_id_lists items_v3                        # id lists for the arms (all, wild types, retest, tool arm)
```

## 2. References (one GPU, ESM-2 650M and ESMFold v1)

```bash
python scripts/03_baselines.py run_baselines --items items_v3 --out baselines_v3
python scripts/03_baselines.py report_baselines items_v3 baselines_v3        # accuracy of every reference with unit-level intervals
python scripts/11_report.py freeze items_v3 baselines_v3                  # FREEZE.json: fingerprints before any model call
```

## 3. Model arms (Anthropic Batch API; dry run first)

```bash
# arm M: effort high, 600 items x 3 models, about $35
python scripts/02_run_models.py llm_run submit --items $R/items_v3/items_public.csv --only-split $R/items_v3/test_ids.csv \
  --models claude-fable-5-2,claude-opus-5-5,claude-sonnet-5-5 --max-tokens 16000 --est-tokens-out 2000 \
  --effort high --name armM_r1 --run-dir $R/api --cap-usd 46 --yes
python scripts/02_run_models.py llm_run status  --manifest $R/api/armM_r1
python scripts/02_run_models.py llm_run collect --manifest $R/api/armM_r1          # writes responses.jsonl
# arm L: the same with --effort low --name armL_r1 (about $19)
# arm P: wild-type recognition probe: --only-split test_wt_ids.csv --kind probe --effort high --name armP_r1 --cap-usd 5
# arm R: second replicate on about half the domains: --only-split retest_ids.csv --first-replicate 2 --replicates 1 --name armR_r2
```

## 4. Primary analyses (CPU)

```bash
python scripts/04_analyze_stability.py analyze_arm $R/api/armM_r1/responses.jsonl items_v3 baselines_v3 $R/results/armM_high
python scripts/04_analyze_stability.py analyze_arm $R/api/armL_r1/responses.jsonl items_v3 baselines_v3 $R/results/armL_low
python scripts/04_analyze_stability.py compare_arms $R/results/armM_high $R/results/armL_low high low       # effort high minus low
python scripts/04_analyze_stability.py analyze_probe $R/api/armP_r1/responses.jsonl items_v3 $R/results/armM_high $R/results/armP
python scripts/04_analyze_stability.py analyze_structure $R/api/armM_r1/responses.jsonl items_v3 $R/results/armM_high_structure
python scripts/04_analyze_stability.py analyze_retest $R/api/armM_r1/responses.jsonl $R/api/armR_r2/responses.jsonl items_v3 baselines_v3 $R/results/armR_retest
python scripts/04_analyze_stability.py export_pfold $R/api/armM_r1/responses.jsonl items_v3 $R/results/pfold_high.csv high
python scripts/04_analyze_stability.py analyze_explore $R/results/armM_high_pair_scores.csv items_v3 $R/results/explore
```

## 5. Strata by provenance (analysis side; see the deviation of 2026-12-08 16:00 in `PROTOCOL.md`)

```bash
python scripts/04_analyze_stability.py analyze_strata $R/results items_v3 $R/api/armM_r1/responses.jsonl $R/api/armR_r2/responses.jsonl \
  $R/results/strata --responses-l $R/api/armL_r1/responses.jsonl --responses-p $R/api/armP_r1/responses.jsonl
```

## 6. The tool arm (needs a GPU once, for the tool table)

```bash
python scripts/05_retrieval_agent.py build_tool_cache --out tools_cache            # GPU; then --check on CPU in a separate run
python scripts/01_build_items.py make_id_lists items_v3                        # writes tool_ids.csv (20 domains) and tool_smoke_ids.csv
python scripts/05_retrieval_agent.py run_agent_arm --items $R/items_v3/items_public.csv --only-split $R/items_v3/tool_ids.csv \
  --models claude-sonnet-5-5,claude-opus-5-5 --global-cap-usd 7.4 --per-item-cap-usd 1.0 \
  --out $R/api/armT_r1/arm_t.jsonl --yes                         # live API, standard prices, about $6
python scripts/04_analyze_stability.py analyze_tool_arm $R/api/armT_r1/arm_t.jsonl items_v3 baselines_v3 $R/results/armM_high_pair_scores.csv $R/results/armT
python scripts/02_run_models.py spend_report $R/api                            # spend ledger per run
```

## 7. Exploratory analyses (no API)

```bash
python scripts/04_analyze_stability.py analyze_a1_ensemble   <M.jsonl> <L.jsonl> items_v3 $R/results/a1
python scripts/04_analyze_stability.py analyze_a2_item_level $R/results/a1_item_pfold.csv baselines_v3 $R/results/a2
python scripts/04_analyze_stability.py analyze_a3_added_value $R/results/a1_item_pfold.csv baselines_v3 $R/results/a3
python scripts/04_analyze_stability.py analyze_a5_errors     $R/results/a1_item_pfold.csv $R/results/a1_pair_scores.csv baselines_v3 $R/results/a5
python scripts/04_analyze_stability.py analyze_recall_signature items_v3 $R/results/recall_signature \
  M_high=$R/api/armM_r1/responses.jsonl L_low=$R/api/armL_r1/responses.jsonl tool:T=$R/api/armT_r1/arm_t.jsonl
# B1 position and context rules, B2 burial (needs Biopython and the wild-type structures), B3 dependence on gap/stability/length
python scripts/04_analyze_stability.py analyze_b1_shortcuts items_v3 $R/results/a1_pair_scores.csv baselines_v3 $R/results/b1
python scripts/04_analyze_stability.py analyze_b2_burial    $R/results/a1_item_pfold.csv items_v3 baselines_v3 $R/results/b2 \
  --pair-scores $R/results/a1_pair_scores.csv --strata $R/results/strata_provenance.csv
python scripts/04_analyze_stability.py analyze_b3_dependence items_v3 $R/results/a1_pair_scores.csv baselines_v3 \
  $R/api/armM_r1/responses.jsonl $R/api/armL_r1/responses.jsonl $R/results/b3
python scripts/04_analyze_stability.py plot_b $R/results figures; python scripts/04_analyze_stability.py plot_b2 $R/results figures
# A4 (ESM-2 sizes) needs a GPU and the checkpoints: see the docstring of steps/analyze_a4_esm2_sizes.py
```

## 8. Figures

```bash
python scripts/11_report.py make_figures $R/results $R/baselines_v3 figures      # figures 1-6 (needs ".[plots]")
python scripts/04_analyze_stability.py plot_exploratory $R/results figures                  # exploratory figures
python scripts/11_report.py make_schematic items_v3 figures                       # the design schematic
python scripts/11_report.py make_architecture figures
```

## 9. Demos and tests

```bash
python demo/run_demo.py && python demo/service_demo.py
python -m pytest -q tests && ruff check .
docker compose up --build demo      # the demo service in a container; never built where it was written, CI builds it
```

## 10. The project page

```bash
python scripts/11_report.py make_site_data site/data.js --repo https://github.com/lupiochi/fold-recall   # reads results/tables and demo/
# open site/demo.html in a browser; nothing else is needed (no server, no network)
```

`tests/test_site.py` fails if `site/data.js` no longer matches the tables and recordings, or if the page ships a
thinking block, a path, an address of another site. To publish with GitHub Pages: Settings, Pages, Source "GitHub
Actions"; the workflow is `.github/workflows/pages.yml` (not run yet).

## 11. Arm W: the wild type and the substitution are given (registered 2026-12-08, not run)

```bash
python scripts/02_run_models.py run_wildtype_arm items  --private items_v3/items_private.csv --out armW/items_wildtype.csv
python scripts/02_run_models.py run_wildtype_arm items  --private items_v3/items_private.csv --out armW/items_wildtype_dev.csv --split dev
python scripts/02_run_models.py run_wildtype_arm build  --items armW/items_wildtype.csv --out armW/requests_preview.jsonl   # no API
# trial on 2 development items (replicate 0), then the arm; both are dry runs until --yes is added
python scripts/02_run_models.py run_wildtype_arm submit --items armW/items_wildtype_dev.csv --limit 2 --replicate 0 \
       --name armW_trial --run-dir runs/api --cap-usd 0.25
python scripts/02_run_models.py run_wildtype_arm submit --items armW/items_wildtype.csv --name armW_r1 --run-dir runs/api --cap-usd 16
python scripts/02_run_models.py run_wildtype_arm status  --manifest runs/api/armW_r1
python scripts/02_run_models.py run_wildtype_arm collect --manifest runs/api/armW_r1
```

The design, the analysis and the reading rules are fixed in `PROTOCOL.md` (DECISIONS, 2026-12-08 17:45). `items` is the
only step that opens the private table; the arm file holds the variant, its length and the wild-type sequence, no
label. About $13 to $15 for three models at effort low.

## 12. Measurement C: are the wild types in a public corpus (no model, no API credit; about 2.5 h)

```bash
# the 216 wild-type and shuffled items of the 108 domains (item_id, kind), from the private table
python scripts/05_retrieval_agent.py run_corpus_search --items items_v3/items_public.csv --ids corpus_search/exposure_ids.csv \
       --out corpus_search/exposure_olmo-mix-1124_v1 --cache corpus_search/cache.jsonl --forms ids --windows 16,24 \
       --stride 12 --max-requests 2600            # plans and prints; add --yes to send (one request every 4 s)
python scripts/04_analyze_stability.py analyze_corpus_exposure corpus_search/exposure_olmo-mix-1124_v1 corpus_search/exposure_ids.csv \
       items_v3/items_private.csv results/strata_provenance.csv results/b2_pairs.csv results/c1_exposure \
       --arm-l results/armL_low_pair_scores.csv --arm-p results/armP_recognition_corrected.csv
```

The public infini-gram service refuses bursts; the client stops at the first refusal and resumes from its cache.

## 13. Retrieval, and arms O and G on open-weight models (one GPU; no API credit)

```bash
# Swiss-Prot retrieval for every public item (MMseqs2 binary and the Swiss-Prot FASTA needed; see the docstring)
python scripts/05_retrieval_agent.py run_retrieval --items items_v3/items_public.csv --retrievers mmseqs,kmer --mmseqs /path/mmseqs \
       --out-dir retrieval_v2
# arm O: one model and read-out per call (Y, S, M, V); float32 for Y, S, M; resumable
python scripts/02_run_models.py run_open_arm --model q8 --readout Y --items items_v3/items_public.csv --only-split test_ids.csv \
       --out open_v1/q8_Y.jsonl
python scripts/02_run_models.py run_open_arm --model q8 --readout M --items items_v3/items_public.csv \
       --only-split corpus_search/exposure_ids.csv --out open_v1/q8_M.jsonl
# arm G: the eight conditions of the retrieval ladder for one chat model
python scripts/02_run_models.py run_ladder_arm --model q8 --items items_v3/items_public.csv \
       --only-split armW/items_wildtype.csv --contexts retrieval_v2/contexts.jsonl \
       --wt-items armW/items_wildtype.csv --out-dir ladder_v1
python scripts/04_analyze_stability.py analyze_open_arm open_v1 items_v3 results/o1_open --pairs results/b2_pairs.csv \
       --exposure results/c1_exposure_domains.csv --gate results/c1_exposure_gate.json
python scripts/04_analyze_stability.py analyze_ladder_arm ladder_v1 items_v3 retrieval_v2/contexts.jsonl results/g1_ladder --open-dir open_v1
```

`test_ids.csv` lists the 600 test item ids (an `item_id` column; nothing else is read). The order of the runs used
here, every model and read-out, is in `PROTOCOL.md` (arms O and G, 2026-12-08 22:50). Each output file has a manifest
beside it with the model commit, dtype, library versions and the fingerprints of the prompts.

Notes: `steps/analyze_*` scripts that take a results prefix write several files with that prefix; the layout of
each table is in the script's docstring. The `cluster/` job wrappers of the author's cluster are not part of the
repository (git-ignored).

## 14. Part 2: an open model trained to read a substitution (one GPU; no API credit; registered 2026-12-09)

Needs a training environment with `peft` (`pip install peft`, pinned next to the torch and transformers of
section 13 so that the trained model is scored by the same numerics as the untrained one). OLMo-2-7B base, LoRA.

```bash
# the training pool: which Tsuboyama domains are related to the benchmark (local-alignment E-value <= 1e-3)
python scripts/04_analyze_stability.py analyze_p2_pool --table Tsuboyama2023_Dataset2_Dataset3_20230416.csv --items items_v3/items_private.csv \
       --out results/p2_pool
# matched pairs for the three arms (F1 clean pool, F0 permuted labels, F3 wide pool) and the validation pairs
python scripts/01_build_items.py build_p2_pairs --table Tsuboyama2023_Dataset2_Dataset3_20230416.csv \
       --items items_v3/items_private.csv --pool results/p2_pool_domains.csv --out-dir p2
# the masked variants of the 400 test variants (the substituted residue replaced by X, and three other residues)
python scripts/01_build_items.py build_p2_mask_items --items items_v3/items_private.csv --out-dir p2/mask
# train, choose the epoch by validation accuracy, score with arm O's yes/no read-out in float32
python scripts/03_baselines.py train_p2 --arm F1 --pairs-dir p2 --out-dir p2/F1
python scripts/03_baselines.py score_p2 --arm F1 --adapter-dir p2/F1/adapter_epoch<k> --out-dir p2/F1/scores \
       --items items_v3/items_public.csv --test-ids open_v1/test_ids.csv --masked-items p2/mask/items_mask_public.csv
python scripts/03_baselines.py score_p2 --arm base --out-dir p2/base/scores --masked-items p2/mask/items_mask_public.csv
python scripts/03_baselines.py train_p2 --arm F0 --pairs-dir p2 --out-dir p2/F0 --epoch-from p2/F1/training_summary.json
python scripts/03_baselines.py train_p2 --arm F3 --pairs-dir p2 --out-dir p2/F3      # then score F0 and F3 like F1
python scripts/04_analyze_stability.py analyze_part2 p2 items_v3 results/p2 --open-dir open_v1 --pool results/p2_pool_domains.csv \
       --related-pairs results/p2_pool_related_pairs.csv --mask-private p2/mask/items_mask_private.csv \
       --pairs results/b2_pairs.csv
```

Two follow-ups registered after the results (`PROTOCOL.md`, 9 Dec 09:42 and 09:57):

```bash
# composition control: three residue shuffles of each test variant, scored by every arm and the untrained model
python scripts/01_build_items.py build_p2_shuffle_items --items items_v3/items_private.csv --out-dir p2/shuf
python scripts/03_baselines.py score_p2 --arm F1 --adapter-dir p2/F1/adapter_epoch<k> --out-dir p2/F1/scores \
       --shuffled-items p2/shuf/items_shuf_public.csv        # likewise F0, F3, and --arm base without an adapter
python scripts/04_analyze_stability.py analyze_part2 p2 items_v3 results/p2_comp --open-dir open_v1 ... \
       --shuf-private p2/shuf/items_shuf_private.csv --shuf-public p2/shuf/items_shuf_public.csv
# masking test on Claude Sonnet 5.5: one pair per corrected unit, four masked prompts per variant (768, about $3.6)
python scripts/01_build_items.py build_claude_mask_items --items-private items_v3/items_private.csv --clusters Single_DMS_list.csv \
       --mask-public p2/mask/items_mask_public.csv --mask-private p2/mask/items_mask_private.csv --out-dir p2/claude_mask
python scripts/02_run_models.py llm_run submit --items p2/claude_mask/items_cmask_public.csv --models claude-sonnet-5-5 \
       --max-tokens 16000 --effort low --allow-mask --name armMask_r1 --run-dir runs/api --cap-usd 3.95 \
       --est-tokens-in 560 --est-tokens-out 900          # a dry run until --yes is added
python scripts/02_run_models.py llm_run collect --manifest runs/api/armMask_r1
python scripts/04_analyze_stability.py analyze_claude_mask runs/api/armMask_r1/responses.jsonl --public p2/claude_mask/items_cmask_public.csv \
       --private p2/claude_mask/items_cmask_private.csv --pairs p2/claude_mask/claude_mask_pairs.csv \
       --out-prefix results/p2_claude_mask --unmasked-responses runs/api/armL_r1/responses.jsonl \
       --items-public items_v3/items_public.csv
```

`items_mask_private.csv` and `items_private.csv` hold the position of each substitution and the measured stability:
they are read only by the builder and the analysis, never by a prompt. The analysis refuses a pool file whose sha256 is
not the one registered in `PROTOCOL.md`. Every training run saves one adapter per epoch and a `training_summary.json`
with the validation curve, the hyper-parameters, the seed and the hashes of the inputs and the code.

## 14. Part 3: structure prediction, relatedness strata and the routed system (CPU + one GPU for ESMFold; no API credit)

Registered in `PROTOCOL.md` (part 3: 10:45, 10:54, 10:59; Amendment 2 at 11:13; Clarification 3 at 11:18). The trained arms are
stopped by gate G1 (6,391 training chains after the reduction, 8,000 required), so only the engine, the template channel, the
router and the calibration are run. All paths below are under `$E/fold-recall/p3`.

```bash
python scripts/06_structure_recall.py build_p3_data ids      --out-dir p3      # RCSB search: X-ray monomers 30-256, <= 3.0 A, three release windows
python scripts/06_structure_recall.py build_p3_data fetch    --out-dir p3      # mmCIF files (29,025); resumable
python scripts/06_structure_recall.py build_p3_data parse    --out-dir p3      # C-alpha of the one chain, altloc A, >= 90% resolved
python scripts/06_structure_recall.py build_p3_data finalize --out-dir p3      # 95% reduction of train and validation; chains_*.csv, coords_*.npz
sha256sum p3/ids_*.csv                                      # the id lists are frozen by these hashes (PROTOCOL.md, Amendment 2)
cluster/p3_esmfold_queue.sh <deploy dir>                    # ESMFold v1 on validation then test (0.3-1 s per chain on an RTX PRO 6000)
python scripts/06_structure_recall.py p3_search --data p3 --mmseqs <mmseqs>     # strata and template hits; prints chain length by stratum
python scripts/06_structure_recall.py p3_score  --data p3 --out p3/results      # router and calibration (validation only), tests U1-U2, tables
```

`p3_score.py` writes `router.json` and `calibration.json` (the fitted artefacts, with the hash of the validation list),
`per_chain_*.csv`, `summary.csv` (TM full-length and resolved, lDDT-CA, by stratum, with cluster intervals and n_units),
`tests.csv` and `routing.csv`. The tool reads the two artefacts: `foldrecall.foldtool.FoldTool` (engine adapter, template source,
router, calibrator) is served by `foldrecall.foldserve` as an MCP tool and a FastAPI route, and is tested with a fake engine
(`tests/test_foldtool.py`, `tests/test_foldserve.py`; the latter needs `mcp` and `fastapi`). The tool is a separate tool set
and is never given to the items of arm T: its answer names the template and would reveal the benchmark protein.

### 14b. Part 3, the trained arms, the agent, the substitution test and the AFDB pool (registered 2026-12-09, Amendments 3 to 5)

All paths are under `$E/fold-recall/p3`; every command runs on the GPU node through `cluster/run_bg.sh` and `cluster/p2_run.sh`.

```bash
cluster/p3_train_queue.sh <deploy dir> pdb        # S-ESM-T, S0-ESM, S-LLM-T-x2, S-LLM-T-x1, S-LLM-T-x2-random (PDB only, below the registered size)
cluster/p3_shufseq_queue.sh <deploy dir> pdb <run>...   # the residue-shuffle (causal) pass for finished runs
cluster/p3_bridge_queue.sh <deploy dir> pdb       # Amendment 5: S-ESM-D (distractor), S-LLME-T-x2 and S-LLME-T-x2-random (OLMo reads projected ESM-2 vectors)
cluster/p3_struct_queue.sh <deploy dir>           # Amendment 4: ESMFold and cf-ef2 on the part-1 pairs, then the analysis (struct/tables)
cluster/p3_agent_queue.sh <code dir>              # Clarification 5: Qwen3-14B decides ENGINE or TEMPLATE_COMPLETED (variants DIRECT and REASON)
python scripts/06_structure_recall.py p3_agent_eval score --data p3 --tables p3/results --split test --decisions p3/agent/<variant>/decisions.csv --out p3/agent/<variant>/score
python scripts/06_structure_recall.py build_p3_afdb download|parse|filter|cluster|finalize --afdb p3/afdb ...   # the AFDB pool (33,372 chains after homology removal)
python scripts/06_structure_recall.py p3_train_templates --data p3 --mmseqs <mmseqs> --no-date-rule --afdb-only  # template hits of the AFDB chains
cluster/p3_afdb_queue.sh                          # S-ESM-T on PDB+AFDB (R6); waits for the hit table
python scripts/06_structure_recall.py p3_analyze_arms --pred-root p3/pred --tables p3/results --out p3/arms   # R1-R7, U1-U2, families B and D, readings
```

`p3_analyze_arms.py` computes three Holm families per subset (R and U, B, D) over the tests whose runs exist, so the registered numbers
are the ones from the run made after every arm has finished. The story map and what each result can and cannot support are in
`docs/p3/STORIES.md`.
