# Scripts: old path to new command

The files in `steps/` are the as-run code, moved without a change (a step still finds `src/` and its sibling imports as before; the `Usage:` lines inside their docstrings still show the old `scripts/` path); the numbered scripts in `scripts/` only dispatch: `python scripts/NN_stage.py <step> [args...]` runs `steps/<step>.py` as its own process, and a stage script without a step lists its steps. The stage helper is `scripts/_stage.py`; `scripts/packaging/` and `scripts/viz/` are unchanged.

| Old path | New command |
|---|---|
| **01_build_items** | Stability items and pairs for parts 1-2: unpack the data, build and audit the items, id lists, the part-2 pairs and the masked, shuffled and structure inputs. |
| `scripts/inspect_data.py` | `python scripts/01_build_items.py inspect_data` |
| `scripts/build_items.py` | `python scripts/01_build_items.py build_items` |
| `scripts/audit_labels.py` | `python scripts/01_build_items.py audit_labels` |
| `scripts/make_id_lists.py` | `python scripts/01_build_items.py make_id_lists` |
| `scripts/make_subset.py` | `python scripts/01_build_items.py make_subset` |
| `scripts/build_p2_pairs.py` | `python scripts/01_build_items.py build_p2_pairs` |
| `scripts/build_p2_mask_items.py` | `python scripts/01_build_items.py build_p2_mask_items` |
| `scripts/build_p2_shuffle_items.py` | `python scripts/01_build_items.py build_p2_shuffle_items` |
| `scripts/build_claude_mask_items.py` | `python scripts/01_build_items.py build_claude_mask_items` |
| `scripts/build_struct_items.py` | `python scripts/01_build_items.py build_struct_items` |
| **02_run_models** | Language-model arms: submit and collect the API runs, run the open-weight arms and the structure engines, and report spend and pilots. |
| `scripts/llm_run.py` | `python scripts/02_run_models.py llm_run` |
| `scripts/run_wildtype_arm.py` | `python scripts/02_run_models.py run_wildtype_arm` |
| `scripts/run_open_arm.py` | `python scripts/02_run_models.py run_open_arm` |
| `scripts/run_ladder_arm.py` | `python scripts/02_run_models.py run_ladder_arm` |
| `scripts/run_struct_engines.py` | `python scripts/02_run_models.py run_struct_engines` |
| `scripts/check_open_numerics.py` | `python scripts/02_run_models.py check_open_numerics` |
| `scripts/pilot_report.py` | `python scripts/02_run_models.py pilot_report` |
| `scripts/spend_report.py` | `python scripts/02_run_models.py spend_report` |
| **03_baselines** | ESM-2 and rule baselines, and the trained part-2 model (train and score). |
| `scripts/run_baselines.py` | `python scripts/03_baselines.py run_baselines` |
| `scripts/report_baselines.py` | `python scripts/03_baselines.py report_baselines` |
| `scripts/train_p2.py` | `python scripts/03_baselines.py train_p2` |
| `scripts/score_p2.py` | `python scripts/03_baselines.py score_p2` |
| **04_analyze_stability** | Analyses of parts 1-2 (registered, then exploratory), arm comparisons, structure checks and their figures. |
| `scripts/export_pfold.py` | `python scripts/04_analyze_stability.py export_pfold` |
| `scripts/analyze_arm.py` | `python scripts/04_analyze_stability.py analyze_arm` |
| `scripts/analyze_structure.py` | `python scripts/04_analyze_stability.py analyze_structure` |
| `scripts/analyze_retest.py` | `python scripts/04_analyze_stability.py analyze_retest` |
| `scripts/analyze_check_retest_ties.py` | `python scripts/04_analyze_stability.py analyze_check_retest_ties` |
| `scripts/compare_arms.py` | `python scripts/04_analyze_stability.py compare_arms` |
| `scripts/analyze_claude_mask.py` | `python scripts/04_analyze_stability.py analyze_claude_mask` |
| `scripts/analyze_wildtype_arm.py` | `python scripts/04_analyze_stability.py analyze_wildtype_arm` |
| `scripts/analyze_open_arm.py` | `python scripts/04_analyze_stability.py analyze_open_arm` |
| `scripts/analyze_ladder_arm.py` | `python scripts/04_analyze_stability.py analyze_ladder_arm` |
| `scripts/analyze_tool_arm.py` | `python scripts/04_analyze_stability.py analyze_tool_arm` |
| `scripts/analyze_probe.py` | `python scripts/04_analyze_stability.py analyze_probe` |
| `scripts/analyze_corpus_exposure.py` | `python scripts/04_analyze_stability.py analyze_corpus_exposure` |
| `scripts/analyze_struct_engines.py` | `python scripts/04_analyze_stability.py analyze_struct_engines` |
| `scripts/analyze_p2_pool.py` | `python scripts/04_analyze_stability.py analyze_p2_pool` |
| `scripts/analyze_part2.py` | `python scripts/04_analyze_stability.py analyze_part2` |
| `scripts/analyze_sc.py` | `python scripts/04_analyze_stability.py analyze_sc` |
| `scripts/analyze_strata.py` | `python scripts/04_analyze_stability.py analyze_strata` |
| `scripts/analyze_strata_refs.py` | `python scripts/04_analyze_stability.py analyze_strata_refs` |
| `scripts/analyze_recall_signature.py` | `python scripts/04_analyze_stability.py analyze_recall_signature` |
| `scripts/analyze_explore.py` | `python scripts/04_analyze_stability.py analyze_explore` |
| `scripts/analyze_a1_ensemble.py` | `python scripts/04_analyze_stability.py analyze_a1_ensemble` |
| `scripts/analyze_a2_item_level.py` | `python scripts/04_analyze_stability.py analyze_a2_item_level` |
| `scripts/analyze_a3_added_value.py` | `python scripts/04_analyze_stability.py analyze_a3_added_value` |
| `scripts/analyze_a4_esm2_sizes.py` | `python scripts/04_analyze_stability.py analyze_a4_esm2_sizes` |
| `scripts/analyze_a5_errors.py` | `python scripts/04_analyze_stability.py analyze_a5_errors` |
| `scripts/analyze_b1_shortcuts.py` | `python scripts/04_analyze_stability.py analyze_b1_shortcuts` |
| `scripts/analyze_b2_burial.py` | `python scripts/04_analyze_stability.py analyze_b2_burial` |
| `scripts/analyze_b3_dependence.py` | `python scripts/04_analyze_stability.py analyze_b3_dependence` |
| `scripts/check_structures.py` | `python scripts/04_analyze_stability.py check_structures` |
| `scripts/check_synthetic.py` | `python scripts/04_analyze_stability.py check_synthetic` |
| `scripts/plot_exploratory.py` | `python scripts/04_analyze_stability.py plot_exploratory` |
| `scripts/plot_b.py` | `python scripts/04_analyze_stability.py plot_b` |
| `scripts/plot_b2.py` | `python scripts/04_analyze_stability.py plot_b2` |
| **05_retrieval_agent** | Retrieval, the protein tools and the agent: build the corpus and the tool cache, run retrieval and the agent arm, cut the demo files. |
| `scripts/build_retrieval_corpus.py` | `python scripts/05_retrieval_agent.py build_retrieval_corpus` |
| `scripts/calibrate_corpus_search.py` | `python scripts/05_retrieval_agent.py calibrate_corpus_search` |
| `scripts/run_corpus_search.py` | `python scripts/05_retrieval_agent.py run_corpus_search` |
| `scripts/run_retrieval.py` | `python scripts/05_retrieval_agent.py run_retrieval` |
| `scripts/build_tool_cache.py` | `python scripts/05_retrieval_agent.py build_tool_cache` |
| `scripts/run_agent_arm.py` | `python scripts/05_retrieval_agent.py run_agent_arm` |
| `scripts/inspect_agent_run.py` | `python scripts/05_retrieval_agent.py inspect_agent_run` |
| `scripts/make_demo_cache.py` | `python scripts/05_retrieval_agent.py make_demo_cache` |
| `scripts/make_demo_episode.py` | `python scripts/05_retrieval_agent.py make_demo_episode` |
| **06_structure_recall** | Part 3: structure data, the AFDB pool, template search, ESMFold, the template-switchable folder, scoring, the agent router and the registered tests. |
| `scripts/build_p3_data.py` | `python scripts/06_structure_recall.py build_p3_data` |
| `scripts/build_p3_afdb.py` | `python scripts/06_structure_recall.py build_p3_afdb` |
| `scripts/p3_afdb_big_pool.py` | `python scripts/06_structure_recall.py p3_afdb_big_pool` |
| `scripts/p3_search.py` | `python scripts/06_structure_recall.py p3_search` |
| `scripts/p3_train_templates.py` | `python scripts/06_structure_recall.py p3_train_templates` |
| `scripts/p3_esmfold.py` | `python scripts/06_structure_recall.py p3_esmfold` |
| `scripts/p3_train.py` | `python scripts/06_structure_recall.py p3_train` |
| `scripts/p3_predict.py` | `python scripts/06_structure_recall.py p3_predict` |
| `scripts/p3_score.py` | `python scripts/06_structure_recall.py p3_score` |
| `scripts/p3_agent_eval.py` | `python scripts/06_structure_recall.py p3_agent_eval` |
| `scripts/p3_analyze_arms.py` | `python scripts/06_structure_recall.py p3_analyze_arms` |
| **07_build_lmfold_data** | Part 4 data: backbones, frozen ESM-2 features, the training chain lists and the strict 30% identity check. |
| `scripts/p4_build_backbone.py` | `python scripts/07_build_lmfold_data.py p4_build_backbone` |
| `scripts/p4_features.py` | `python scripts/07_build_lmfold_data.py p4_features` |
| `scripts/p4_pool_list.py` | `python scripts/07_build_lmfold_data.py p4_pool_list` |
| `scripts/p4_strict30.py` | `python scripts/07_build_lmfold_data.py p4_strict30` |
| **08_train_lmfold** | Part 4: train one arm of the sequence-only folding trunk (LMFold). |
| `scripts/p4_train.py` | `python scripts/08_train_lmfold.py p4_train` |
| **09_predict_lmfold** | Part 4: predict backbones with a trained arm, and choose its epoch on the validation chains. |
| `scripts/p4_predict.py` | `python scripts/09_predict_lmfold.py p4_predict` |
| `scripts/p4_select_epoch.py` | `python scripts/09_predict_lmfold.py p4_select_epoch` |
| **10_analyze_lmfold** | Part 4: the registered tests P1-P3, the amendment readings and the descriptive tables. |
| `scripts/p4_analyze.py` | `python scripts/10_analyze_lmfold.py p4_analyze` |
| **11_report** | Figures, page data, the freeze record, and the page and report build. |
| `scripts/make_figures.py` | `python scripts/11_report.py make_figures` |
| `scripts/make_architecture.py` | `python scripts/11_report.py make_architecture` |
| `scripts/make_schematic.py` | `python scripts/11_report.py make_schematic` |
| `scripts/make_site_data.py` | `python scripts/11_report.py make_site_data` |
| `scripts/freeze.py` | `python scripts/11_report.py freeze` |
| (new step) | `python scripts/11_report.py build` (runs `bash scripts/packaging/build.sh`) |

## Removed

The arm was cancelled before any run (Amendment 7, 'fold notes'). The files are in git history and in the tag `as-run-2026-12-10`.

| File | Reason |
|---|---|
| `scripts/p4_build_notes.py` | cancelled fold-notes arm (Amendment 7) |
| `scripts/p4_notes_train.py` | cancelled fold-notes arm (Amendment 7) |
| `scripts/p4_notes_predict.py` | cancelled fold-notes arm (Amendment 7) |
| `scripts/p4_notes_analyze.py` | cancelled fold-notes arm (Amendment 7) |
| `src/foldrecall/notes.py` | cancelled fold-notes arm (Amendment 7) |
| `src/foldrecall/lmfold_notes.py` | cancelled fold-notes arm (Amendment 7) |
| `tests/test_notes.py` | cancelled fold-notes arm (Amendment 7) |
| `tests/test_lmfold_notes.py` | cancelled fold-notes arm (Amendment 7) |
| `tests/test_p4_notes_analyze.py` | cancelled fold-notes arm (Amendment 7) |
| `docs/p4/parked/` | tests and code of cancelled arms (fold notes, dynamics head), kept only as a record; they could not import |
