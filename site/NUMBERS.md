# Numbers on `index.html`

Every number the page shows, with the file and row it comes from. Paths are relative to the repository root. The page is short; the long-form text, tables and figures are in the report (`fold_recall_report.pdf`), and its numbers are listed here too when the page shares them. A is every number built from a key: the key is the name used when the page was built, the page script draws its charts from the same keys. B is the recorded agent episode. C is fixed numbers quoted in prose or in diagrams. D is the per-example values read from the rendered media files: these are captions of the examples shown, not table numbers.

## A. Numbers built from keys

| key | shown as | source |
|---|---|---|
| `n_le30_chains` | 339 | results/tables/p4_final/p4_summary.csv: subset le30 (primary), column n_pairs (chains) |
| `n_le30_units` | 170 | results/tables/p4_final/p4_summary.csv: subset le30 (primary), column n_units |
| `pg_le30_llm` | 0.599 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-LLM', column mean |
| `pg_le30_llm_lo` | 0.572 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-LLM', column ci_low |
| `pg_le30_llm_hi` | 0.627 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-LLM', column ci_high |
| `pg_le30_r` | 0.558 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-LLM-R', column mean |
| `pg_le30_r_lo` | 0.532 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-LLM-R', column ci_low |
| `pg_le30_r_hi` | 0.587 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-LLM-R', column ci_high |
| `pg_le30_scr` | 0.514 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-SCR-lr1e-4', column mean |
| `pg_le30_scr_lo` | 0.488 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-SCR-lr1e-4', column ci_low |
| `pg_le30_scr_hi` | 0.541 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-SCR-lr1e-4', column ci_high |
| `pg_le30_esmf` | 0.847 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'ESMFold', column mean |
| `pg_le30_esmf_lo` | 0.823 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'ESMFold', column ci_low |
| `pg_le30_esmf_hi` | 0.871 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'ESMFold', column ci_high |
| `pg_le30_shuf` | 0.200 | results/tables/p4_final/p4_tests.csv: subset le30, test P3, column mean_b (P4-LLM on the residue-shuffled sequence; the table has no interval for this mean) |
| `pg_le30_p3` | +0.399 | results/tables/p4_final/p4_tests.csv: subset le30, test P3, column diff |
| `pg_le30_p3_ci` | [0.372, 0.426] | results/tables/p4_final/p4_tests.csv: subset le30, test P3, columns ci_low, ci_high (paired difference real minus shuffled) |
| `pg_le30_p1_rel` | 7% | derived: P1 diff / P1 mean_b (results/tables/p4_final/p4_tests.csv, subset le30) |
| `pg_le30_p1` | +0.040 | results/tables/p4_final/p4_tests.csv: subset le30, test P1, column diff |
| `pg_le30_p2` | +0.085 | results/tables/p4_final/p4_tests.csv: subset le30, test P2, column diff |
| `n_str_chains` | 317 | results/tables/p4_final/p4_summary.csv: subset strict30, column n_pairs (chains) |
| `n_str_units` | 156 | results/tables/p4_final/p4_summary.csv: subset strict30, column n_units |
| `pg_strict_llm` | 0.606 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'P4-LLM', column mean |
| `pg_strict_llm_lo` | 0.578 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'P4-LLM', column ci_low |
| `pg_strict_llm_hi` | 0.635 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'P4-LLM', column ci_high |
| `pg_strict_r` | 0.565 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'P4-LLM-R', column mean |
| `pg_strict_r_lo` | 0.536 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'P4-LLM-R', column ci_low |
| `pg_strict_r_hi` | 0.594 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'P4-LLM-R', column ci_high |
| `pg_strict_scr` | 0.520 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'P4-SCR-lr1e-4', column mean |
| `pg_strict_scr_lo` | 0.492 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'P4-SCR-lr1e-4', column ci_low |
| `pg_strict_scr_hi` | 0.548 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'P4-SCR-lr1e-4', column ci_high |
| `pg_strict_esmf` | 0.848 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'ESMFold', column mean |
| `pg_strict_esmf_lo` | 0.822 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'ESMFold', column ci_low |
| `pg_strict_esmf_hi` | 0.873 | results/tables/p4_final/p4_summary.csv: subset 'strict30', model 'ESMFold', column ci_high |
| `pg_strict_shuf` | 0.201 | results/tables/p4_final/p4_tests.csv: subset strict30, test P3, column mean_b (P4-LLM on the residue-shuffled sequence; the table has no interval for this mean) |
| `pg_strict_p3` | +0.405 | results/tables/p4_final/p4_tests.csv: subset strict30, test P3, column diff |
| `pg_strict_p3_ci` | [0.377, 0.433] | results/tables/p4_final/p4_tests.csv: subset strict30, test P3, columns ci_low, ci_high (paired difference real minus shuffled) |
| `pg_strict_p1_rel` | 7% | derived: P1 diff / P1 mean_b (results/tables/p4_final/p4_tests.csv, subset strict30) |
| `pg_strict_p1` | +0.042 | results/tables/p4_final/p4_tests.csv: subset strict30, test P1, column diff |
| `pg_strict_p2` | +0.086 | results/tables/p4_final/p4_tests.csv: subset strict30, test P2, column diff |
| `n_all_chains` | 2,173 | results/tables/p4_final/p4_summary.csv: subset all, column n_pairs (chains) |
| `n_all_units` | 490 | results/tables/p4_final/p4_summary.csv: subset all, column n_units |
| `pg_all_llm` | 0.706 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'P4-LLM', column mean |
| `pg_all_llm_lo` | 0.688 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'P4-LLM', column ci_low |
| `pg_all_llm_hi` | 0.725 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'P4-LLM', column ci_high |
| `pg_all_r` | 0.667 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'P4-LLM-R', column mean |
| `pg_all_r_lo` | 0.648 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'P4-LLM-R', column ci_low |
| `pg_all_r_hi` | 0.686 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'P4-LLM-R', column ci_high |
| `pg_all_scr` | 0.610 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'P4-SCR-lr1e-4', column mean |
| `pg_all_scr_lo` | 0.591 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'P4-SCR-lr1e-4', column ci_low |
| `pg_all_scr_hi` | 0.629 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'P4-SCR-lr1e-4', column ci_high |
| `pg_all_esmf` | 0.866 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'ESMFold', column mean |
| `pg_all_esmf_lo` | 0.851 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'ESMFold', column ci_low |
| `pg_all_esmf_hi` | 0.879 | results/tables/p4_final/p4_summary.csv: subset 'all', model 'ESMFold', column ci_high |
| `pg_all_shuf` | 0.190 | results/tables/p4_final/p4_tests.csv: subset all, test P3, column mean_b (P4-LLM on the residue-shuffled sequence; the table has no interval for this mean) |
| `pg_all_p3` | +0.517 | results/tables/p4_final/p4_tests.csv: subset all, test P3, column diff |
| `pg_all_p3_ci` | [0.498, 0.535] | results/tables/p4_final/p4_tests.csv: subset all, test P3, columns ci_low, ci_high (paired difference real minus shuffled) |
| `pg_all_p1_rel` | 6% | derived: P1 diff / P1 mean_b (results/tables/p4_final/p4_tests.csv, subset all) |
| `pg_all_p1` | +0.040 | results/tables/p4_final/p4_tests.csv: subset all, test P1, column diff |
| `pg_all_p2` | +0.096 | results/tables/p4_final/p4_tests.csv: subset all, test P2, column diff |
| `vg1` | 0.187 | derived: PROTOCOL.md line 1556 minus line 1557, epoch 1 (P4-LLM minus P4-LLM-R, 82 le30 validation chains) |
| `vg2` | 0.108 | derived: PROTOCOL.md line 1556 minus line 1557, epoch 2 (P4-LLM minus P4-LLM-R, 82 le30 validation chains) |
| `vg3` | 0.054 | derived: PROTOCOL.md line 1556 minus line 1557, epoch 3 (P4-LLM minus P4-LLM-R, 82 le30 validation chains) |
| `vg4` | 0.045 | derived: PROTOCOL.md line 1556 minus line 1557, epoch 4 (P4-LLM minus P4-LLM-R, 82 le30 validation chains) |
| `vg5` | 0.038 | derived: PROTOCOL.md line 1556 minus line 1557, epoch 5 (P4-LLM minus P4-LLM-R, 82 le30 validation chains) |
| `vg6` | 0.034 | derived: PROTOCOL.md line 1556 minus line 1557, epoch 6 (P4-LLM minus P4-LLM-R, 82 le30 validation chains) |
| `ag_len` | 61 | site/data.js (recorded episode demo/episode_broken.json): pair.broken.sequence, length |
| `ag_mut` | A49D | site/data.js (recorded episode demo/episode_broken.json): pair.broken.mutation |
| `ag_t1` | 454 | site/data.js (recorded episode demo/episode_broken.json): pair.broken.tokens_turn1 |
| `ag_t2` | 1,426 | site/data.js (recorded episode demo/episode_broken.json): pair.broken.tokens_turn2 |
| `ag_pfold` | 0.25 | site/data.js (recorded episode demo/episode_broken.json): pair.broken.p_fold |
| `ag_pfold_tol` | 0.85 | site/data.js (recorded episode demo/episode_tolerated.json): pair.tolerated.p_fold (variant E32D, same domain) |
| `ag_dg` | -0.61 | site/data.js (recorded episode demo/episode_broken.json): pair.broken.dg (kcal/mol) |
| `ag_dg_wt` | +3.17 | site/data.js (recorded episode demo/episode_broken.json): pair.broken.dg_wild_type (kcal/mol) |
| `ag_cost` | $0.058 | site/data.js (recorded episode demo/episode_broken.json): pair.broken.cost_usd |
| `ag_cap` | $1.00 | demo/run_demo.py line 69: Limits(per_item_cap_usd=1.0) |
| `ag_turns_max` | 6 | src/foldrecall/agent.py, class Limits: max_turns default 6 (model calls per item) |
| `val_le30` | 82 | PROTOCOL.md line 1457 (82 validation chains in the le30 subset) |
| `trainable` | 182.0 M | PROTOCOL.md line 1425 (182.0 M trainable parameters) |
| `ci_passed` | 1,138 | GitHub Actions, ci workflow, 10 Dec 2026, run before the public release: tests passed in each test job |
| `ci_skipped` | 3 | same run: tests skipped in each job (tmtools and MMseqs2 are not installed there) |
| `esmf` | 0.847 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'ESMFold', column mean |
| `llm` | 0.599 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-LLM', column mean |
| `bvl` | +0.004 | results/tables/p4_final/p4_lmfold_b_vs_llm.csv: row le30 (primary), column diff |
| `bvl_ci` | [-0.003, +0.011] | results/tables/p4_final/p4_lmfold_b_vs_llm.csv: row le30 (primary), columns ci_low, ci_high |
| `p1_rel` | 7% | derived: P1 diff / P1 mean_b (results/tables/p4_final/p4_tests.csv, le30) = 0.040348 / 0.55848 |
| `cl_lo` | 0.61 | results/tables/b2_accuracy.csv: minimum of the mean column over methods fable_M, fable_L, opus_M, opus_L, sonnet_M, sonnet_L |
| `cl_hi` | 0.74 | results/tables/b2_accuracy.csv: maximum of the same six rows |
| `esm2` | 0.906 | results/tables/b2_accuracy.csv: section accuracy, method esm2_pll, column mean (96 corrected units) |
| `steps` | 14,916 | PROTOCOL.md line 1429 (14,916 steps for 6 epochs, 2,486 per epoch) |
| `train_chains` | 39,763 | PROTOCOL.md line 1414 (6,391 PDB + 33,372 AFDB = 39,763 training chains) |
| `pdb_train` | 6,391 | PROTOCOL.md line 1414 |
| `afdb_train` | 33,372 | PROTOCOL.md line 1414 |
| `llm_ci` | [0.572, 0.627] | results/tables/p4_final/p4_summary.csv: same row, columns ci_low, ci_high |
| `p1` | +0.040 | results/tables/p4_final/p4_tests.csv: subset le30, test P1, column diff |
| `p1_ci` | [0.031, 0.051] | results/tables/p4_final/p4_tests.csv: subset le30, test P1, columns ci_low, ci_high |
| `p2` | +0.085 | results/tables/p4_final/p4_tests.csv: subset le30, test P2, column diff |
| `p2_ci` | [0.071, 0.099] | results/tables/p4_final/p4_tests.csv: subset le30, test P2, columns ci_low, ci_high |
| `p2_rel` | 17% | derived: P2 diff / P2 mean_b (results/tables/p4_final/p4_tests.csv, le30) = 0.085127 / 0.5137 |
| `p3_a` | 0.599 | results/tables/p4_final/p4_tests.csv: subset le30, test P3, column mean_a |
| `p3_b` | 0.200 | results/tables/p4_final/p4_tests.csv: subset le30, test P3, column mean_b |
| `gap_esmf` | -0.249 | results/tables/p4_final/p4_summary.csv: subset le30, model 'P4-LLM minus ESMFold (reported, not tested)', column mean |
| `gap_esmf_ci` | [-0.274, -0.223] | results/tables/p4_final/p4_summary.csv: same row, columns ci_low, ci_high |
| `allgap_esmf` | -0.159 | results/tables/p4_final/p4_summary.csv: subset all, model 'P4-LLM minus ESMFold (reported, not tested)', column mean |
| `allp` | 0.706 | results/tables/p4_final/p4_summary.csv: subset all, model P4-LLM, column mean |
| `allesm` | 0.866 | results/tables/p4_final/p4_summary.csv: subset all, model ESMFold, column mean |
| `bvl_p` | 0.28 | results/tables/p4_final/p4_lmfold_b_vs_llm.csv: row le30 (primary), column p |
| `pairs` | 200 | results/tables/b2_accuracy.csv column n_pairs |
| `units1` | 96 | results/tables/b2_accuracy.csv column n_units (corrected units) |
| `w_lo` | 0.945 | results/tables/armW_low_differences.csv: units corrected, reference arm_L_same_model, minimum of acc_W over the three models |
| `w_hi` | 0.952 | results/tables/armW_low_differences.csv: same rows, maximum of acc_W |
| `share_ge90` | 70.6% | PROTOCOL.md line 1444 (Amendment 6b): 1,534 of 2,173 test chains (70.6%) have a training relative at 90% identity or more |
| `tmpl_ge90` | 0.928 | results/tables/p4_final/p4_summary.csv: subset 'stratum >=90%', model 'template-only', column mean |
| `tmpl` | 0.084 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'template-only', column mean |
| `rumi_chains` | 1.6 million | PROTOCOL.md line 1461 (RumiFold trains on about 1.6 million assemblies) |
| `head` | 0.572 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'part-3 head S-ESM-T off (pdb+afdb)', column mean |
| `head_ci` | [0.546, 0.600] | results/tables/p4_final/p4_summary.csv: same row, columns ci_low, ci_high |
| `f_pairs` | 5,212 | PROTOCOL.md line 708 (F1 trained on 5,212 pairs) |
| `f_mask_p` | 0.40 | same row, column p |
| `c_mask_p` | 0.80 | same row, column p |
| `mem_scr` | 2.1 | results/tables/p4_final/p4_cost.csv: arm P4-SCR, column peak_gpu_bytes / 1e9 (derived) |
| `mem_llm` | 19.0 | results/tables/p4_final/p4_cost.csv: arm P4-LLM, column peak_gpu_bytes / 1e9 (derived) |
| `r` | 0.558 | results/tables/p4_final/p4_summary.csv: subset 'le30 (primary)', model 'P4-LLM-R', column mean |

## B. Recorded agent episode (Figure 5)

The messages, tool calls, tool results and the answer in the trace are the recorded text of `demo/episode_broken.json`, copied through `site/data.js` (`pair.broken`) without change; the answer is cut after its first paragraph. Numbers inside that text (for example the pLDDT, the log-likelihoods, p_fold) are part of the recording. The numbers around it (tokens, cost, caps, turn limit, p_fold of the pair, stability) are the keys `ag_*` in section A.

## C. Fixed numbers quoted in prose or diagrams

| number | source |
|---|---|
| 0.02 (registered minimum for 'text pretraining helps') | PROTOCOL.md line 1418 (Amendment 6 readings: 'at least 0.02 TM') |
| p at most 5e-6 (sign-flip floor), 10,000 bootstrap draws, 200,000 sign-flips | PROTOCOL.md lines 1418 and 1591 |
| 30 to 256 residues; validation from 2024; test released from 2025-01-01; 6 epochs; seed 20261209 | PROTOCOL.md lines 1414-1416 (Amendment 6), 1429 |
| LoRA rank 64; 12-layer, width-1024 from-scratch trunk; learning rates 1e-4, 3e-4, 1e-3 (1e-4 chosen) | PROTOCOL.md lines 1412-1414 and 1556-1561 |
| E at most 1e-3 (MMseqs2 search for relatives; strict 30% rule); 30 aligned residues | PROTOCOL.md line 1444 (Amendment 6b) |
| 3x pool (100,551 / 33,372 = 3.01); 6,391; 14,916 steps (arms table) | derived from PROTOCOL.md lines 1414, 1429, 1462 |
| 12-epoch extension (Amendment 8): registered 10 Dec 09:10, withdrawn 09:27; Amendment 7 cancelled; SC6 not run | PROTOCOL.md lines 1522, 1538, 1548 and 1504 |
| Dates 9 and 10 December 2026 (registrations, cancellation, withdrawal, results) | PROTOCOL.md entries dated 2026-12-09 and 2026-12-10 |
| Chance 0.5 for a matched pair (scoring 1 / 0.5 / 0) | PROTOCOL.md section 5; results/tables/b2_accuracy.csv (ties score 0.5) |
| 100 test domains; Holm p 1.0 and 'every interval spanning zero' for the corpus test; 4.6-trillion wording replaced by key corpus_tokens | PROTOCOL.md lines 395-407 (measurement C result) |
| Nine open-weight models | PROTOCOL.md line 526 (arm O: 'All nine models') |
| Spearman 'Holm p 1.0' | results/tables/sc_3_link.csv column p_holm, rows metric p_l5 |
| Two passes; nine numbers per residue | PROTOCOL.md line 1412 |
| 46 GB L40S card or 96 GB card, one GPU per arm | PROTOCOL.md lines 1377-1378 (Clarification 7) |
| Router gain comes from chains with a hit (novel stratum has no hit to route) | results/p3/routing.csv: row split test, stratum novel, n_with_hit column |
| P4-LLM-B stop rule judged after epoch 1 instead of epoch 2 | PROTOCOL.md line 1470 (deviation (b)) |
| Hash table entries (d020, d022, d024, d027) and file counts 203, 207, 210, 211 | PROTOCOL.md lines 1424, 1467, 1490, 1575 |
| '257 + 90 = 347' chains in the two lowest strata | results/tables/p4_final/p4_summary.csv, subsets 'stratum novel' (257) and 'stratum <30%' (90), column n_pairs; sum derived |
| '0.0075' is key b_val_gap; '1.5e-5' Holm bound | PROTOCOL.md lines 1569 and 1591 |
| 7-billion-parameter; 'about 7 B' in the LoRA card; the sliver in that card is drawn at 182.0 M of about 7 B (an illustration, no percentage is printed) | OLMo-2-1124-7B (model name); 182.0 M is the key trainable |
| Two tools; three retrievers (MMseqs2, 3-mer index, dense); four endpoints (/health /tools /profile /judge); four agent nodes (guard, model, tools, finalize); nine numbers per residue | src/foldrecall/mcp_server.py (two tool registrations), retrieval.py, service.py (four routes), agent.py (_build), PROTOCOL.md line 1412 |
| Epochs 1 to 6 in Figure 1 and Figure 4; 12-layer trunk; 3x pool; rank 64; two passes | same sources as the rows above (6 epochs, 12-layer from-scratch trunk, 3x pool, LoRA rank 64, two passes) |
| The 25th, 50th and 75th percentile examples (gallery) | scripts rendering site/media (selection rule printed under the gallery, read from site/media/gallery.json) |
| The report page count (see paper/report/fold_recall_report.pdf) | page count of paper/report/fold_recall_report.pdf after the build |
| 10 December 2026 | date of the report and of the page build |

## D. Per-example values from the media files (example captions, not table numbers)

| file | what was read |
|---|---|
| `site/media/learn.json` | chain val00112, 84 residues, rule: Fixed in advance, not picked by eye: of the 82 validation chains with no relative above 30% identity in the training pool, the 32 that are 60 to 150 residues long were sorted by the TM-score of P4-LLM (epoch 6); this is the 75th percentile (rank 24 of 32, nearest rank).; 6 epochs with TM of P4-LLM and P4-LLM-R: epoch 1: 0.3452 vs 0.2796; epoch 2: 0.6048 vs 0.4146; epoch 3: 0.637 vs 0.4675; epoch 4: 0.7423 vs 0.5549; epoch 5: 0.7082 vs 0.583; epoch 6: 0.7118 vs 0.5845 |
| `site/media/shuffle.json` | chain test00724, 126 residues, rule: Fixed in advance, not picked by eye: of the 339 test chains with no relative above 30% identity in the training pool, the 182 that are 60 to 150 residues long were sorted by the TM-score of P4-LLM (epoch 6); this is the 75th percentile (rank 137 of 182, nearest rank).; TM values {'real': 0.8693, 'shuffled': 0.1966} |
| `site/media/gallery.json (entry 1)` | 25th percentile: chain val00240, 68 residues, TM 0.444, rank 9 of 32 |
| `site/media/gallery.json (entry 2)` | 50th percentile: chain val00182, 126 residues, TM 0.6126, rank 17 of 32 |
| `site/media/gallery.json (entry 3)` | 75th percentile: chain val00112, 84 residues, TM 0.7118, rank 24 of 32 |
