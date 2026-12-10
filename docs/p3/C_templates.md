# C_templates: template channel inputs and training retrieval

## Built
- `src/foldrecall/fold3_tfeat.py`: `template_bins`, `template_scalars`, `shuffled_bins`, `load_template_table` (contract signatures). Classes are `fold3.distance_bins`; -1 for unplaced pairs and the diagonal.
- `steps/p3_train_templates.py`: retrieval for training queries against the UNREDUCED pool (20,435 entries, keyed by PDB entry id). Default: other entry AND release strictly earlier. `--no-date-rule`: other entry only. `--afdb-only`: AFDB queries only. `--reuse-raw`: reuse the mmseqs table when the query fasta is unchanged.
- `tests/test_fold3_tfeat.py`: 19 tests, no GPU or mmseqs, including an end-to-end run through a fake mmseqs.

## Commands (node CPU, 24 threads)
```
python scripts/06_structure_recall.py p3_train_templates --data $E/fold-recall/p3 --mmseqs $E/fold-recall/env-mmseqs/bin/mmseqs --threads 24
python scripts/06_structure_recall.py p3_train_templates ... --no-date-rule --reuse-raw    # templates/train_hits_nodate.csv (done)
python scripts/06_structure_recall.py p3_train_templates ... --no-date-rule --afdb-only    # templates/train_hits_nodate_afdb.csv (once AFDB exists)
```

## Verified (run)
- 19/19 tests pass; ruff clean. VERIFIED.
- Date-rule pass: 6,391 rows, 2,505 template entries. No-date pass: reused the mmseqs table, 6,391 rows, 3,962 template entries, exit 0, no leftover processes. VERIFIED.
- `chains_afdb.csv` is absent, so there are no AFDB rows yet. VERIFIED.
- 164 of 8,874 queries reached `--max-seqs 1000`; a truncated list could hide a hit. INFERRED negligible, not tested.

## Not verified
- The shuffled-donor control on real chain pairs (the caller must choose an unrelated donor).
- `--afdb-only` on real AFDB data (tested only on a synthetic file).

## Template strata (best counted hit, identity)

| query set | n | novel | <30% | 30-50% | 50-90% | >=90% |
|---|---|---|---|---|---|---|
| train, unreduced, date rule | 6391 | 2731 (43%) | 427 (7%) | 1150 (18%) | 998 (16%) | 1085 (17%) |
| train, unreduced, no date rule | 6391 | 1553 (24%) | 348 (5%) | 1132 (18%) | 1035 (16%) | 2323 (36%) |
| val, reduced pool (hits_val.csv) | 310 | 77 (25%) | 6 (2%) | 37 (12%) | 43 (14%) | 147 (47%) |
| test, reduced pool (hits_test.csv) | 2173 | 257 (12%) | 90 (4%) | 142 (7%) | 150 (7%) | 1534 (71%) |
| val, unreduced (diagnostic) | 310 | 75 | 7 | 37 | 42 | 149 (48%) |
| test, unreduced (diagnostic) | 2173 | 256 | 88 | 141 | 137 | 1551 (71%) |

VERIFIED (`templates/strata_templates.csv`, `strata_templates_nodate.csv`). The diagnostic rows show the pool reduction does not explain the gap.

## Reading
- With the no-date rule a training chain has a >=90% template in 36% of cases (2323 of 6391), against 71% for test. The date rule explains most of the training shortfall: a chain only sees earlier entries. Without the rule the gap is smaller but still large. The counts are VERIFIED; the cause is INFERRED from the rule.
- Consequence (INFERRED): training sees close templates less often than test does. Read template-on results per identity stratum, and use the template-off and shuffled controls to isolate the channel.
