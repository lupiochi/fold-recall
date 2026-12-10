# Part 3 plan: one paper, one question (9 Dec 2026, 11:25)

Working document, not a registration. What binds is PROTOCOL.md (part 3 entries of 10:45, 10:54, 10:59, Amendment 2 at 11:13,
Clarification 3 at 11:18). The eight work-package notes are in this folder (`WP1_cuda.md` ... `WP8_model.md`).

## The paper

**Question:** does a model answer from the sequence it is given, or from a relative it remembers? Parts 1 and 2 asked it of
language models on substitutions (matched pairs, masking, shuffles). Part 3 asks it of structure predictors on whole chains
(relatedness strata, a template channel that can be named and switched off) and ends in a tool whose answer says where it came
from. Working title: *Read or recall? Stratified, intervention-based tests of protein sequence use, from substitutions to folds.*
It is not RumiFold: no LLM folder is claimed, the engine is ESMFold, and the contribution is the leakage-aware evaluation, the
causal tests, and a calibrated, provenance-carrying tool. RumiFold's own Figure 3 has ESMFold above it, so beating 0.840 would
say nothing; the registered contrast is system minus engine.

## Work breakdown, owners, status

| WP | Task | Result | Status |
|---|---|---|---|
| WP1 | colabfold-cuda on <node-1> | built `cf-ef2`, `cf-af3` for sm_120; ESMFold2-fast folds ubiquitin at TM 0.968, 0.16 s warm; `cf-af2` does not build (CCCL mismatch); MSA engines unrealistic here | done |
| WP2 | engine cutoffs, licences | OpenFold3/OpenBind-0 and Protenix base saw part of 2025: unsafe on our test window; ESMFold v1, ESMFold2, AF2 are admissible | done |
| WP3 | prior art | strongest angle: do structure predictors read a substitution; recall-stratified monomer benchmark as control; multi-engine tool alone is not novel | done |
| WP4 | substitution test on engines | ESMFold variant-only pLDDT already 0.918 on our pairs; draft registration ready | design only |
| WP5 | audit | 4 blockers, 8 serious; adopted or answered each in Amendment 2 | done |
| WP6 | tool design | `fold_sequence` contract, adapters, router JSON; separate tool set, never given to matched-pair arms | design only |
| WP7 | paper architecture | storyline 1, claims-evidence matrix, figure list | done |
| WP8 | trainable component | template-switchable head on ESM-2, then a multi-engine critic | design only |

## Critical path and gates

1. Data (done): train 6,391 chains after the 95% reduction, validation 310, test 2,173 in 490 units.
2. ESMFold on validation then test (running; 0.5 s per chain) -> score (`steps/p3_score.py`, tested on synthetic data) -> RESULT entry.
3. **G1 failed** (6,391 < 8,000): the trained arms stop until the author decides. This is the one registered stop.
4. Next in value order: (a) the substitution test on engines (WP4; about 20 GPU minutes; extends parts 1-2 directly);
   (b) the template-switchable head (WP8 A; 4 GPU hours; needs a decision on G1); (c) the tool (WP6; 36 h of work, no GPU);
   (d) figures F3-F5 and the annex tables (no GPU).

## Risk register

| Risk | Where | Guard |
|---|---|---|
| Strata confounded with length | novel stratum is short chains | coverage-aware hit rule, length table per stratum (done, in the search log) |
| Too few units in a stratum | `<30%`: 25 test units | strata under 30 units are descriptive only |
| Router fitted on 233 chains | small fit | six features, least squares, size reported beside the result |
| Template channel = what defines "novel" | system equals engine on novel by construction | reading rule restricted to chains with a hit (Amendment 2, item 8) |
| FoldBench comparison to a published number | LDDT metric, unknown normalisation | withdrawn as a test; ESMFold run by us if the target list is fetched |
| AFDB distillation in ESMFold2 / SimpleFold | cannot be stratified by PDB date | stated limit |
| Test window unsafe for 2025-trained engines | OpenFold3, Protenix | not run on the test set |
| GPU job ends 10 Dec 17:40 | hard end | order above; cut (b) and (c) first |

## Decisions that belong to the author

1. G1: train the heads anyway on 6,391 chains (WP8 A), or stop the trained arms and keep the paper to the system plus the
   substitution test?
2. Register and run the substitution test on ESMFold v1 (and ESMFold2-fast through colabfold-cuda)?
3. Whether the tool (WP6) is built before the paper is drafted.
