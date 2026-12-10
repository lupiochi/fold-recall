# Protocol (registered 2026-12-08, before any language-model call)

Everything below is fixed before the models see a single test item. Changes after that point are listed in
DEVIATIONS (to be filled in, never edited away) and reported in the paper.

## 1. Question

When a protein sequence is changed so that it no longer folds, does a language model notice, or does it answer
from the wild type it recalls? The test is **sensitivity to a counterfactual**: same protein, same new amino
acid, a different position, and the experiment says one position destroys the fold and the other does not.

What a result can and cannot show: accuracy above chance shows that the answer depends on *where* the sequence
changed. It does not show how (physics, conserved-position statistics, or recall of the family). Accuracy at
chance shows that the answer did not depend on it. We therefore always report the references in section 5.

## 2. Data (frozen)

* Source: Tsuboyama et al. 2023, Zenodo 7992926, file `Tsuboyama2023_Dataset2_Dataset3_20230416.csv`
  (checksum of the archive verified), column `dG_ML` (kcal/mol, positive = stable; `<-1` and `>5` are censored).
* Only true wild types (names ending `.pdb`, no background mutation) and their single substitutions.
* Wild type eligible if 2.0 <= dG <= 4.5, sequence unique, length 30-72.
* Pair = two single substitutions of one wild type with the **same new amino acid at different positions**:
  **broken** (dG <= 0, includes the censored `<-1`) and **tolerated** (|dG - dG_wt| <= 0.5). Mutations to or from
  cysteine and censored `>5` values are excluded. The new amino acid is matched, so a rule that looks only at what
  was inserted scores exactly 0.5.
* Both protease readouts must support the label (added 8 Dec 2026 before any model call, after
  `scripts/audit_labels.py` showed 2 of 136 tolerated variants with disagreeing trypsin/chymotrypsin values):
  broken needs dG_trypsin <= 1 and dG_chymotrypsin <= 1; tolerated needs both within 1 kcal/mol of the wild type.
  The frozen item files are `runs/items_v3/` (`runs/items/` and `runs/items_v2/` are superseded and unused except that the pilot used 2 of the dev domains).
* Two pairs per domain (distinct new amino acids, four distinct positions). Seed 20261208.
* Test: 50 natural + 50 designed domains (100 domains, 200 pairs; widened from 30+30 on 8 Dec 2026 13:15, before the freeze and before any test item was sent, because the pilot showed the cost per call is far below the projection). Natural domains: at most one per homology
  cluster. Designed domains: round-robin over topology labels. Dev: 4 + 4 further domains from different units,
  used only for prompt formatting (section 4).
* Controls per domain: the wild type (should fold) and a composition-preserving shuffle (should not).
* Items carry an opaque id; the request sent to a model contains only the sequence.
* Statistical unit: the homology cluster for natural domains (several domains could share one), the domain for
  designed ones.

Known limits, stated now: the table is public since 2023 and may be in training data (per-variant values are
unlikely to be memorised; recognising the domain is the realistic route, and we measure that, section 6); designed
domains cannot be recalled by name, which is why they are a separate stratum; stability here is a proteolysis
readout at room temperature, not structure.

## 3. Models, settings and arms

`claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`, Message Batches API, no tools, thinking left at the model
default (always on for Fable and Opus; Sonnet decides by itself and did not think at all in the pilot), no sampling
parameters (not accepted). One user message per item, the prompt in `src/foldrecall/prompts.py`
(`PROMPT_VERSION = "v1"`), identical for every model and item. `max_tokens` = 16000 for every request.

Arms, in priority order (all items are the 100 test domains x 6 items = 600 items per model unless stated; the
order is the order of submission, later arms are dropped, never reordered, if the credit runs short):

1. **M, main:** `output_config.effort = "high"` for all three models, replicate 1. Primary outcome.
2. **L, low effort:** the same with `effort = "low"`. Secondary: does more thinking improve sensitivity? Accuracy
   at high minus accuracy at low, paired per pair, per model. A recall answer needs no deliberation, so a gain with
   effort is evidence for reasoning; no gain is evidence against it (for Sonnet, which did not think at "high",
   the arm mostly shows whether the setting changes anything).
3. **P, recognition probe:** the 100 wild types, probe prompt v1, per model, replicate 1, effort "high".
4. **R, retest:** replicate 2 of arm M on the domains whose `sha256("retest|" + domain)` ends in one of the hex
   digits 0-7 (about half), to measure within-model variability. The primary analysis uses replicate 1 only; with
   retest data a sensitivity analysis averages p_fold over replicates first.
5. **T, tool arm:** an agent (LangGraph) with precomputed protein-language-model and structure tools on a
   pre-specified subset, reported separately.

## 4. Pilot and freeze

* The pilot used 2 of the 8 dev domains (1 natural, 1 designed; 12 items; 3 models; plus 2 wild types for the probe)
  and exists to find format failures, truncation and the real cost per call. It is never used to choose between
  prompts on accuracy and its accuracy was not computed.
* The prompt may change only for format failures, only on dev, and every change is logged. After the freeze no
  prompt change is allowed.
* Freeze: sha256 of PROTOCOL.md, items_public.csv, items_private.csv, selection.json, baselines.csv, the prompt
  and probe templates and the three core source files are written to `runs/items_v3/FREEZE.json` before the first
  test request is submitted.

## 5. Outcomes and references

**Primary.** Per model, pair accuracy A: for each pair, score 1 if p_fold(tolerated) > p_fold(broken), 0.5 on a
tie, 0 otherwise; average over a unit's pairs, then over units (each unit weighted equally). The primary analysis uses replicate 1 of arm M only (a
sensitivity analysis averages replicates where arm R exists). Chance = 0.5.

**References, all computed on the same pairs** (code: `baselines.py`):
* Variant-only (information the model also has): ESM-2 650M pseudo-log-likelihood of the variant (**the
  pre-specified comparator**), ESMFold v1 mean pLDDT, hydrophobic moment.
* Wild-type-informed (upper reference points, they know the wild type and the mutation): ESM-2 masked-marginal
  log-likelihood ratio, BLOSUM62, hydropathy change, "the wild-type residue is hydrophobic" rule.
* `mut_identity` (a constant per new amino acid) must score exactly 0.5 by construction.
* No supervised stability predictor is used (ThermoMPNN and similar are trained on this very dataset).

**Secondary** (reported with the same intervals, labelled secondary): p_fold on wild types and on shuffles;
wild-type secondary-structure accuracy (Q3) and long-range contact precision at L/5 against the reference
structure; how much the predicted secondary structure of the broken vs the tolerated variant departs from that of
the wild type; accuracy by stratum (natural vs designed); accuracy by recognition of the wild type (probe,
natural domains only); effect of the number of mutations is not tested (single substitutions only).

Structure scoring details (fixed 8 Dec 2026): reference structures are the AlphaFold models shipped with the dataset
(for natural domains too), identical in sequence to the table for all 400 wild types; secondary structure is
DSSP collapsed to H/E/C by an in-house implementation that agrees with `mkdssp` 3.0.10 on all 21,063 residues of
those structures. Contact precision follows the CASP convention: only long-range pairs (sequence separation >= 12)
count, a predicted pair closer than that (the prompt forbids it) is discarded and counted as an instruction
violation, precision is taken over the top L/5 by stated probability with a denominator of L/5 (missing predictions
count as wrong). Random-guess reference values are reported beside every structure number.

## 6. Statistics

* Unit-level analysis throughout. Interval: percentile bootstrap over units, 10,000 resamples, seed 0.
* Decisions use exact randomisation (sign flips of unit-level deltas; exact enumeration up to 16 units, otherwise
  200,000 Monte Carlo flips, p = (1 + count)/(1 + draws)), not the bootstrap.
* Confirmatory tests: (a) per model A > 0.5, three tests, Holm-corrected; (b) per model, A minus the ESM-2
  pseudo-log-likelihood accuracy on the same pairs (paired), three tests, Holm-corrected. Everything else is
  exploratory and labelled so.
* Every aggregate is reported with n pairs, n units, the unit-level quartiles and range.
* Missing outputs (unparseable, refusal, truncation): the pair scores 0.5 (no information) in the primary analysis;
  counts are reported per model; the complete-pair analysis is reported beside it.
* Recognition probe: each model is asked, on the wild-type sequence only and in a separate call, to name the
  protein and a PDB ID. "Recognised" = the stated PDB ID equals the true one (strict, a lower bound).

## 7. Gates (pre-committed)

* **G1, before any LLM spend:** `mut_identity` accuracy is exactly 0.5, and both the ESM-2 log-likelihood ratio and
  the wild-type-hydrophobic rule reach at least 0.65 on test pairs. If a known predictor cannot solve the pairs,
  the pairing or the labels are suspect and we stop.
* **G2, pilot:** per model, at least 90% of dev outputs parse (parser fixes allowed, prompt changes under section
  4); refusals above 10% are reported and kept as missing, not excluded.
* **G3, cost:** every submission states its estimated cost and an explicit cap, the helper refuses above the cap,
  and at least 15% of the credit stays unspent. All spending ends 10 Dec 2026 18:00 (credit expires 11 Dec 01:00 CET).
* **Controls on the models:** a model whose median p_fold on shuffled sequences is not below its median on wild
  types is reported as not sequence-aware.

## 8. Not done

No test-set prompt tuning, no dropping of domains or pairs after outputs exist, no per-model prompts, no selection
of "interesting" items, no tool use in the main arm. A tool arm (precomputed structure and likelihood tools behind
an MCP server, run through a LangGraph agent) is secondary, runs on a pre-specified subset and is described
separately.

## DECISIONS (filled in as they are made)

* 2026-12-08 13:01, **G1 passed** (items_v2, 120 test pairs, 60 units; accuracy with unit-bootstrap 95% interval):
  `mut_identity` 0.500 (ties on all pairs, as built); ESM-2 masked-marginal log-likelihood ratio (wild-type-informed)
  0.975 [0.942, 1.000]; "wild-type residue hydrophobic" rule 0.858 [0.788, 0.921]; BLOSUM62 0.788. The pairs are
  therefore solvable, the labels and pairing are sound.
* 2026-12-08 13:01, **consequence for the interpretation** (written before any model result): variant-only protein
  models already reach 0.917 (ESM-2 650M pseudo-likelihood, [0.858, 0.967]) and 0.925 (ESMFold mean pLDDT,
  [0.875, 0.967]) with no wild type. Succeeding on these pairs therefore does NOT require recalling the wild type
  and cannot by itself separate "recall" from "sequence statistics" from "biophysical reasoning". The paper will
  state three explanations, not two, and the separating evidence is the designed stratum (cannot be recalled by
  name), the recognition split, and the comparison with the variant-only references. A model that reaches the
  references is "as sensitive as a protein language model", not necessarily more.
* `kd_delta` and the wild-type-hydrophobic rule are the same method on these pairs (the matched new residue
  cancels); they are counted as one reference.

* 2026-12-08 13:12, **pilot read-out** (formatting and cost only, 36 main + 6 probe requests, Batch API, effort high):
  all 42 requests succeeded; 0 refused, 0 truncated; a usable p_fold in 36/36 (G2 passed: >= 90%); output tokens
  median 1,515 (Fable), 1,561 (Opus), 943 (Sonnet), maximum 1,988; cost per call (batch) $0.033 Fable, $0.016 Opus,
  $0.005 Sonnet; whole pilot $0.72. Secondary-structure string of the right length in 12/12 (Fable), 12/12 (Opus),
  3/12 (Sonnet, which does not think); every Fable/Opus/Sonnet answer with contacts included some pairs closer
  than 12 residues, which are discarded under the protocol rule. The probe works: all three models named the
  434 repressor with the correct PDB ID 1R69 and gave only a generic "designed mini-protein" for the designed domain.
* 2026-12-08 13:15, **deviation from section 4 as first written** (the rule "max_tokens = 1.5 x the 99th percentile
  of pilot output tokens"): not used, because 12 answers per model cannot estimate a 99th percentile; `max_tokens`
  is 16000 for all models (8x the largest pilot answer). Billing is by tokens produced, so a high ceiling costs
  nothing and truncation would cost data.
* 2026-12-08 13:15, **scale and arms**: with about $0.055 per item across the three models, one pass over 600 items
  costs about $33 and the credit left is about $99. Test widened to 100 domains (section 2); arms and their order are
  fixed in section 3; arms are dropped from the end if the credit runs short; at least 15% of the credit stays unspent.

* 2026-12-08 13:17, **G1 re-checked on the final items (`items_v3`, 200 test pairs, 100 units; accuracy and 95%
  unit-bootstrap interval): passed.** `mut_identity` 0.500 (ties on all 200 pairs); ESM-2 masked-marginal
  log-likelihood ratio (wild-type-informed) 0.960 [0.930, 0.985]; hydropathy/"wild-type residue hydrophobic" rule 0.855
  [0.802, 0.902]; BLOSUM62 0.795. Variant-only references: ESM-2 650M pseudo-likelihood 0.910 [0.865, 0.950]
  (natural 0.910, designed 0.910), ESMFold mean pLDDT 0.915 [0.870, 0.955], hydrophobic moment 0.655. Wild type scores
  above its shuffle for 100% of domains under ESM-2 (pseudo-likelihood -1.83 vs -2.90). The 2026-12-08 13:01 entry
  above refers to the superseded 60-domain list; its conclusions are unchanged.
* 2026-12-08 13:30, **arms M, L, P and R executed as registered** (Batch API; `scripts/spend_report.py`): 1,800 main
  requests per arm M and L, 300 probe requests, 1,008 retest requests; every request succeeded, none refused, none
  truncated. Spend $76.79 (pilot $0.72, M $34.74, L $18.68, P $3.40, R $19.27), credit left $23.21, of which
  $8.21 may be spent before the 15% reserve; arm T (tools, live API at standard prices) must fit inside that.
* 2026-12-08 13:32, **arm R read-out** (`scripts/analyze_retest.py`; 56 domains, 112 pairs, 336 items per model;
  sensitivity analysis registered in section 3). Within-model variability is large: the same prompt gives the same
  `p_fold` on only 27% (Fable), 30% (Opus) and 42% (Sonnet) of items (Spearman 0.81, 0.71, 0.84), and the pair
  outcome (1 / 0.5 / 0) is the same in both replicates for 61%, 45% and 54% of pairs. Accuracy on these domains:
  replicate 1 0.737 / 0.656 / 0.714, replicate 2 0.674 / 0.634 / 0.688, mean of the two `p_fold` 0.732 / 0.679 /
  0.772 (Fable / Opus / Sonnet); ESM-2 pseudo-likelihood 0.920 on the same pairs. Replicate 2 minus replicate 1 is not
  distinguishable from zero for any model (Holm p >= 0.54); averaging minus replicate 1 is +0.058 for Sonnet (95%
  unit-bootstrap interval 0.013 to 0.103, randomisation p 0.023, Holm over the three models 0.07) and about zero for
  Fable and Opus. Reading: one draw per item is a noisy score and the primary numbers (replicate 1) carry that noise;
  the model ranking inside the 0.63 to 0.71 band is not stable. The primary analysis is unchanged.
* 2026-12-08 13:36, **exploratory analyses, not registered** (`scripts/analyze_explore.py`, arm M replicate 1; to be
  labelled exploratory wherever reported): (1) models tie on 14.5% (Fable), 30.5% (Opus) and 33.5% (Sonnet) of pairs;
  on the pairs they separate accuracy is 0.730, 0.685 and 0.770 (ESM-2 0.910 on all, no ties). (2) By the amino acid
  introduced (64 charged, 64 polar, 40 hydrophobic, 24 proline, 8 glycine pairs) Opus is below chance on hydrophobic
  substitutions (0.471, 40 pairs); class sizes are small, no test was run. (3) The LLM answer is right about as often
  when ESM-2 is wrong as when it is right (Fable 0.611 vs 0.643, Opus 0.500 vs 0.473, Sonnet 0.500 vs 0.522; ESM-2
  wrong on only 18 pairs); the models' correctness looks close to independent of ESM-2's, but 18 pairs is too few
  to say more than that.
* 2026-12-08 14:25, **arm T (tools), design fixed before the run.** Agent: `src/foldrecall/agent.py` (LangGraph graph
  guard -> model -> tools -> finalize), tools served by `src/foldrecall/mcp_server.py` over stdio (ESM-2 650M
  pseudo-likelihood profile and ESMFold v1 confidence for the sequence in the question, from a cache whose means
  match `baselines.csv`; reference scale from wild types outside the benchmark by domain and homology unit, no
  labels). Prompt = registered main prompt with the one sentence "no tools or databases are available" replaced by
  "two tools are available and you may use them"; effort high, max_tokens 16000, no sampling parameters; at most
  6 model calls, 6 tool calls and $1.00 per item, run-wide cap enforced against the worst case of the next call; the
  tools answer only for the item's own sequence (a tool answering for an edited sequence would reveal which
  sequences are benchmark items). Live API at standard prices (no batch discount). Live smoke test on the two
  variants of one *dev* pair, three models, $0.46: tools were called by Opus (2 of 2) and Fable (2 of 2), by Sonnet
  never; no parse failure of p_fold; a contact list with pairs closer than 12 residues is dropped by the parser as
  in the main arms. Cost per episode: Sonnet $0.018, Opus $0.06, Fable $0.15. **Scope:** Sonnet 5.5 and Opus 5.5
  (Fable would use the credit alone), one replicate, on the broken and tolerated variants of the 20 test domains with
  the smallest sha256("tool|" + domain) (80 items per model, 40 pairs, 13 designed + 7 natural domains), global cap
  $7.00 so that at least 15% of the credit stays unspent. Analysis (secondary, descriptive): pair accuracy as in
  section 5; paired difference to the same model's arm M answer on the same pairs and to ESM-2 pseudo-likelihood,
  unit-bootstrap interval, randomisation test, Holm over the two models; share of items on which a tool was called;
  cost. Missing answers score 0.5 and are counted. The 20-domain subset has few natural domains, so the strata are
  shown with their n and not tested.
* 2026-12-08 15:05, **arm T read-out** (`scripts/analyze_tool_arm.py`; 160 episodes, every one ended on a final
  answer, none refused or cut, all with a usable p_fold; $6.17, so $83.42 of the $100 is spent and $16.58 left;
  40 pairs in 20 units, 14 natural + 26 designed pairs). Behaviour: Opus called a tool on 86% of items (1.75 tool
  calls per item; on 7 items it asked about a different sequence and was refused), Sonnet on 1% (1 of 80), so for
  Sonnet arm T is a second plain run. Pair accuracy with tools: Opus 0.862 [0.738, 0.962] (Holm p < 0.001 against
  chance), Sonnet 0.725 [0.600, 0.838]. Paired difference to the same model's arm M answers on the same pairs: Opus
  +0.300 [0.163, 0.438] (randomisation p 0.001, Holm 0.002; Opus without tools scored 0.5625 on these 40 pairs),
  Sonnet 0.000. Difference to ESM-2 pseudo-likelihood on the same pairs (0.950): Opus -0.088 [-0.175, 0.000]
  (Holm 0.12), Sonnet -0.225 [-0.350, -0.113] (Holm 0.007). Exploratory: Opus 0.922 on pairs where it used a tool on
  the tolerated variant (32 pairs), 0.625 where it did not (8 pairs). Reading: an agent that actually calls the
  protein-model tool reaches close to the tool's own accuracy, which says the tools are being used and are doing
  the work, not that the model has learned to fold proteins; the evidence is 40 pairs, one replicate, one model that
  used the tools, and a subset with few natural domains.
* 2026-12-08 15:35, **EXPLORATORY analyses A1-A5 on existing answers, no API call** (agent-written scripts
  `scripts/analyze_a*.py`, tables `results/tables/a*_*`; 18 p-values in three pre-defined Holm families, everything
  else intervals or descriptive; about 80 interval estimates in all, discount accordingly).
  **A1, averaging** (200 pairs, 100 units; means of the answers that parsed, rounded to 10 decimals so that a tie does
  not depend on summation order; added after a first run that gave 0.8625): single answer sets 0.6125-0.740; per-model
  mean of effort high and low 0.665-0.783; three-model means 0.760 (high) / 0.775 (low); mean of all six answers 0.865
  [0.813, 0.913], 4 ties. Against the best single set (Fable, effort low, chosen after seeing the data) all six is +0.125
  [0.070, 0.180], Holm p 0.0003 (family of 6); no other combination differs after Holm. Part of the gain is ties
  resolved (decided pairs: single sets 0.64-0.84, all six 0.865). Arms M and L are two draws at different effort, not
  replicates (same pair outcome on 40-52% of pairs), so effort is confounded with redrawing.
  **A2, item-level view** (400 test variant items; intervals only): pooled AUROC against matched-pair accuracy: ESM-2
  pseudo-likelihood 0.598 vs 0.910 (95% of its variance lies between domains), ESMFold 0.697 vs 0.915, Fable 0.677 vs
  0.712, Opus 0.631 vs 0.628, Sonnet 0.605 vs 0.688, six-answer mean 0.682 vs 0.865. Unmatched within-domain comparisons
  equal matched ones for every single model (+-0.02). Within-domain Spearman with dG: ESM-2 0.68, ESMFold 0.66,
  six-answer mean 0.54, single models 0.24-0.35; the 60 censored "<-1" values are kept as tied lowest ranks. The pair
  design does not flatter the LLMs; it hides that the protein models' scores are protein-specific.
  **A3, added value over ESM-2** (logistic regression without intercept on tolerated-minus-broken differences, penalty 1
  fixed in advance, features scaled by their training-fold root-mean-square, leave-one-unit-out over 100 folds): ESM-2
  alone 0.910 (log-loss 0.205); ESM-2 plus the six-answer mean 0.960 [0.930, 0.985] (log-loss 0.133); log-loss -0.072
  [-0.111, -0.039], Holm p < 0.001; accuracy +0.050 [0.010, 0.095], Holm p 0.029 (family of 2); the unfitted sum of the
  scaled differences gets 0.950. The two signals are uncorrelated across pairs (r -0.018); the combination fixes 12 of
  ESM-2's 18 errors and breaks 2, so the effect is about 10 pairs. Descriptive: a single answer set adds +0.005 to
  +0.040. The by-stratum split in the A3 table uses the registered stratum labels (see the 2026-12-08 stratum
  deviation below).
  **A4, ESM-2 size** (8M, 35M, 150M, 3B checkpoints downloaded on the frontend; the 650M re-run reproduces
  `baselines.csv` to 4.4e-16): pair accuracy 0.810, 0.840, 0.915, 0.910 (650M), 0.930. Against the best single Claude
  answer set (0.740): 35M +0.100 [0.030, 0.168], Holm 0.042; 8M +0.070, Holm 0.40; 150M and larger +0.17 to +0.19, Holm
  < 0.001. Against the six-answer mean (0.865) no size differs after Holm (family of 10, widened from 5 after the first
  run).
  **A5, error table** (14 cells, no tests): every method does better when the tolerated site is nearer a chain end;
  Fable and Opus are weaker on the shortest third of domains (0.63 and 0.54); Opus scores 0.471 when a hydrophobic
  residue is introduced (40 pairs); differences under about 0.1 are noise.
  **Check of the registered arm R averaging**: rounding the means to 10 decimals changes 0 of 112 pairs, so the arm R
  numbers above stand.
* 2026-12-08 15:55, **EXPLORATORY, does the answer text show recall of the wild type?**
  (`scripts/analyze_recall_signature.py`; visible answer text of arms M, L and T only, never thinking; no API call.)
  An answer "asserts a substitution" when it writes X<pos>Y (original residue, position, residue now there) with Y equal
  to the residue actually shown at <pos>. Only that explicit form is detected, so every rate is a lower bound. Result:
  asserted substitutions are rare, 0.5-4.5% of answers per model and arm (Sonnet almost none, Fable highest: 4.0% and
  4.5% on broken and tolerated variants at effort low), and almost always right when made: the true mutation is named
  in 75-100% of the asserted cases for Fable and Opus (2-9 cases per cell, Fable and Opus) (position chance about 2%), and the stated original residue is
  right every time it is the true position. The same models also assert substitutions on 1-3% of unchanged wild types,
  where the stated original residue is wrong every time (false claims), and 1-4 answers per model and arm state a
  substitution that contradicts the sequence they were shown. In arm T, Opus asserts on 7.5% of variants. Reading: some
  answers do compare the shown sequence with a remembered wild type and locate the change (so recall of the wild type
  is real for a few percent of items), but explicit recall cannot explain accuracy of 63-71% by itself; implicit use
  of recall inside the hidden reasoning is not visible here and is not excluded.
* 2026-12-08 15:40, **independent review** (`REVIEW.md`, read-only on the study; no model call): the frozen items rebuild
  bit-for-bit, FREEZE.json hashes match, the statistics are implemented as registered, no label can reach a request.
  Findings that change the text of this protocol's results are logged under DEVIATIONS.
* 2026-12-08 16:33, **EXPLORATORY, what the pair accuracy rests on (B1 shortcut rules, B2 burial, B3 dependence)** (`scripts/analyze_b1_shortcuts.py`,
  `analyze_b2_burial.py`, `analyze_b3_dependence.py`, tables `results/tables/b1_*`, `b2_*`, `b3_*`; existing answers, corrected
  units (96), unit bootstrap 10,000 seed 0, no API call; the only tests are B1's six rules against chance (Holm) and B2's
  burial rule and "rule-wrong pairs" against the six answer sets and ESM-2 (two Holm families of 7); everything else is
  intervals, read loosely among several hundred). **B1.** Rules that know nothing about proteins: distance from the nearer
  chain end 0.586 [0.521, 0.651] (Holm p 0.066), relative position 0.545, hydropathy of the variant window i-3..i+3 0.395
  (the direction fixed in advance was wrong; reversed 0.605, a post-hoc reading), the same window on the wild type 0.555
  (needs the wild type), and a leave-one-unit-out logistic regression on the four position and context features 0.622
  [0.547, 0.694] (Holm p 0.014). That last rule learns its direction from this benchmark's labels, which the models never
  saw. Rule minus model: Opus high -0.007 [-0.101, 0.087], Opus low +0.011 [-0.081, 0.104], Sonnet high -0.065 [-0.151,
  0.023], Sonnet low -0.024 [-0.112, 0.065], Fable high -0.094 [-0.185, -0.003], Fable low -0.115 [-0.203, -0.029]; the models
  tie on 29-79 of the 200 pairs (rules almost never), which caps their score. Reading: a modest positional and
  local-hydropathy signal exists in the pairs and an equally modest rule matches Opus and Sonnet; Fable is above it.
  **B2.** From the AlphaFold wild-type models (Shrake-Rupley exposure, Tien 2013 maxima; DSSP; all 400 positions scored, all
  structures match the wild-type sequence): the rule "the more buried mutated position is the broken one" scores 0.943
  [0.911, 0.974], 0.21-0.33 above every Claude answer set (Holm p < 0.001) and level with ESM-2 0.906 (+0.036 [-0.016,
  0.094], Holm p 0.27). The models' accuracy does not rise with the burial gap (thirds of the pairs: 0.54-0.79, only Fable
  high rises; the rule 0.83 / 1.00 / 1.00), and given two variants with the same label they do not prefer the more
  exposed one (0.47-0.54). On the 11 pairs where the burial rule is wrong the models are not worse (0.59-0.91; only Fable
  low is clearly above chance, 0.91 [0.77, 1.00], Holm p 0.027), which is too few pairs to say whether the answers carry
  information beyond burial. **B3.** Accuracy does not depend consistently on the stability gap or the length. It is
  higher on domains with a more stable wild type for the Claude answer sets (top minus bottom third: Fable high +0.196
  [0.066, 0.319], Sonnet high +0.216 [0.083, 0.348], Sonnet low +0.134 [0.002, 0.267]; ESM-2 -0.037 [-0.145, 0.072]; the
  thirds differ in natural/design make-up, not adjusted). On the unchanged wild types no model ranks the domains by their
  measured stability (Spearman -0.09 to +0.09, every interval spans 0; wild-type dG spans only 2.05-4.27). Overall reading:
  the benchmark is almost solved by burial, the models' answers are not a burial heuristic, and what they use (recall of the
  family or the protein, general knowledge, a weak positional signal) is not separated by these data.
* 2026-12-08 17:45, **REGISTERED, NOT RUN: arm W, the wild type and the substitution are given** (`src/foldrecall/wildtype.py`,
  `scripts/run_wildtype_arm.py`, `tests/test_wildtype.py`). A post hoc addition: it was designed after arms M, L, P, R and T
  were analysed, and what is fixed here is its design and analysis, before any of its answers exist. It needs API credit,
  is not submitted without the author's go-ahead, and would use most of the 15% reserve of gate G3, which then needs an
  entry under DEVIATIONS. **Question.** In arms M and L a model sees the variant only. To rate it, it has to (a) notice or
  recall what the unchanged sequence was and (b) know what the change does to the fold. Arm W removes (a): the request
  states the substitution and shows the wild-type sequence. **Design.** The 400 variant items of the test split (200 pairs;
  the wild-type and shuffled controls are not sent, there is no substitution to state). Three models, Message Batches API,
  `effort = "low"` (the cheaper registered setting; arm L is the paired reference), `max_tokens` 16000, replicate 1, one
  request per item and model (1,200 requests), record ids starting with `w_`. Prompt: the registered main prompt v1 with one
  block inserted before the sentence "Answer from your own knowledge and reasoning; ...": the substitution in the usual
  notation (for example W9A), its position and both residues, the wild-type sequence, and a line saying that the three
  answers are about the variant. The block says nothing about stability or the outcome. Version v1, sha256 of the unfilled
  template `b837f5fadfd090ec86f9fda9686c69486a96626b4c890963e48b752cda1c300b`, identical for every model and item. The
  substitution is computed from the two sequences and checked against the private table when the arm file is written; the
  arm file holds item_id, seq, length and wt_seq and nothing else. Trial before the run: 2 development items x 3 models
  (replicate 0, 6 requests), for format, truncation and the real token counts only; its accuracy is not computed, and the
  prompt may change only for a format failure, on dev, logged here (the rules of section 4). **Analysis.** Pair accuracy as
  in section 5 on the corrected units (96), the registered units beside it, unit bootstrap 10,000 seed 0, missing outputs
  as in section 6. Per model, arm W minus arm L on the same 200 pairs (paired per pair, averaged within units), interval by
  unit bootstrap, decision by sign-flip randomisation, three tests, Holm-corrected. Descriptive, no test: arm W beside the
  rules that are also given the wild type and the substitution (ESM-2 masked-marginal ratio 0.960, hydropathy 0.855,
  BLOSUM62 0.795) and beside the burial rule (0.943); values by provenance. **Reading, fixed now.** If a model's W minus L
  interval lies above 0 (Holm p < 0.05), being told what changed helps that model: part of its variant-only shortfall is
  not noticing or not recalling the change. If the interval includes 0, handing over the wild type does not help: the
  limit is what the model knows about the effect of a substitution, and better recall or retrieval of the parent cannot
  be expected to help either. Arm W cannot separate being told the position from being shown the wild type (both are
  given at once). It is the reference point for any retrieval arm in which the parent sequence can be found. **Cost.**
  From the measured tokens of arm L (533 in, 746-832 out per request) and the longer prompt (about 760 in): about $13, and
  $14.73 at 900 output tokens (Fable 8.42, Opus 4.21, Sonnet 2.10). Credit left $16.58, of which $1.58 is above the G3
  reserve. The cap is whatever the author releases; if the estimate from the trial's measured tokens is above it for three
  models, Fable (the most expensive) is dropped, then Opus; a model is run on all 400 items or not at all. All spending
  ends 10 Dec 2026 18:00 (G3). Checked without the API on 8 Dec (62 unit tests; the arm file built from the frozen items:
  400 variants of 100 wild types, exactly one difference each, no id shared with the 32 development variants).
* 2026-12-08 18:17, **REGISTERED BEFORE ITS DATA EXIST: measurement C, are the wild-type sequences in a public training
  corpus** (`src/foldrecall/corpus_search.py`, `scripts/run_corpus_search.py`, `scripts/analyze_corpus_exposure.py`,
  `cluster/corpus_run.sh`). A post hoc addition, designed after arms M, L, P, R and T were analysed; what is fixed here,
  before any benchmark sequence was searched, is the search and its analysis (this entry was saved at 18:17:23 and the
  search was started at 18:17:25). It uses no model and no API credit.
  **Question.** Could a language model have read a domain's wild-type sequence, and are the answers better on the domains
  whose wild type is in such a corpus? **Corpus and service.** The pretraining mix of the OLMo 2 models (olmo-mix-1124,
  4.58 x 10^12 tokens: web pages, papers, code, encyclopedia), searched through the public infini-gram count service
  (index `v4_olmo-mix-1124_llama`). For the Claude models it is a stand-in for public web text, since their training data
  are not published. For the OLMo 2 models it is the training data themselves; that test belongs to the open-weight arm and
  is registered with it. **Search, fixed.** Per sequence: the wild-type item and the shuffled item of each of the 108
  domains (216 sequences; the benchmark's own composition-preserving shuffles are the negative control). Windows of 16
  letters (primary) and 24 letters (stricter), one every 12 letters and one ending at the last residue. A window is counted
  as a span of token ids: the sequence is tokenised once by the service (Llama-2 tokenizer, as a line of its own), and the
  query is the tokens lying wholly inside the window, never the first or last token of the sequence, at least 2 tokens.
  The count of that span in the corpus is the result. At most 2,204 requests (2 for the whole sequence, then the windows),
  cap 2,600 with retries, one request every 4 s, about 2.5 h; the run stops at the first refusal by the service and after 5
  failed queries in a row, and resumes from its cache. Only token ids and letter strings of public sequences and of their
  shuffles are sent: no item id, no label, no name. **Calibration, done before this entry (8 well-known proteins and one
  shuffle of each, 554 answered requests).** Token-id windows of 12, 16 and 24 letters were found in 8 of 8 proteins and in
  every window (45/45, 39/39, 37/37) and in 0 of 8 shuffles (0/45, 0/39, 0/37). Windows of 8 letters matched 2 of 8 shuffles
  (5 of 46 windows), so 8 is not specific and is not used. Plain string queries found only 5 of 29 windows at 12 letters and
  5 of 24 at 24: they match at word and line starts only, and undercount about tenfold. The stretch really matched is
  shorter than the window (13-16 letters at 16, 21-24 at 24), because tokens crossing the window edge are left out. Incident,
  for the record: the first calibration ran at 2 requests per second, the service refused it (HTTP 403) after 76 requests,
  and the client of that moment kept sending 650 refused requests over about 5 minutes before it was stopped. The client now
  stops at the first refusal, never stores a refusal as a result, and runs at one request every 4 s. **Definitions.** A
  sequence is *found at w* if at least one counted window of w letters has a count above 0, and *covered at w* if all of
  them have. A window whose query failed is not a zero: a sequence with a failed window is incomplete and is asked again on
  resume; the analysis runs when all 216 are complete, or states how many are not. **Specificity gate.** The primary length
  is 16 if at most 5 of the 108 shuffled items are found at 16. Otherwise it is 24 under the same rule. If both fail, the
  counts are reported and no comparison of accuracies is made. (Designed helical domains have few distinct residues, and a
  shuffle of one could match by chance where a shuffle of a natural protein does not; the calibration had natural proteins
  only.) **Analysis.** (1) Description: the number of wild types found and covered at 16 and at 24, for all 108 domains and
  for the 100 test domains by provenance; the same for the shuffles; the distribution of the share of windows found and of
  the largest count (n, quartiles). (2) Per Claude model on arm L (the setting every later arm is compared with): pair
  accuracy on the test domains whose wild type is found minus on those where it is not, unit-weighted on the corrected
  units, interval by unit bootstrap (10,000, seed 0), decision by permuting the found/not-found labels between units of the
  same number of domains (100,000 draws, seed 0, two-sided), three tests, Holm. Run only if each group has at least 10
  units; otherwise described. (3) The same difference inside the natural domains and inside the designed domains, with
  intervals and no decision, under the same 10-unit rule. (4) The same difference for the burial rule, which has no
  training data, and for ESM-2 and ESMFold, as a description: a difference that the burial rule shows as well is about the
  domains, not about recall. (5) Arm M beside arm L, and the table found / not found against recognised / not recognised
  in arm P, per model, without tests. **Reading, fixed now.** Being found is expected to follow provenance (natural
  proteins are printed on the web, most designs are not), so a difference in (2) alone is not evidence of recall. The
  statement "accuracy is higher where the wild type is in the corpus, beyond provenance" needs, for a model: Holm p < 0.05
  in (2), an interval above 0 inside the natural domains in (3), and no such difference for the burial rule in (4).
  Anything less is reported as "not shown". **Limits.** Every count is a lower bound: a sequence printed in lower case, in
  blocks of ten, or broken by a line end inside the window is missed. The sensitivity was measured on eight famous proteins
  only, so a rarely printed sequence may be missed more often. Not found in this corpus does not mean unseen by a Claude
  model. The search asks about the wild-type sequences, not about the stability table: whether the measured labels
  themselves are in a corpus is not tested here.
* 2026-12-08 22:50, **RESULT: measurement C** (`runs/results/c1_exposure_*`, written by `cluster/corpus_analyze.sh` at
  22:32). The search ran from 18:17 to 20:44 and is complete: 216 sequences, 2,209 requests sent and 12 answers taken from
  the cache, 0 errors, no refusal (the registered estimate of 2,204 counted one request per query; the number sent also
  counts retried attempts, and stayed under the cap of 2,600). **Description.** Wild types found at 16 letters: 18 of the
  108 domains (all windows found: 9); of the 100 test domains 16 (natural 10 of 45, natural constructs 2 of 8, designs with
  a PDB entry 2 of 3, designs 2 of 44); at 24 letters 12 of 108 (test 11). Shuffles found: 0 of 108 at both lengths, so
  the gate gives 16 letters. **Registered test** (arm L, found minus not found, 14 against 83 corrected units): Fable
  +0.057 [-0.071, 0.181], Opus +0.024 [-0.154, 0.197], Sonnet +0.030 [-0.108, 0.158], Holm p 1.0 for each.
  **Descriptions.** Inside the natural domains only 9 found units exist, fewer than the 10 the rule needs, so no interval
  was computed there: condition (3) of the reading could not have been met with this count. The burial rule, which has no
  training data, is higher on the found domains, +0.066 [0.032, 0.105] (1.000 against 0.934): the domains that are found
  are easier ones. ESM-2 -0.100 [-0.286, 0.058], ESMFold -0.047 [-0.176, 0.065]; arm M +0.063 (Fable), +0.098 (Opus),
  -0.029 (Sonnet), every interval spanning 0. Of the 16 found test domains arm P recognised 9 (Fable), 6 (Opus) and 0
  (Sonnet); of the 84 not found, 17, 5 and 2. **Reading, as fixed.** "Not shown" for all three models: accuracy is not
  higher where the wild type is in this corpus. Being found goes with being recognised (Fable 56% against 20%, Opus 38%
  against 6%), and with being an easier domain for a rule that reads only the structure.
* 2026-12-08 22:50, **REGISTERED, NOT RUN: arm O, open-weight models with no outside information**
  (`src/foldrecall/openmodels.py`, `scripts/run_open_arm.py`, `src/foldrecall/openarm.py`, `scripts/analyze_open_arm.py`,
  `cluster/open_queue.sh`; tests `tests/test_openmodels.py`, `tests/test_openarm.py`). A post hoc addition, designed after
  arms M, L, P, R and T were analysed and after the result of measurement C (above) was known. No open-weight model has
  scored a test item; the only run so far is the numerics check on 32 development variants. It uses a GPU job of the
  author's, not API credit. **Questions.** (1) Do open-weight language models tell the broken variant from the tolerated
  one when their scores can be read directly, and does that grow with size? (2) For the OLMo 2 models, whose training data
  are public, does a model carry a trace of the wild-type sequences that measurement C found in its corpus, and is it more
  accurate on those domains? **Models** (`openmodels.REGISTRY`, each pinned in its manifest to the commit downloaded):
  Qwen3 0.6B, 1.7B, 4B, 8B and 14B (chat, thinking switched off), Qwen3-8B-Base, OLMo-2-1124-7B (base), OLMo-2-1124-7B-
  Instruct and OLMo-2-1124-13B-Instruct. **Read-outs.** Y: log p(Yes) - log p(No) for the next token after one question
  built from the registered prompt (its role, sequence and study-context paragraphs with the definition of "stably
  folded", then "Answer from your own knowledge and reasoning; no tools or databases are available. Is this exact
  sequence stably folded under those conditions? Answer with exactly one word: Yes or No."), in the model's chat template
  for chat models (sha256 of the unfilled text `9cfa271ed14b81e4eb9e363b22744869361253fc6ac5762ff78736a3347c711c`) and as
  plain text for base models (`adaf9f85fdfa8d853a9eed1d97c1631d9036ef99dbe6c769232c33379ddfa993`); chat models are also
  run in the plain form, for the comparison of base and instruct. S: the log-likelihood of the sequence text, written
  contiguous and with spaces. M, on the 216 wild-type and shuffled items of measurement C only: the S fields and a greedy
  continuation of the first half compared with the true second half. V: the registered main prompt answered as text by
  the chat models and read by the registered parser (Qwen3 with its model card's sampling for answers without thinking,
  OLMo with its own generation settings, replicate 1, seed 0, at most 2,048 new tokens, 8 prompts per batch). Items: the
  600 test items of arms M and L (Y, S, V). Y, S and M run in float32, one prompt per forward pass, without sampling; V in
  bfloat16. **Why float32.** Measured on Qwen3-0.6B before this entry (32 development variants, `runs/open_numerics`):
  against float32 at batch 1, bfloat16 moved a yes/no score by a median 0.08 nat (largest 0.21) when the median
  difference between two variants of one domain was 0.036 nat, and reversed 17 of 48 within-domain comparisons; float32
  at batch 8 reversed none (largest change 0.0001 nat). **Analysis** (`scripts/analyze_open_arm.py`, checked on stand-in
  scores with known answers by `cluster/open_plumbing.sh`). (1) Per model and read-out: pair accuracy (the tolerated
  variant has the higher score = 1, a tie or a missing score 0.5) on the corrected units with the registered units
  beside, unit bootstrap 10,000 seed 0, by provenance; intervals only, no test against chance (with dozens of rows some
  intervals will exclude 0.5 by chance alone). Beside them: the burial rule, ESM-2 pseudo-log-likelihood, ESMFold, Claude
  arm L and, for S, a composition rule (sum of the log frequencies of the residues, counted over all public sequences).
  (2) Registered: Qwen3-8B minus Qwen3-0.6B on the same pairs for Y (chat form), S contiguous and S spaced, sign-flip
  test, Holm over the three. (3) Descriptive: instruct minus base at the same size (Qwen3-8B, OLMo 2 7B; Y, plain form).
  (4) The sequence-awareness control, per model and read-out: the wild type against its own shuffle in each test domain,
  scored like a pair. Items whose Yes and No together hold less than 0.5 of the next-token probability are kept and
  counted, and a model and form with more than half of the 400 variants below that mass is reported with that warning.
  (5) The OLMo 2 test, with measurement C's labels (wild type found at 16 letters: 16 of the 100 test domains): (a) memory,
  per test domain the log-likelihood of the wild type minus that of its shuffle (M, contiguous); (b) accuracy, Y pair
  accuracy (chat form for the instruct models, plain for the base model). Each is found minus not found, unit-weighted on
  the corrected units, interval by unit bootstrap, p by permuting the found labels only between units of the same
  provenance and the same number of domains (100,000 draws, seed 0, two-sided), so that the difference tested is the one
  beyond provenance; Holm over the OLMo 2 models within (a) and within (b). This stratified permutation replaces
  measurement C's condition of an interval inside the natural domains, which needs 10 found natural units where the
  search found 9; the change was made knowing those counts and no open-model score. The burial rule gets the same
  stratified test as the control of (b). The Qwen3 models get the same numbers, described, untested (their training data
  are not public). **Reading, fixed now.** (2) "Accuracy grows with size" for a read-out if 8B minus 0.6B is positive with
  Holm p < 0.05 and the 8B read-out passes (4) (interval above 0.5). (5a) "The model carries a trace of these sequences
  from its training data" if the memory difference is positive with Holm p < 0.05. (5b) "Accuracy is higher where the
  wild type is in the training data, beyond provenance" if the accuracy difference is positive with Holm p < 0.05 and the
  burial rule's stratified p is not below 0.05. Anything less: not shown. **Limits.** Found at 16 letters is a lower bound
  on exposure. Y is a different question from p_fold: a yes or no at the first token, not a probability the model states.
  The open models are much smaller than the Claude models, so their results say nothing directly about Claude.
  **Cost.** No API credit. GPU job <job-1> (one RTX PRO 6000, 96 GB: the 13B and 14B models fit in float32); weights on
  the node's local disk.
* 2026-12-08 22:50, **REGISTERED, NOT RUN: arm G, the retrieval ladder on open-weight models** (`src/foldrecall/ladder.py`,
  `scripts/run_ladder_arm.py`, `scripts/analyze_ladder_arm.py`, `cluster/open_queue.sh`, `tests/test_ladder.py`). A post
  hoc addition, designed after the analyses above and after the retrieval run (`runs/retrieval_v2`), before any model has
  read a ladder prompt. It is the open-weight form of a Swiss-Prot arm and of arm W, which would need API credit for
  Claude; no Claude model is asked. **Question.** How much does outside information help a model rate a variant: related
  sequences from a database, the parent sequence among them, or being told what changed? **Design.** The Y read-out of
  arm O (chat form, float32, one prompt per forward pass) on the 400 test variants, under eight conditions that differ
  only in what comes with the sequence. none: arm O's question itself. rag@c: Swiss-Prot relatives no more than c
  identical to the query (c = 0.50, 0.90, 1.00), at most 8, best bit score first, each written on the query's positions
  with its accession, protein name, organism and percent identity. distractor@c: as many rows from the search of an
  unrelated query under the same cap, re-anchored, with their true (low) identity to this query. wildtype: the wild-type
  sequence and the substitution stated (arm W's block, its last sentence changed from "Your three answers are about ..."
  to "The question below is about ..."). Wording v1: for rag and distractor the no-tools sentence is replaced by the
  Swiss-Prot sentence of the retrieval prompt (`rag.py` v2) and the block follows as its own paragraph; for wildtype the
  block goes before the no-tools sentence; in every condition the question is the last paragraph. sha256 of the unfilled
  wordings: none `9cfa271ed14b81e4eb9e363b22744869361253fc6ac5762ff78736a3347c711c` (arm O's), rag and distractor
  `d7d55f3671b7d71728cdb6e31b95fbde197744abb9e721dcc9bbcf00bdb4c5dc`, wildtype
  `469f93a75b97132b54117323bce9db0004884ab176650cbda3cb1c9e181d25aa`. Inputs: the retrieval contexts (UniProtKB/Swiss-Prot
  release 2026_04, 576,073 entries; candidates by reciprocal-rank fusion of MMseqs2 and a 3-mer index, each re-aligned by
  one local aligner, E-value at most 1e-3; `contexts.jsonl` sha256 `c0f3fbf9b9d5071c0f813e8886eb69397c2462e1e1bdd716fbac2b37633632ff`)
  and the arm-W item file (`3568d4ae6a78313fc1d33b1ed5f6d5e3e68976491ee04acad97267e33c396914`). In the retrieval run's own
  evaluation, MMseqs2 alone ranked the parent entry first for every item that has one and the fusion for 97.5%, and the
  fusion did not beat MMseqs2 alone on recall; the fusion is used because that run fixed it, and only rows passing the
  re-alignment, the cap and the 8-row limit reach a prompt. Of the 200 test pairs, both variants have rows in 48 pairs (27
  domains) at 0.50, 78 (40) at 0.90 and 93 (47) at 1.00, all natural domains or natural constructs; 74 pairs (37 domains)
  have a parent-like row (identity at least 0.95, coverage at least 0.90) at 1.00. Models: every chat model of arm O,
  Qwen3-8B first. **Analysis** (`scripts/analyze_ladder_arm.py`, checked by `cluster/open_plumbing.sh`). Pair accuracy per
  model and condition on the corrected units (registered beside), unit bootstrap; for rag and distractor also on the
  pairs with rows at that cap. Registered, Qwen3-8B only, Holm over four: rag@c minus none on the pairs with rows at c,
  for c = 0.50, 0.90 and 1.00, and wildtype minus none on all 200 pairs (paired per pair, sign-flip test). Descriptive:
  rag minus none on all pairs; rag minus distractor and distractor minus none on the pairs with rows; rag@1.00 minus
  rag@0.90 on the pairs with a parent-like row; the other models; the profile rule (log-likelihood of the query under a
  profile counted from the rows, no model) per cap; the share of low Yes+No mass per condition; and the largest absolute
  difference between 'none' and arm O's Y of the same model (same prompt, same set-up: a reproducibility check).
  **Reading, fixed now** (Qwen3-8B, corrected units). "Relatives help" if rag@0.50 or rag@0.90 minus none is positive with
  Holm p < 0.05 and the interval of the same rag minus distractor lies above 0. "Finding the parent helps" if rag@1.00
  minus none is positive with Holm p < 0.05 and rag@1.00 minus rag@0.90 has an interval above 0 on the pairs with a
  parent-like row. "Being told what changed helps" if wildtype minus none is positive with Holm p < 0.05. Otherwise
  outside information is not shown to help this model on this read-out, which does not separate a model that cannot use
  the context from a read-out that does not reflect it. Only natural domains have relatives, so the rag comparisons are
  about natural proteins, on 27 to 47 domains. **Cost.** No API credit; 8 x 400 forward passes per model on job <job-1>.
* 2026-12-08 23:07, **RESULT: arm W, the wild type and the substitution are given** (`runs/api/armW_r1`,
  `runs/results/armW_low_*`; reserve released under DEVIATIONS 22:58). Trial (2 development items x 3 models, replicate
  0, submitted 22:59): 6 of 6 answered in the registered form, no refusal or truncation, 691-695 input and 740-1,004 output
  tokens, $0.067; every answer gave a valid p_fold (the only parser notes were contacts closer than 12 residues, dropped as
  in every arm), so the prompt was not changed. Arm (400 test variants x 3 models, submitted 23:02 under a $16.00 cap
  against an estimate of $14.11 from the trial's mean tokens, all batches ended by 23:06): 1,200 of 1,200 succeeded, no
  refusal, no truncation, usable p_fold 400 / 399 / 399 (Fable / Opus / Sonnet), median output 670 / 808 / 798 tokens,
  cost $12.28 ($6.60 / $3.80 / $1.89). Credit spent $95.77 of $100. **Registered result** (corrected units, 96; registered
  units beside, same to 0.004): pair accuracy with the wild type given, Fable 0.945 [0.911, 0.974], Opus 0.952 [0.922,
  0.978], Sonnet 0.948 [0.919, 0.974]; minus arm L of the same model on the same 200 pairs, +0.209 [0.158, 0.264], +0.342
  [0.282, 0.401], +0.303 [0.249, 0.357], every sign-flip p at the Monte Carlo floor (<=5e-6) and Holm p below 0.05; units
  where W is higher / lower: 56 / 4, 68 / 2, 70 / 3. **Reading, as fixed.** Being told what changed helps every model: most
  of the variant-only shortfall is not noticing or not recalling the change, and what the models know about the effect of
  a substitution, once it is pointed out, is enough to reach about 0.95. Arm W does not separate being told the position
  from being shown the wild type. **Descriptive, no test.** Against the rules that also see the wild type: ESM-2
  masked-marginal ratio -0.013 / -0.007 / -0.010 (intervals span 0), hydropathy change +0.09 to +0.10 (lower ends 0.04 to
  0.05), BLOSUM62 +0.15 to +0.16; against the burial rule, which needs the structure, +0.003 / +0.009 / +0.005 (intervals
  span 0); against "the variant whose wild-type residue is hydrophobic is the broken one" (0.854 [0.805, 0.901]) +0.09 to
  +0.10 (lower ends 0.04 to 0.05). The 6 to 10 pairs each model gets wrong in arm W are all pairs the burial rule gets
  right. By provenance the accuracies lie between 0.875 and 1.000 (natural 0.938-0.960, designs 0.938-0.960).

* 2026-12-09 00:00, **RESULT: arm O, open-weight models with no outside information** (`runs/open_v1`,
  `runs/results/o1_open_*`; job <job-1> on <node-1>, 22:50-23:56, no API credit). All nine models ran to the end;
  `n_missing` is 0 in every accuracy row, so nothing is reported as dropped. **Pair accuracy** (corrected units, 96):
  every model on every read-out lies between 0.402 and 0.603. The highest is Qwen3-8B on Y_chat, 0.603 [0.529, 0.676];
  next OLMo-2-7B-Instruct Y_chat 0.570 [0.500, 0.641], Qwen3-14B S_contiguous 0.570 [0.497, 0.641], Qwen3-8B-Base
  S_contiguous 0.569 [0.497, 0.643]. The lowest is Qwen3-8B S_spaced 0.402 [0.331, 0.472]. No interval reaches the references measured on the same pairs
  (burial rule 0.943, ESMFold pLDDT 0.918, ESM-2 pseudo-likelihood 0.906) or the weakest Claude set (Fable arm L 0.736).
  **Registered test (1), size.** Qwen3-8B minus Qwen3-0.6B on the same pairs: Y_chat +0.101 [0.006, 0.193], p 0.041,
  Holm 0.122; S_contiguous -0.020, p 0.689; S_spaced -0.032, p 0.390. Not shown: at this n, scale from 0.6B to 8B does
  not change what the pairs are answered with. **Descriptive (3), no test.** Instruct minus base: Qwen3-8B minus
  Qwen3-8B-Base on Y_plain +0.074 [-0.005, 0.155]; OLMo-2-7B-Instruct minus Base on Y_plain -0.029 [-0.117, 0.063].
  **Registered test (4), sequence awareness.** The share of the 100 test domains where the wild type scores above its
  own shuffle: for the yes/no read-out that produces the answers, NO model is aware (Y_chat and Y_plain means 0.413 to
  0.543, every interval covering 0.5); the sequence log-likelihood read-out is aware for Qwen3-8B-Base 0.811 [0.733,
  0.885], Qwen3-8B 0.760 [0.677, 0.844], Qwen3-14B 0.757 [0.670, 0.840], OLMo-2-13B-Instruct 0.655 [0.559, 0.745] and
  Qwen3-4B 0.609 [0.510, 0.703] (S_contiguous; S_spaced is aware for the first four, not for Qwen3-4B (0.571 [0.476,
  0.670]), and also for OLMo-2-7B-Base, 0.604 [0.510, 0.698], whose median wild-type and shuffle scores differ by 0.013 nat). So these models can tell a protein from its own shuffle when the measure is their
  likelihood, and cannot when the measure is the answer they give. **Registered test (5), exposure.** For every OLMo-2
  model and both fixed measures the difference between wild types found and not found in OLMo-mix-1124 is not shown
  (smallest Holm p 0.520, OLMo-2-7B-Instruct Y_chat; memory gaps Holm p 0.686 to 1.000), and the burial-rule control is
  itself not significant (p 0.515) at 16 found against 84 not found, so the test has little power and this is a null
  result, not evidence of no exposure effect. **Read-out health.** Yes+No probability mass below 0.5 on all 400
  variants for five model/read-out pairs: Qwen3-0.6B, 4B and 8B and OLMo-2-13B-Instruct on Y_plain, and Qwen3-1.7B on
  Y_chat (joint median 0.014 to 0.421); their accuracy rows are reported with that flag and the Y_chat/Y_plain
  accuracies of the flagged pair are not read as evidence of anything (Qwen3-8B Y_plain, 0.566, is one of them).
  **Reading.** Given the variant sequence alone, open models of 0.6B to 14B are not above chance on the registered
  pairs by any read-out, and their yes/no answers do not separate a real sequence from its own shuffle, although their
  sequence likelihood does for several. This is the open-weight counterpart of arm L (Claude, 0.63 to 0.74). It does not
  say why: the answers are not shown to depend on the model's size (test 1) or on exposure of the wild type in the
  OLMo-2 corpus (test 5, low power).

* 2026-12-09 00:02, **DEMONSTRATION (not an arm, not scored): the agent with Swiss-Prot retrieval, one live episode**
  (`runs/api/rag_demo_dev/rag_demo.jsonl`; author's approval for one run well under $1, given 8 Dec after the arm W
  result). The agent of arm T given a third tool, `retrieve_homologs` (`foldrecall.rag`, served identity cap 0.9, the
  rung of arm G; `scripts/run_agent_arm.py --retrieval`, `cluster/rag_demo.sh`), the prompt's sentence saying "three tools
  are available" and nothing else changed (`agent.agent_sentence(3)`; arm T's wording is unchanged, tested). ONE
  development item, 1R69 A49D (the broken variant already used in `demo/`), claude-opus-5-5, one episode, caps $0.50 for
  the episode and $0.60 for the file, dry run first; the tool layer was checked against the real servers before the run
  (three tools listed; a request for `max_identity` 1.0 was served at 0.9, the 98%-identical parent not served). **What
  happened**, reported as it came out and not repeated: 2 model calls, 1 tool call (`retrieve_homologs`, k 5, five rows,
  closest 50.8% identical), cost $0.0811, spend now $95.85 of $100; p_fold 0.55 for a variant measured as broken (dG
  -0.61, wild type 3.17), so on this item the answer leans the wrong way; the model says it recalled the wild type "from
  memory, not database-checked" and read the retrieved relatives as consistent with it; the answer does not parse in the
  registered form (its secondary-structure string has 62 characters for 61 residues; p_fold is valid). It is shown in
  `demo/episode_rag_broken.json` and replays offline through the real agent and both MCP servers with
  `python demo/rag_demo.py` (a one-entry retrieval table, `demo/retrieval_cache_demo.json`). One episode on a development
  item says nothing about the model and enters no table; retrieval is tested in arm G.

* 2026-12-09 01:10, **REGISTERED, NOT RUN: part 2, arm F (an open model trained to read a substitution)**. Direction,
  base model (OLMo-2, not Qwen3), the read-versus-recall question, training on matched pairs and a separate training
  environment approved by the author on 9 Dec; design in `docs/PART2_PLAN.md`. Written before any training code was run
  and before any test item is scored by a trained model. **Question.** Can an open LLM trained on measured stability to
  tell a harmful from a harmless substitution in the variant sequence alone learn to read the substitution, and does
  what it learns rest on proteins related to the test proteins?
  **Pools** (`scripts/analyze_p2_pool.py`; `results/tables/p2_pool_*`, sha256 of `p2_pool_domains.csv`
  1e2bcc9c7e449c35a6624d1cebe371db35342c7e9724719cb347c5f518df680e, of `p2_pool_related_pairs.csv`
  fc83989a4cbaaf51bf105dbc15a81beb910568ecd4f9d6ef0d19d5e13e548e34). Benchmark domains: the 108 of `items_v3` (100 test, 8
  development). P_wide: wild types that pass `data.py`'s eligibility (dG of 2 to 4.5 kcal/mol, 30 to 72 residues, one
  sequence), are not a benchmark domain and are not in a homology unit (WT_cluster) of one: 98 domains (35 natural, 63
  designed), 3,128 broken and 42,870 tolerated single substitutions under the benchmark's labelling rule. P_clean (main
  pool): P_wide minus every domain with a local-alignment E-value <= 1e-3 to any of the 108 benchmark wild types (the
  aligner and statistics of `retrieval.py`, search space 5,601 residues): 38 domains (30 natural, 8 designed), 1,724
  broken and 17,867 tolerated. The rule "identity >= 30% over >= 50% of the shorter sequence" is NOT used: on the
  composition-preserving shuffles of the 172 candidate sequences it flags 163, the E-value rule flags 0 (4 at E <= 0.01,
  14 at E <= 0.1). Checked: no P_clean domain has E <= 1e-3 to any benchmark domain (0 of 0 pairs); the 60 domains of
  P_wide that are not in P_clean are related (E <= 1e-3) to 46 of the 100 test domains (38 designed, 8 natural).
  **Training data.** Pairs = two single substitutions of one domain with the SAME new amino acid, one labelled broken
  and one tolerated by `data.singles` (both protease read-outs, as in the benchmark); the input is the variant sequence
  only, as at test. Validation domains: 8 homology units drawn from P_clean by a seeded shuffle (seed 20261209); they are
  held out of every arm and are the same for all arms. Training pairs: the remaining domains of the arm's pool, at most
  300 pairs per domain drawn uniformly without replacement (seed 20261209), reshuffled each epoch; validation pairs:
  at most 100 per validation domain, fixed. Before training the builder asserts that no training or validation sequence
  shares a 12-residue window with any benchmark wild type, shuffle or variant.
  **Model and training.** `allenai/OLMo-2-1124-7B` (arm O's `ol7b`, the registry's revision), LoRA on q, k, v, o, gate,
  up and down projections, rank 32, alpha 64, dropout 0.05; base weights bfloat16, adapters float32, gradient
  checkpointing. Input: arm O's plain-text yes/no question (`openmodels.YN_BASE_TEMPLATE`, byte for byte), score s =
  log p(Yes) - log p(No) at the answer position with arm O's token sets. Loss: -log sigmoid(s_tolerated - s_broken)
  averaged over 16 pairs per step. AdamW, learning rate 1e-4, weight decay 0, 5% linear warm-up then cosine to 10% of
  the rate, gradient clipping 1.0, at most 4 epochs, no hyper-parameter search. **Checkpoint choice:** the end of the
  epoch with the highest validation pair accuracy (ties to the earlier epoch); the whole curve is reported. **Arms**, one
  training run each, no seed replicates: F1 = P_clean, true labels (main); F0 = P_clean with the broken/tolerated labels of
  every pair swapped at random with probability 1/2 (seed 20261209), which cannot teach the substitution and shows what
  fine-tuning on these sequences does by itself (its epoch count is F1's); F3 = P_wide, true labels, same validation
  domains and the same selection rule.
  **Scoring.** After selection the adapter is merged into the float32 model and every test item is scored with arm O's
  Y_plain read-out, one prompt per forward pass, by the unchanged `openmodels` functions: the 400 test variants, and
  the 100 wild types and 100 shuffles for sequence awareness. Masking test: for each test variant, the substituted
  residue replaced by `X` (score s_p), and three other residues, at least 3 positions from it, drawn by a seeded
  generator keyed on the item id, each replaced by `X` (scores s_q1..3); D = s_p - mean(s_q). The untrained reference
  rows are arm O's `ol7b` Y_plain rows (same code and numerics, not re-run); the masking test is also run on the
  untrained `ol7b` and on F0. Development items may be used to test the code; no test item is scored by anything but
  these read-outs. Statistics as in arm O: corrected units (96) with registered units (100) beside, unit bootstrap
  10,000 seed 0, sign-flip (Monte Carlo 200,000, floor <= 5e-6), two-sided.
  **Registered tests.** (1) F1 minus untrained `ol7b`, pair accuracy, paired over the 200 pairs; (2) F1 minus F0; (3) F3
  minus F1 on the related pairs (pairs of the 46 test domains related to a P_wide-only domain, definition above);
  Holm over (1) to (3). (4) Masking, F1: the mean over units of [mean D of broken variants - mean D of tolerated
  variants] against 0 (sign-flip over units); F0 and `ol7b` the same, descriptive. Descriptive, no test: F3 minus F1 on
  the other pairs; wild type above its shuffle (sequence awareness); the validation curves; accuracy by provenance and
  by the E-value of the test domain to the nearest training domain; the references on the same pairs.
  **Reading rules, fixed now.** "Training teaches reading the substitution" iff (1) and (2) have Holm p < 0.05 with a
  positive difference AND (4) is positive for F1 with p < 0.05. "The trained model is helped by relatives of the test
  proteins" iff (3) is positive with Holm p < 0.05; otherwise not shown. If (1) holds and (2) does not, what was
  learned is not the substitution (the permuted-label arm reaches the same). If F1's validation accuracy never exceeds
  0.55, the arm is reported as not having learned, with its curve, and its test score is still computed once. A
  difference between arms of less than the width of the unit interval is not read as a difference.
  **Limits stated now.** One run per arm (no run-to-run noise estimate); a small pool (38 domains, mostly natural);
  relatedness that no alignment can see is not excluded; the masking token `X` is not an amino acid the model saw
  paired with a stability label; P_clean has 8 designed domains against 50 designed test domains. **Cost.** No API
  credit; about one GPU day on job <job-1> (ends 10 Dec 17:40). **Not registered here:** the masking test on Claude (it
  needs a corrected cost estimate and the author's approval of it), reinforcement learning, other model sizes, ranking
  all substitutions of a test domain.

* 2026-12-09 00:50 (real clock; the two entries above are stamped later than this, see DEVIATIONS 00:52), **RESULT: arm
  G, the retrieval ladder on open-weight models** (`runs/ladder_v1`, `runs/results/g1_ladder_*`, the printed output in
  `runs/results/g1_ladder_stdout.txt`; job <job-1> on <node-1>, ladders ended 00:43, analysis 00:44, no API credit).
  Seven chat models x eight conditions x 400 test variants: every file holds 400 of 400, none absent. **Read-out
  health.** 'none' reproduces arm O's Y_chat of the same model on all 400 variants for all seven models (largest
  absolute difference 0.0), so the set-up is the one arm O ran. Yes+No mass below 0.5 on more than half of the variants
  only for Qwen3-1.7B, in seven of its eight conditions (share 0.718 to 1.000, joint median 0.025 to 0.074); not in
  `wildtype` (joint median 0.968). Its rows are reported with that flag and not read. **Registered tests** (Qwen3-8B,
  corrected units, Holm over four; paired per pair, sign-flip): rag@0.50 minus none, -0.106 [-0.308, 0.087], Holm p
  1.000 (48 pairs, 26 units); rag@0.90 minus none, -0.070 [-0.211, 0.070], Holm 1.000 (78, 38); rag@1.00 minus none,
  -0.163 [-0.315, -0.011], p 0.058, Holm 0.230 (93, 45); wildtype minus none, -0.008 [-0.104, 0.091], Holm 1.000 (200,
  96). Registered units beside: the same signs, smallest Holm p 0.175. Qwen3-8B on all 200 pairs: none 0.603 [0.529,
  0.676], rag@0.90 0.643 [0.573, 0.714], wildtype 0.595 [0.526, 0.663]. **Reading, as fixed.** "Relatives help": not
  shown. "Finding the parent helps": not shown. "Being told what changed helps": not shown. Outside information is not
  shown to help Qwen3-8B on this read-out, which (as registered) does not separate a model that cannot use the context
  from a read-out that does not reflect it. **Descriptive, no test, other models** (corrected units, all 200 pairs,
  wildtype minus none): Qwen3-14B +0.200 [0.109, 0.292] (0.712 against 0.511), OLMo-2-7B-Instruct +0.109 [0.021, 0.198]
  (0.680 against 0.570), Qwen3-1.7B +0.083 [-0.016, 0.182] (flagged read-out), Qwen3-0.6B +0.027 [-0.075, 0.127],
  OLMo-2-13B-Instruct +0.023 [-0.082, 0.129], Qwen3-4B -0.096 [-0.196, 0.005]. So being handed the wild type and the
  substitution is followed by Qwen3-14B and OLMo-2-7B-Instruct and not by the other models (not by OLMo-2-13B-Instruct,
  so not by size alone); no registered claim rests on this, and Claude's 0.95 (arm W) is not approached. rag@1.00 minus rag@0.90 on the 74 pairs
  (36 units) with a parent-like row: OLMo-2-7B-Instruct +0.236 [0.097, 0.375] (0.681 against 0.444), Qwen3-8B -0.118
  [-0.257, 0.014], the other five spanning 0. For Qwen3-8B the unrelated rows lower the accuracy as much as the related
  ones (distractor@1.00 minus none -0.163 [-0.285, -0.044]; rag@1.00 minus distractor@1.00 0.000 [-0.144, 0.144]), so
  its fall at cap 1.00 is not a retrieval effect. The profile rule (no model) reaches 0.601 [0.507, 0.691] at cap 0.90
  and 0.574 [0.480, 0.663] at cap 1.00 on the pairs that have rows, and 0.500 at cap 0.50. **The verbal read-out (V) of
  arm O, which the queue runs next on the same job, is not part of this entry.**

* 2026-12-09 00:56, **RUN STARTED: part 2, arms F1, F0, F3 as registered above** (`cluster/p2_queue.sh`, job <job-1> on
  <node-1>, beside the verbal stage of arm O's queue, which uses about 20 GB of the 96). Code frozen in
  `$CODE/fold_recall_d007`, copied from the working copy at 00:55 and not touched afterwards: sha256 (first 16)
  `scripts/train_p2.py` 40d1eb5601ccf6ed, `scripts/score_p2.py` a61c07cb8a56e74d, `src/foldrecall/finetune.py`
  34ce581c2264c004, `src/foldrecall/part2.py` 235984a8b9d93764, `src/foldrecall/openmodels.py` 2778f62901e054642c;
  environment `venv-train` (torch 2.14.1+cu130, transformers 5.27.0, peft 0.22.0), the OLMo-2-7B commit of arm O,
  7df9a82518afdecae4e8c026b27adccc8c1f0032. Before it, on development items and the pair files only (no test item was
  scored by any trained model): the 34 tests of part 2 pass; a 2-step run of F1 (32 pairs); an overfitting check
  (16 pairs repeated, loss 0.675 at step 3 and 0.000 at step 12, train accuracy 1.00 from step 9: gradients reach the
  adapters); a scoring
  smoke test (12 development items and 12 masked development variants, float32 merge, finite scores, no read-out
  problem). Two changes were made between the first of those runs and this one, neither of which touches a registered
  quantity: torch is now seeded with 20261209 before the adapters are created (it was not), and the training and
  validation loops log through `loss.item()` and `activation_checkpointing_enable` (a rename in transformers 5). The
  queue was started once at 00:54 and stopped within two minutes, with nothing saved, to add a log file per step
  (`runs/p2/logs/`); the stopped log is `runs/p2/queue_aborted_0054.log`. Steps, in order: F1 train, F1 score (epoch
  chosen by validation accuracy), the untrained model on the masked variants, F0 train (F1's epoch) and score, F3 train
  and score. A step that fails stops the queue. Analysis (`scripts/analyze_part2.py`) is run after all three are scored.

* 2026-12-09 04:01, **EXPLORATORY ADDITION to part 2, made after F1 and F0 had been scored and before F3 finished** (a
  partial run of `scripts/analyze_part2.py`; F1 and F0 trained 00:55-02:17 and 02:27-03:49, scored 02:17-02:27 and
  03:49-03:55; F3 is training). Seeing F1's accuracy in that partial run, I added one reference rule and one table to the
  analysis; nothing registered changed (tests T1 to T4, their units, Holm family and reading rules are as written above,
  and the added rows are descriptive: no test, no p-value, not in any reading rule). **The rule**: the sum of the
  Kyte-Doolittle hydropathy of the residues of the variant sequence, higher = tolerated. The two variants of a pair carry
  the same new residue, so this decides exactly as the wild-type-informed "hydropathy change" rule of the registered
  references (the one that lost the more hydrophobic wild-type residue scores lower), but it is computed from the variant
  sequence alone, which is all the trained model sees. **Partial numbers** (corrected units, 96; the final RESULT entry
  will repeat them with F3): F1 0.795 [0.740, 0.847], F0 0.480 [0.410, 0.550], untrained OLMo-2-7B 0.558 [0.489,
  0.626], the variant-only hydropathy rule 0.852 [0.799, 0.898] (5 tied pairs); F1 minus F0 +0.315 [0.240, 0.388], F1 minus
  untrained +0.237 [0.143, 0.328], F1 minus the rule -0.056 [-0.115, 0.000]. On the 195 pairs that F1 and the rule both
  decide they reach the same outcome in 81.5% (F0 50.8%, untrained 53.3%). Masking (registered T4), F1: mean over units
  of D(broken) minus D(tolerated) +0.73 [-0.93, 2.39], sign-flip p 0.40 (48 of 96 units positive), so T4 is not shown.
  **Reading, so far:** training on matched pairs raised the pair accuracy far above the untrained model and above its
  label-permuted control, and what it learned is as good as, and closely agrees with, a rule that only counts how
  hydrophobic the variant is; the registered causal test does not show that it reads the substituted residue. A
  composition cue and "reads the substitution" are not separated by T1 and T2; whether F1 rests on composition is a
  further measurement (scoring F1 on residue-shuffled variants) that is NOT registered or run here.

* 2026-12-09 06:48, **RESULT: part 2, arm F (an open model trained to read a substitution)** (`runs/p2`,
  `runs/results/p2_arm_f_*`, printed output `p2_arm_f_stdout.txt`; job <job-1>, <node-1>, no API credit; queue
  00:55-06:44). One training run per arm, all four epochs, checkpoint chosen as registered. **Training** (validation
  pair accuracy on the 8 held-out domains, 628 pairs, bfloat16; epoch 0 = untrained 0.516): F1 0.734, 0.737, 0.744, 0.747
  (selected epoch 4, 5,212 pairs, 82 minutes); F0 0.579, 0.409, 0.366, 0.451 (epoch 4 as F1's; its training loss stayed at
  0.69, as expected for random labels); F3 0.779, 0.785, 0.806, 0.812 (selected epoch 4, 10,142 pairs, 162 minutes). F1
  exceeded the 0.55 floor, so it is not reported as not having learned. F1 and F3 fit their training pairs completely by
  epoch 2 to 3 (train accuracy 1.00). **Pair accuracy on the 200 test pairs** (corrected units, 96; registered units
  beside, within 0.01): untrained OLMo-2-7B 0.558 [0.489, 0.626]; F1 0.795 [0.740, 0.847]; F0 0.480 [0.410, 0.550]; F3 0.815
  [0.753, 0.872]; n_missing 0 everywhere. By provenance (natural / design): F1 0.756 / 0.818, F0 0.420 / 0.534, F3 0.727 /
  0.886. Yes+No mass below 0.5 on 91 (F1) and 55 (F3) of the 400 variants, none flagged (limit 200). **Registered tests**
  (Holm over T1 to T3, corrected units; registered units give the same readings): T1, F1 minus untrained, +0.237 [0.143,
  0.328], Holm p 3e-5 (53 units higher, 17 lower); T2, F1 minus F0, +0.315 [0.240, 0.388], Holm p 1.5e-5 (59 higher, 7
  lower); T3, F3 minus F1 on the 92 related pairs (46 domains, 45 units), +0.078 [0.000, 0.156], p 0.092, Holm 0.092 (10
  higher, 3 lower). T4, masking, F1: mean over 96 units of D(broken) minus D(tolerated) +0.728 [-0.931, 2.386], sign-flip
  p 0.399 (48 units positive, 48 negative); mean D 1.62 for broken and 0.89 for tolerated variants. **Reading, as fixed.**
  "Training teaches reading the substitution": NOT shown, because T4 does not hold (T1 and T2 do). "What was learned is not
  the substitution (permuted-label arm reaches the same)": no, T2 holds. "The trained model is helped by relatives of the
  test proteins": NOT shown, T3 does not hold. **Descriptive, no test.** F3 minus F1 on the 108 other pairs -0.031
  [-0.103, 0.036] and on all 200 pairs +0.020 [-0.032, 0.072]; the gain on related pairs minus the gain on the others
  (the interval fixed at the 01:45 clarification) is +0.109 [0.007, 0.212], which excludes 0, but the rule needs T3 first.
  Accuracy by the E-value of the test domain to the nearest domain the arm trained on: F3, E at most 1e-3 (90 pairs, 44
  units) 0.886 [0.818, 0.955], E between 1e-3 and 0.1 (22 pairs) 0.636, E above 0.1 (88 pairs, 41 units) 0.787 [0.683, 0.878];
  F1, E above 0.1 (188 pairs) 0.809 [0.754, 0.861]. Sequence awareness (wild type above its own shuffle, 100 domains):
  untrained 0.533 [0.434, 0.630], F1 0.575 [0.476, 0.674], F0 0.519, F3 0.691 [0.597, 0.781] (aware by the registered
  rule; its pool holds relatives of 46 test domains). The masking effect of F0 and of the untrained model is 0.010 and
  0.003 (no change in score); F3's is +0.808 [-1.104, 2.737]. **Exploratory, added after F1 and F0 were scored (entry 04:01
  above):** a rule that sums the Kyte-Doolittle hydropathy of the variant sequence alone, which decides like the
  wild-type-informed hydropathy-change rule, reaches 0.852 [0.799, 0.898] on the same pairs (5 ties); F1 minus the rule
  -0.056 [-0.115, 0.000], F3 minus the rule -0.037 [-0.102, 0.029]; F1 and F3 reach the same outcome as the rule on 81.5%
  and 81.0% of the 195 pairs both decide, F0 on 50.8% and the untrained model on 53.3%. **Reading.** Training an open model
  on matched pairs of measured stability, with the variant sequence as the only input, lifts it from chance to 0.80 on
  held-out proteins, and the control with scrambled labels does not move, so it is what the pairs teach and not what the
  sequences do by themselves. What is learned is not shown to be a reading of the substituted residue: the registered
  masking test is null, and a rule that only counts hydrophobic content in the variant does at least as well as the model
  and nearly always agrees with it, so the likeliest content is a composition cue. Relatives of the test proteins in the
  training pool are not shown to help (T3 p 0.09); the descriptive contrast and the E-value bins point the same way and are
  not a test. **Limits, as stated in advance and found.** One run per arm, no run-to-run noise estimate; 22 training
  domains for F1 (20 natural, 2 designed) against 59 for F3; F1 and F3 memorise their training pairs; the masking token
  is not a residue the model saw labelled and the masking effect has a wide interval (the test has little power against
  an effect of this size); the composition account has not been tested by a model measurement (residue-shuffled variants),
  which is neither registered nor run.

* 2026-12-09 07:55, **RESULT: arm O, the generated-answer read-out (V)** (`runs/open_v1/*_V.jsonl`; analysis re-run on
  all of arm O at 07:52, `runs/results/o1_open_*`, printed output `o1_open_stdout_with_V.txt`; the verbal stage of the
  queue ran 00:43-07:51 on job <job-1>, beside part 2 until 06:44; no API credit). The seven chat models each wrote an
  answer to the registered question for the 600 test items, decoded as registered (Qwen3 with its card's sampling, OLMo-2 with
  its generation config, one draw per item, 2,048 new tokens at most), and the registered parser read p_fold. Records
  answered / truncated / with a usable p_fold: Qwen3-8B 570 / 30 / 570, Qwen3-14B 525 / 75 / 525, Qwen3-4B 255 / 345 /
  255, Qwen3-1.7B 152 / 448 / 152, Qwen3-0.6B 506 / 94 / 503, OLMo-2-7B-Instruct 600 / 0 / 600, OLMo-2-13B-Instruct 579 / 21 /
  565 (the registered format was clean in 0 to 62 of 600 per model). Truncation at 2,048 tokens is the thinking
  models running out of room (median output 2,048 tokens for Qwen3-1.7B and 4B); a truncated or unparsed answer is missing and
  scores 0.5 in its pair, as registered, so for those two models most of the read-out is missing. **Pair accuracy**
  (corrected units, 96; n_missing / ties of the 200 pairs): Qwen3-8B 0.533 [0.478, 0.588] (16 / 52), Qwen3-14B 0.495
  [0.487, 0.500] (45 / 153), Qwen3-4B 0.490 [0.474, 0.503] (136 / 54), Qwen3-1.7B 0.500 (179 / 21), Qwen3-0.6B 0.500 (60 /
  140), OLMo-2-7B-Instruct 0.491 [0.469, 0.513] (0 / 186), OLMo-2-13B-Instruct 0.497 [0.469, 0.523] (20 / 153). **Reading.**
  What the open models write as an answer carries no information about which variant is harmful, unlike Claude's written
  answers in arm L (0.61 to 0.74); in most pairs the two answers are equal or missing, so these intervals are narrow
  because the read-out barely varies, not because it is precise. Nothing registered used this read-out, and the
  other arm O read-outs and tests are unchanged by the re-run (same numbers as the 00:00 entry).

* 2026-12-09 09:42, **REGISTERED, NOT RUN: part 2, composition control (F1, F0, F3 and the untrained model scored on
  residue-shuffled test variants)**. A follow-up that the 06:48 RESULT entry named and left unregistered; the author
  asked for it at about 09:35 ("run what you said, 1 and 2"). Written before the shuffled items exist and before any
  model has scored one. **Disclosure.** It is registered after F1's accuracy (0.795), the masking result and the
  variant-only hydropathy rule (0.852) were known, so the rule below could be tuned to them. The margin of 0.10 was chosen
  knowing that F1's unit interval is about 0.055 wide on each side; it is a stated choice, not a derived one.
  **Question.** Does F1's accuracy on the 200 test pairs survive when the order of the residues is destroyed and only
  the composition is kept? The exploratory hydropathy-sum rule uses composition only and reaches 0.852; a shuffle
  changes none of its values, so it is the reference that cannot move.
  **Items.** For each of the 400 test variants, three residue shuffles ("-s1" to "-s3"): a permutation of the whole
  variant sequence drawn from a generator keyed on seed 20261209 and the item id, accepted if it differs from the
  variant at 50% or more of the positions (the rule of `data.shuffled`, which made arm O's wild-type shuffles) and
  from the shuffles already drawn for that variant. 1,200 sequences of the 20 residues; composition, length and
  therefore the hydropathy sum equal the variant's (asserted by the builder). Builder
  `scripts/build_p2_shuffle_items.py` writes `items_shuf_public.csv` (item_id, seq, length: the only file a scorer reads)
  and `items_shuf_private.csv` (shuf_id, base_item_id, which, domain, unit, kind, pair: for the analysis only).
  **Scoring.** F1, F0 and F3 at the checkpoints already chosen (the adapters of the 06:48 result, their sha256 are in
  the score manifests) and the untrained `ol7b`, with `scripts/score_p2.py --shuffled-items`, which runs arm O's
  Y_plain read-out unchanged: float32 after the merge, one prompt per forward pass, s = log p(Yes) - log p(No). The code
  is frozen as a new copy (d008) before the run; d007 is not touched. No API credit; about 30 minutes of GPU on job
  <job-1> (4 models x 1,200 sequences).
  **Quantities (F1 primary; F0, F3 and the untrained model descriptive).** The score of a variant on shuffles is the
  mean of its three shuffle scores (missing if one is missing); a pair scores 1 / 0.5 / 0 as everywhere. A_real = the
  model's accuracy on the real variants (F1 0.795, same pairs); A_shuf = its accuracy on the pairs of shuffle scores;
  corrected units (96) decide, registered units (100) beside; delta = A_shuf - A_real, paired over the 200 pairs, with a
  unit-bootstrap interval (10,000 draws, seed 0). Beside them, descriptive: the accuracy of each single shuffle (s1, s2,
  s3), the share of pairs whose outcome on the shuffles equals the outcome on the real variants, the agreement of the
  shuffle outcomes with the hydropathy-sum rule on the pairs both decide, and accuracy by provenance. No p-value and no
  Holm family: the reading is by intervals, as for the 01:45 contrast.
  **Reading rule, fixed now (F1, corrected units).** "Above chance on shuffles" = the lower end of A_shuf's interval is
  above 0.5. *Composition suffices*: above chance on shuffles AND the lower end of delta's interval is at or above
  -0.10. *Order is needed* (the accuracy does not survive the shuffle): the lower end of A_shuf's interval is at or below
  0.5 AND the upper end of delta's interval is below 0. *Part of it*: above chance on shuffles AND the upper end of
  delta's interval is below 0 AND not "composition suffices". Anything else: *not decided*. The four are mutually
  exclusive. What each says: "composition suffices" = F1's accuracy on this benchmark does not need the order of the
  residues, and, since the hydropathy-sum rule is level with it and cannot move, F1 is not shown to do more than a
  composition reader (that is not "F1 uses hydropathy": any composition feature gives the same). "Order is needed" =
  the accuracy is lost when the order is destroyed; it is NOT shown that the order matters at the substituted residue
  (the masking test T4 stays null) and it cannot be told apart from F1 failing on an unnatural input (below). The
  untrained model, F0 and F3 get no verdict; their rows are read beside F1's.
  **Limits stated now.** One run per arm, no run-to-run noise estimate. A shuffled sequence is not a protein: a drop in
  accuracy can come from the model not coping with unnatural input, not only from needing the order (F1 puts a wild
  type above its own shuffle for 0.575 of the 100 domains [0.476, 0.674], so it tells them apart only weakly, which
  argues against a strong effect of this kind but does not exclude it). The two variants of a pair share the domain
  and the new residue, so their composition differs only by the two wild-type residues that were replaced: composition
  and "which wild-type residue was lost" are the same information, and this test cannot separate them. Averaging three
  shuffles lowers the noise of a composition reader's score, so A_shuf of such a reader may be a little above its
  single-sequence accuracy; the single-shuffle accuracies are reported for that reason. The margin of 0.10 is about
  twice the half-width of F1's interval. **Not registered here:** the shuffle test on arm O's other read-outs,
  training on shuffled inputs, a local (window) shuffle that keeps the neighbourhood of the substituted residue.

* 2026-12-09 09:57, **REGISTERED, NOT RUN: the masking test on Claude (Sonnet 5.5, 96 matched pairs, 768 masked
  prompts)**. The causal test that part 2 ran on OLMo (T4), run once on a Claude model; the author asked for it ("run what
  you said, 1 and 2", 9 Dec, about 09:35) after the cost named in my proposal, about $3.8 of the about $4.15 of credit
  left (spent: $95.85 by the ledger of 8 Dec; the API folder's ledger shows $89.14, the rest being arm T, the live smoke
  tests and the retrieval demo, which were not written to a response file). Written before any masked prompt is sent.
  **Question.** Does the probability that Sonnet 5.5 gives for "this sequence folds" depend on the residue that was
  substituted, as opposed to depending only on the sequence as a whole? If it reads the substitution, hiding that residue
  should raise its probability for a harmful variant more than for a harmless one.
  **Items.** One test pair from each of the 96 corrected units, drawn by a generator keyed on the unit
  (`part2.claude_mask_pairs`, seed 20261209, no outcome was looked at); both of its variants, each in four masked forms
  that are exactly part 2's masked items (`runs/p2/claude_mask/`, from `scripts/build_claude_mask_items.py`): the
  substituted residue replaced by X (p) and three other residues at least 3 positions away, each replaced by X (q1 to q3).
  96 x 2 x 4 = 768 prompts. **Prompt and settings:** the registered prompt (`prompts.py`, version v1) with the masked
  sequence, byte for byte as in arms M and L; it does not mention X. `claude-sonnet-5-5`, Batch API, effort LOW,
  max_tokens 16000, one answer per prompt (replicate 1), the settings of arm L. Effort low and not high, because arm M's
  measured mean for Sonnet is $0.00566 per request (768 requests: $4.35, above the credit) and arm L's is $0.00469 ($3.60).
  A new flag of `scripts/llm_run.py`, `--allow-mask`, lets the item reader accept the letter X and nothing else; the
  defaults are unchanged. Code frozen as d009 before the run.
  **Statistic (one registered test, no family).** D = p_fold(p) minus the mean of p_fold(q1..q3) per variant;
  the mean over corrected units of [mean D of the broken variants minus mean D of the tolerated ones], with the
  unit-bootstrap interval (10,000 draws, seed 0) and the two-sided sign-flip test against 0 (Monte Carlo 200,000), by
  `part2.masking_test` as for OLMo; registered units (100) beside. A positive value means that hiding the substituted
  residue raises the harmful variants' p_fold more than the harmless ones', as reading the substitution predicts.
  An answer that is truncated, refused or has no valid p_fold is missing, its variant has no D, a unit without both
  classes is left out and counted; nothing is asked again to fill a gap.
  **Reading rule, fixed now.** "Sonnet's stated probability responds to the substituted residue" iff the corrected-units
  difference is positive with p < 0.05. Otherwise it is "not shown", and the interval says what is not excluded:
  the unmasked answers of arm L to these 96 pairs give a gap in p_fold of 0.028 between tolerated and broken (arm M:
  0.037; sd of the pair gap 0.077 in arm L), which is the size of the contrast a model would show if the whole of its broken-versus-
  tolerated difference came from the substituted residue; if the upper end of the interval is below 0.028, that full
  explanation is excluded, and if it is at or above 0.028 the test cannot exclude it. Calibration of the noise (not of any
  masked answer): the standard deviation of one Sonnet answer between two replicates of the same prompt is 0.040
  (arms M and R, 334 items); with that alone the standard error of the contrast over 96 units is about 0.007 and a
  contrast of 0.019 would be detected with 80% power. That is a lower bound on the noise: the three control residues
  differ from one answer to the next, which adds variance that is not counted here.
  **Order of work and cost.** (1) A trial on development items only: 16 masked prompts (4 development variants), cap
  $0.10, to check that the answers parse and to measure tokens. (2) The 768 prompts under a cap of $3.95, against an
  estimate of 560 input and 900 output tokens per request (batch price $1 and $5 per MTok: $0.00506 per request, $3.89 in
  all, 7% above arm L's measured mean). The batch is paid on the tokens used, so the spend can differ from the estimate;
  what was spent is reported from the collected usage. Credit left afterwards: about $0.4. All spending ends 10 Dec 2026
  18:00 (G3). If the batch cannot complete for lack of credit, what was answered is analysed as it stands, the missing
  variants are reported, and nothing is resubmitted.
  **Limits stated now.** One answer per prompt and one model; a null cannot tell "does not read the substitution" from
  "reads it but the answers are too noisy" beyond what the interval says; the letter X is not an amino acid and the
  prompt does not explain it (the same for the substituted and the control prompts, so it cancels in D, but a model
  that treats X as a flaw in the sequence may answer in an unusual way); effort low, not the registered main
  effort; 96 pairs, one per unit, are half of the 200 test pairs; Claude was not given the wild type here. **Not
  registered:** Fable or Opus, effort high, a positive control (a model that is told which residue changed is arm W, not
  this test), more control positions.

* 2026-12-09 10:01, **RESULT: part 2, composition control** (run of the 09:42 registration; `runs/p2/shuf/`,
  `runs/p2/<arm>/scores/Yshuf_*.jsonl`, `runs/results/p2_comp_*`, copied to `results/tables/p2_comp_*`, printed output
  `p2_comp_stdout.txt`; job <job-1>, <node-1>, no API credit; queue 09:48-09:55, code d008, sha256 prefixes
  score_p2.py 0a3d692e, build_p2_shuffle_items.py ae719dae, analyze_part2.py 4d52baa9, finetune.py 2618d5b1, part2.py b85754ee;
  items_shuf_public.csv 122c7492, items_shuf_private.csv 8d765e7d). 1,200 shuffled sequences (3 for each of the 400 test
  variants), each a permutation of its variant (asserted); scored by F1, F0, F3 at their chosen epoch (4) and by the
  untrained model, 0 missing. The builder and the scorer were first run on 32 development variants and 6 scored
  sequences (wiring only). **Accuracy on the pairs of shuffled variants** (the mean of the three shuffle scores of a
  variant; corrected units, 96; registered units within 0.005) against the accuracy on the real variants: F1 0.746
  [0.693, 0.797] against 0.795, change -0.049 [-0.109, +0.010] (12 units higher, 23 lower; registered units 0.745,
  -0.055 [-0.120, +0.010]); F0 0.527 [0.449, 0.602] against 0.480, change +0.047 [-0.052, +0.146]; F3 0.714 [0.656, 0.771]
  against 0.815, change -0.102 [-0.180, -0.023]; untrained 0.476 [0.405, 0.547] against 0.558, change -0.082 [-0.172,
  +0.005]. The hydropathy-sum rule is unchanged by a shuffle (checked: every shuffle has its variant's sum): 0.854
  [0.805, 0.901], 6 ties (the exact sum, see the DEVIATIONS entry of the same time). **Registered reading of F1:**
  above chance on shuffles (lower end 0.693 > 0.5), the lower end of the change (-0.109) is 0.009 below the margin of
  -0.10 and its upper end (+0.010) is not below 0: **"not decided"**, on corrected and on registered units. Neither
  "composition suffices" (by 0.009) nor "part of it" nor "order is needed" is shown. **Descriptive.** Single shuffles
  (all 200 pairs, corrected units): F1 0.593 [0.523, 0.661], 0.658 [0.594, 0.720], 0.671 [0.601, 0.740]; F3 0.602,
  0.616, 0.661; F0 0.484, 0.447, 0.546; untrained 0.570, 0.424, 0.538. The same outcome on the shuffled and the real
  pairs for F1 in 74.5% of the 200 pairs (F3 67.0%, F0 52.0%, untrained 51.0%); the shuffled outcome agrees with the
  hydropathy-sum rule in 78.9% of the 194 pairs both decide (real variants 82.0%; F3 72.2% against 80.9%; F0 53.1%;
  untrained 46.4%). F1 on shuffles by provenance (corrected units): natural 0.676 [0.585, 0.767] (real 0.756), designed
  0.807 [0.739, 0.875] (real 0.818). **Reading.** Destroying the order of the residues leaves F1 well above chance
  (0.75 where F0 and the untrained model sit at 0.48 to 0.53), so most of what it learned does not depend on order; the
  registered rule does not call that "composition suffices" because the lower end of the interval falls 0.009 short of
  the margin that was fixed in advance, and the point estimate of the fall (0.05) is not shown to be nothing. The
  caveat that was registered applies in full: a single shuffled sequence scores 0.59 to 0.67, lower than the mean of
  three (0.746), and a model that read only the composition would give the same score to every shuffle of a variant,
  so F1's score depends on order too, as noise that averaging removes, while the part of it that decides the pair is
  largely composition. F3 loses more (-0.102, an interval that excludes 0) and keeps 0.71. This does not show that F1
  uses hydropathy specifically (any composition feature gives the same), nor that it cannot read the substitution: the
  masking test (T4) is null and this one is not decided, and neither measures how much of F1 is composition. **Limits
  as registered and found.** One run per arm; a shuffled sequence is not a protein; the margin of 0.10 was set knowing
  F1's interval and the rule's verdict is sensitive to it (at a margin of 0.11 the verdict would have been "composition
  suffices"; that is not a result, the registered margin decides); the interval of the change is wide.

* 2026-12-09 10:02, **RUN STARTED: the masking test on Claude, as registered at 09:57.** Code frozen as d009 (sha256
  prefixes: llm_run.py 164f3d60, build_claude_mask_items.py 6ea576ed, analyze_claude_mask.py f81aa1e8, part2.py fa3b4744,
  prompts.py 3155c54a, llm.py c8439e7a; the 103 tests of test_llm, test_part2 and test_retrieval pass on the cluster, ruff
  clean). **Trial** on development items only (16 masked prompts of 4 variants of 2B88, effort low, max_tokens 16000, run
  `armMask_trial`, batch msgbatch_014wYrACgunHBoNNpp5o5PE7, submitted 09:58, ended 09:59): 16 of 16 answered, none
  truncated or refused, a valid p_fold in 16 of 16 (p_fold 0.40 to 0.72); mean 536 input and 890 output tokens, $0.00494
  per request, $0.079 in all (estimate $0.08); the manifest's prompt hash, prompt version, effort and max_tokens equal arm
  L's. **Batch** `armMask_r1`: 768 prompts (`runs/p2/claude_mask/items_cmask_public.csv`, 96 pairs, 192 variants), the
  estimate $3.89 (560 in, 900 out) is under the cap of $3.95; the trial's measured cost would give $3.80; batch
  msgbatch_01DdbmTkXFVGDT3v9chPZX7B submitted 10:00:51. Credit before the batch: about $4.07 by the ledger of this
  project. Nothing else was changed from the registration.

* 2026-12-09 10:05, **RESULT: the masking test on Claude (Sonnet 5.5)** (run `armMask_r1`, batch
  msgbatch_01DdbmTkXFVGDT3v9chPZX7B, ended before 10:05; `runs/results/p2_claude_mask_*`, copied to
  `results/tables/p2_claude_mask_*`, printed output `p2_claude_mask_stdout.txt`; the raw answers stay in `runs/api/armMask_r1`,
  not copied). As registered at 09:57, nothing changed. **Answers:** 768 of 768 answered, 0 truncated, 0 refused, a valid
  p_fold in 768, mean 839 output tokens; **cost $3.63** ($0.00473 per request; estimate $3.89, the trial's rate would have
  given $3.80). Spend of the project by its ledger: $95.85 before, $0.08 trial, $3.63 batch, $99.56 in all, **about $0.44
  of the credit is left**. **Registered test:** the mean over the 96 corrected units of [mean D of the broken variants
  minus mean D of the tolerated ones] is **-0.0025 [-0.0226, +0.0172], two-sided sign-flip p 0.80** (50 units positive,
  45 negative; no variant without D; registered units: -0.0025 [-0.0224, +0.0170], p 0.80). Mean D: broken +0.012,
  tolerated +0.015, on the scale of p_fold. **Reading, as fixed:** Sonnet's stated probability is NOT shown to respond to
  the substituted residue. The upper end of the interval (+0.017) is below the 0.028 that the unmasked answers of arm L
  give as the gap between tolerated and broken variants on these pairs, so the explanation that the whole of that gap comes
  from the substituted residue is excluded by this test (registered rule). **Descriptive.** Mean p_fold by what was hidden:
  broken variants 0.554 (substituted residue hidden) against 0.549, 0.533, 0.542 (three other residues); tolerated
  0.571 against 0.563, 0.540, 0.566. The unmasked answers of arm L to the same 192 variants average 0.586 (broken) and
  0.613 (tolerated): hiding any residue lowers p_fold by 0.03 to 0.07, and the tolerated-minus-broken gap goes from 0.028
  unmasked to 0.017 with the substituted residue hidden and 0.015 with another residue hidden, so most of the gap stays
  when the changed residue is hidden. The standard error of the contrast (about 0.010) is above the 0.007 that was
  calculated from replicate noise alone, as the registration said it would be. **Reading.** The one causal test run on a
  Claude model gives the same answer as the one run on the trained OLMo model: neither shows that the stated probability
  depends on the substituted residue; what separates harmful from harmless variants in Sonnet's answers survives hiding
  that residue. This does not say that Sonnet cannot read a substitution (arm W shows it uses the change once it is
  told which residue changed); it says that, given the variant alone, the difference it reports is not carried by that
  residue. **Limits as registered.** One answer per prompt, one model, effort low, 96 of the 200 pairs, the letter X
  not explained in the prompt; the test excludes a contrast as large as the whole gap, not a smaller one (the interval
  runs to +0.017).

* 2026-12-09 10:45, **REGISTERED, NOT RUN: part 3, arm S (an LLM trained to predict the backbone of a small protein
  from its sequence, tested for reading versus recalling)**. The direction was chosen by the author on 9 Dec (about
  10:15, "pivot to training a structure model", after I advised against it: the resources are far below RumiFold's, and
  the budget below is what is left of the GPU job). No RumiFold code, weights or numbers are used and none is compared
  as if on the same benchmark. Written before any structure file is downloaded and before any model is trained.
  **Question.** Can an open LLM that sees only a sequence be trained to predict the C-alpha backbone of a small protein,
  and does it do so by reading the sequence or by recalling similar training proteins? Same frame as parts 1 and 2:
  relatedness is stratified, a lookup baseline and a label-scrambled control sit beside the model, and one causal test
  is run.
  **Data** (`scripts/build_p3_data.py`; the RCSB search API of 9 Dec 2026). Entries with one protein entity and one
  deposited chain of 30 to 256 residues, X-ray, resolution 3.0 A or better. Windows by release date, fixed now: training
  up to 2023-12-31 (25,209 entries on 9 Dec), validation 2024-01-01 to 2024-12-31 (1,155), test 2025-01-01 onwards (2,661).
  The test starts after the training cutoffs of OLMo-2-1124 (its data stop in 2023 as far as its documentation says; not checked here) and of ESM-2, so a test protein
  cannot have been seen by either. Per chain: the C-alpha of model 1 (altloc A) on the entity's sequence; a chain is kept
  if at least 90% of its residues and at least 30 residues have a C-alpha and every letter is one of the 20 amino acids.
  Training and validation are reduced to one chain per 95%-identity cluster (the RCSB entity clusters), the one with
  the best resolution; the test keeps every chain that passes and its unit is its 30%-identity cluster.
  **Relatedness** (mmseqs2 from conda, easy-search, sensitivity 7.5, E <= 10 reported): each test chain against the
  training pool. Strata by the best hit with E <= 1e-3: none ("novel"), identity below 30%, 30 to 50%, 50 to 90%, 90%
  or more. The headline stratum is "novel" and the all-chains row sits beside it.
  **Models.** All arms read the sequence and write a distance map; none reads a structure.
  S-LLM: OLMo-2-1124-7B base (arm O's `ol7b` and its revision), bfloat16, LoRA r32 / alpha 64 / dropout 0.05 on q, k, v,
  o, gate, up, down (part 2's recipe), fed "Protein sequence:" and the residues as single letters separated by single
  spaces (one token per residue, asserted at build time); the final-layer hidden states at the residue tokens go to the
  head. S-ESM: the same head on the frozen last layer of ESM-2 650M (the protein-language-model arm, the cheap check of
  the whole pipeline and the answer to "does the LLM add anything to a protein encoder"). Head, the same for both:
  LayerNorm and a linear map to 128 per residue, a pair map built from the sum of two projections and a relative-position
  embedding (clip 32), six residual 3x3 convolution blocks (dilations 1, 2, 4, 8, 1, 2; 64 channels), a symmetric
  distogram over 32 bins of C-alpha distance from 2 to 22 A (the last bin takes 22 A or more), and a torsion head that
  gives, for each four consecutive residues, a 36-bin distribution of the virtual C-alpha dihedral (it decides the
  mirror image). Loss: cross-entropy on the distogram over resolved pairs with |i - j| >= 1 plus 0.1 x the torsion
  cross-entropy. S0 (the scrambled control): the same S-LLM and head trained with each sequence paired to the structure
  of another training chain of exactly its length (chains whose length is unique keep their own). S0-ESM likewise.
  **Training.** AdamW, LoRA learning rate 1e-4, head 5e-4, weight decay 0.01 on the head, 3% warm-up then cosine to
  10%, gradient clipping 1.0, 16 chains per step grouped by length, at most 8 epochs, seed 20261209, no search of
  hyper-parameters. The checkpoint is the epoch with the highest validation long-range contact precision (|i - j| >= 12,
  probability mass below 8 A, top L predicted pairs); the whole curve is reported. The test is not touched by any choice.
  **Structure from the map** (fixed code, no learning): the expected distance of each pair, then minimisation of
  sum w_ij (d_ij - e_ij)^2 over C-alpha coordinates (weights from the mass below 22 A, bonds of 3.8 A held tight, a
  soft floor of 3.0 A between non-neighbours), from the classical embedding of the expected distances and from 4 seeded
  random starts, the lowest energy kept, the mirror image chosen with the torsion head. Checked first on the TRUE
  distance maps of validation chains: the pipeline must recover them with a TM-score of 0.95 or more, or it is fixed
  before any model is read.
  **Scoring.** TM-score over the resolved residues, fixed correspondence, normalised by the number of resolved residues
  (the standard TMscore procedure, own implementation, tested against cases of known value and against `tmtools`), per
  test chain; the unit of every interval and test is the 30%-identity cluster (mean of its chains), cluster bootstrap
  10,000 draws seed 0, two-sided sign-flip (Monte Carlo 200,000). Also reported: lDDT-CA and the long-range contact
  precision.
  **Reference rows (not trained by us).** Lookup: the structure of the best mmseqs hit in the training pool (E <= 10) placed
  by the alignment, unaligned residues filled by interpolation, a chain with no hit scored 0 and counted. ESMFold v1 on the
  test chains, as a published reference model, labelled as such.
  **Registered tests** (Holm over the three, on all test chains and on the novel stratum separately): T1 S-LLM minus S0
  (the pairs are what teach); T2 S-LLM minus lookup; T3 S-LLM minus S-ESM. **Descriptive:** TM by stratum for every row;
  S-ESM minus S0-ESM; accuracy against length; the causal test: each test sequence shuffled once (composition kept), the
  model's prediction from the shuffled sequence against the true structure of the original, and against its own prediction
  from the original (a model that reads the sequence should lose both; one that recalls a protein from its composition
  or length should not).
  **Reading rules, fixed now.** "It learned to fold small proteins from the sequence" iff T1 holds (positive, Holm p <
  0.05) on all chains. "It folds by reading and not by recalling" iff in addition T2 is positive with Holm p < 0.05 on
  the novel stratum AND the shuffle loses TM by 0.1 or more. "The LLM adds to a protein encoder" iff T3 is positive with
  Holm p < 0.05; if it is significantly negative the encoder arm is better and that is the finding. A negative or null
  result on any of them is reported as such. If S-LLM's validation contact precision never exceeds 0.2, the arm is
  reported as not having learned and its test score is computed once.
  **Gates.** G1 (data): fewer than 8,000 training chains after the 95% reduction stops the arm and I tell the author.
  G2 (pipeline): the true-map recovery above; and S-ESM must reach a validation long-range contact precision of 0.3 or
  more before the LLM is trained (a pipeline that does not is broken, not a result). G3 (clock): the LLM runs end by 10 Dec
  12:00 so that scoring and the analysis finish before the job ends (10 Dec 17:40); S0-LLM is trained last and only
  if it fits, otherwise the control is S0-ESM alone and T1 is reported for the ESM arm, stated as such.
  **Limits stated now.** One run per arm; a temporal split is not a split by fold, so the novel stratum, not the
  all-chains row, is the claim; OLMo-2 knows little about proteins (arm O: its likelihoods barely tell a wild type from
  its shuffle), so a weak result is expected for S-LLM and is not a bug; C-alpha only, X-ray monomers of at most 256
  residues; the structure-from-map step can cap the TM-score; the shuffle test is one draw. **Cost.** No API credit; the
  GPU job <job-1> (until 10 Dec 17:40). **Not done:** reinforcement learning, side chains, complexes, any comparison with
  RumiFold's benchmark numbers.

* 2026-12-09 10:54, **AMENDMENT to part 3 (registered 10:45), written before any model is run or any structure is
  scored: the aim is a structure prediction TOOL that competes with RumiFold, not only an LLM trained to fold.** The author
  said on 9 Dec (about 11:00) that "pivot" does not mean discarding what exists and that the aim is a competitive
  structure prediction tool. What changes the plan: in RumiFold's own Figure 3 (arXiv 2611.29444, p. 6) the hatched
  ESMFold reference bar is higher than RumiFold's on both benchmarks (TM-score about 0.87 against 0.840 on the 334 FoldBench
  monomers, about 0.77 against 0.714 on the 155 CASP16 domains; read from the figure, approximate), and the paper says that
  RumiFold places a chain "as well as" SimpleFold 700M. The open, pretrained ESMFold v1 is therefore already above RumiFold's
  published TM-score, and a model trained here on about 10,000 chains cannot be expected to approach it. So the competing
  object is a SYSTEM around strong folders, and the models of the 10:45 registration become research controls. Nothing of
  the 10:45 entry is withdrawn: its data windows, strata, S-LLM, S-ESM, S0, lookup and reading rules stand and are run
  as written, after the additions below.
  **Additions.** (1) *Engines.* ESMFold v1 (`facebook/esmfold_v1`, now `biohub/esmfold_v1`, transformers, no multiple
  sequence alignment) is run on the validation and test chains and is the headline reference. SimpleFold (apple/ml-simplefold)
  is added as a second engine and baseline only if its weights can be obtained and run inside 3 hours of work; if not, it is
  reported as not run. (2) *Templates.* The lookup row of the 10:45 entry becomes a template channel: the best mmseqs hit of
  the training pool (E <= 1e-3, release date earlier than the query), placed by its alignment, with the unaligned residues
  taken from the engine's model after superposing it on the aligned core ("template-completed model"). (3) *Router.* For
  each query a small model (logistic regression on the features below, no other learner, no tuning) predicts
  d = TM(template-completed model) - TM(engine model) and the system returns the template-completed model iff the
  prediction is above 0. Features, all known without the answer: engine mean pLDDT, the template's identity, coverage and
  log E-value, the length, the share of the chain that is aligned. It is fitted on the VALIDATION chains (2024) only, once,
  with the threshold fixed at 0, and then applied to the test chains; no test chain, and no training chain (which ESMFold
  may have seen: its cutoff is 2020), is used to fit or to choose anything. (4) *Confidence.* The engine's pLDDT is
  mapped to a predicted TM-score by isotonic regression fitted on the validation chains; its Spearman correlation with the true
  TM-score and its calibration error on the test chains are reported. (5) *FoldBench head-to-head.* The 334 monomer
  targets of FoldBench (Xu et al. 2025, github.com/BEAM-Labs/FoldBench) are scored by the system with a template pool of
  PDB entries released before the benchmark's first release date (so that no target has a template deposited after it),
  with the same Calpha TM-score, and set beside the published RumiFold (0.840), SimpleFold 700M (0.832) and ESMFold values
  in prose, labelled as published numbers taken from the paper, not as a run of ours; RumiFold itself is not run. (6) *The
  tool.* The system is exposed through the existing MCP server and FastAPI service as `fold_sequence`: coordinates,
  predicted TM-score, which source the structure came from, the template identity and E-value (so recall is visible in the
  answer), and the agent of part 1 can call it. No API credit is used.
  **Registered comparisons added** (cluster units, Holm over these three, on all test chains and on the novel stratum
  separately; the 10:45 tests T1 to T3 are a separate family): U1 system minus ESMFold; U2 system minus template-only
  (the 10:45 lookup); U3 ESMFold minus S-ESM. Descriptive: TM by stratum for every row; the oracle that takes the better of
  engine and template-completed model per chain (an upper bound, not a result); the share of chains routed to a template.
  **Reading rules, fixed now.** "The system improves on its engine" iff U1 is positive with Holm p < 0.05 on all test chains;
  "the improvement is recall" iff U1 on the novel stratum is not positive with Holm p < 0.05 while it is on the strata with
  relatives; if U1 is not positive anywhere the system is reported as no better than ESMFold and ESMFold is the headline
  tool. "Competitive with RumiFold" is claimed only for the FoldBench head-to-head and only as: the system's TM-score on
  the 334 targets is above 0.840 with a cluster-bootstrap interval that excludes it, otherwise "not shown". No claim is
  made about CASP16, complexes, function prediction or any quantity RumiFold reports and we do not run.
  **Order and gates (GPU job <job-1>, ends 10 Dec 17:40).** (a) the data build of the 10:45 entry (running); (b) ESMFold on
  validation and test chains, template search, template-completed models, the three scores of the system on validation and
  test: about 4 hours; (c) the FoldBench head-to-head; (d) the S-ESM and S-LLM arms of the 10:45 entry in the GPU hours that
  remain, S-LLM last, ending by 10 Dec 12:00 as registered (this gate is relaxed to 13:00 here because (b) comes first;
  it is the only deviation from 10:45); (e) the service and the write-up. Gate E1: if ESMFold cannot be run on the cluster
  (weights, memory) the system's engine is the best that can, and I tell the author. **Limits stated now.** The engine
  is not ours: the contribution of the system is the retrieval, the router, the calibration, the leakage-stratified
  evaluation and the service, not the folding network; ESMFold was trained on PDB until 2020 and AlphaFold-style
  distillation, so its numbers on 2021-2023 chains would be inflated and none are used; the TM-score of the published
  numbers may be computed with a slightly different convention; FoldBench monomers are a mix of novel and related targets.

* 2026-12-09 10:59, **clarification to the 10:54 amendment, written before any structure is scored.** The amendment says the
  router is "a logistic regression that predicts d = TM(template-completed model) - TM(engine model)": that mixes a
  classifier with a regression target. What is meant, and what is run: ordinary least squares for d on the six listed
  features (engine mean pLDDT / 100, template identity, template coverage of the query, log10 of the E-value divided by
  100 and clipped to [-1, 0], length / 256, the share of aligned template residues that are resolved), with an intercept,
  no penalty and no interaction, fitted once on the validation chains; the template-completed model is returned iff the
  predicted d is above 0. If the fit is singular (a constant feature), the constant feature is dropped and this is
  reported. Nothing else about the amendment changes. A second reading of the same amendment is also fixed here: "the
  engine" for every score of the system is ESMFold v1 with its released weights, one pass, no extra recycles beyond the
  checkpoint's default.
* 2026-12-09 11:13, **AMENDMENT 2 to part 3 (registered 10:45, amended 10:54 and 10:59): corrections from an
  independent audit and from the data build, written before any structure is scored and before ESMFold is run on a chain.**
  Eight work packages (engine operations, engine inventory, prior art, substitution test, audit, tool design, paper
  architecture, trainable component) reported on 9 Dec between 11:05 and 11:25; their notes are in `docs/p3/WP*.md` and
  are working documents, not registrations. Only what is written here changes the protocol; the 10:45 entry, the 10:54
  amendment and the 10:59 clarification stand except where this entry says otherwise.
  **Checked and NOT adopted.** (a) The audit asked to drop every validation chain that shares a 95% cluster with a training
  chain. Not adopted: the router is fitted on validation chains and applied to test chains, and test chains also have
  relatives in the pool, so a validation set stripped of relatives would show the router no template-hit chains at all.
  The temporal split (2024 against 2023) is the leakage guard; the share of validation and of test chains in each stratum is
  reported beside every router result so that the two can be compared. (b) The audit found our TM-score 0.03 lower than
  TM-align on 1PGA. Not a bias: TM-align also re-aligns residues, which a fixed correspondence forbids. Against a
  brute-force optimum over 40 random rotations (`tests/test_fold3_model.py`) our value is within 0.005 on three structures
  and three noise levels (largest gap 0.002); it is kept, and TM-align is not used as a reference.
  **Adopted, with the code fixes already made and tested.** (1) *Window and ids.* The test window is the PDB release dates
  2025-01-01 to 2026-12-09 (the day the lists were queried); the id lists are frozen by SHA-256 (`ids_sha256.txt` in the
  data folder: train 7993cb92..., val ca490516..., test 609c050c...). (2) *Parsing.* C-alpha atoms are taken from the
  blank altloc or altloc A (as registered; the first altloc had been taken); an entry with two residues on one sequence
  position is dropped and counted. The build gave train 25,209 entries -> 20,435 chains kept -> 6,391 after the 95%
  reduction; validation 1,155 -> 915 -> 310; test 2,661 -> 2,173 (not reduced). (3) *TM-score.* The primary number is
  normalised by the FULL chain length (the convention of published benchmarks; unresolved residues count as errors,
  d0 from the full length); the number normalised by the resolved residues (registered 10:45) stays beside it in every
  table. The filter of at least 90% resolved residues is unchanged. (4) *One pool, one rule.* Relatives and templates both
  come from ONE pool: the training chains (release <= 2023-12-31, reduced to 95% reps), for validation and for test
  queries alike. A hit counts as a relative iff E <= 1e-3 AND it covers at least 50% of the query
  (`mmseqs easy-search -s 7.5 -e 10 -c 0.5 --cov-mode 2`, then the E and coverage filters); strata are those of the 10:45
  entry by the best such hit (none = "novel", identity below 30%, 30-50%, 50-90%, 90% or more). The table of chain length by
  stratum is written before any score is read. (5) *Strata of units.* The unit of the bootstrap is the 30% sequence cluster
  of the test chains; a cluster takes the stratum of its MOST related member (highest identity), and n_units is reported
  beside every interval. A stratum with fewer than 30 units is descriptive only (no test, no reading rule). (6) *One family
  of tests.* T1-T3 (10:45) and U1-U3 (10:54) are ONE Holm family of six, computed on all test chains and, separately, within
  the chains that have a template hit (not on "novel", see 8). (7) *Router.* The rule is d-hat > 0 -> template-completed model,
  d-hat <= 0 -> engine (a tie goes to the engine); the number of exact ties, the share routed to a template by stratum, and
  the agreement between the routed decision and the sign of the true d on validation and on test are reported (descriptive).
  (8) *The "novel" clause is vacuous and is withdrawn.* Without a hit the template-completed model equals the engine model,
  so U1 on "novel" is zero by construction. The 10:54 reading "the improvement is recall" is replaced by: U1 is read on
  the chains WITH a template hit; on the no-hit chains the system is the engine by construction, which is reported and not
  tested. Whether a learned model reads or recalls is tested only by arms that can switch the template off (planned, below).
  (9) *The FoldBench head-to-head (10:54 item 5) is rewritten.* FoldBench scores monomers with LDDT, its monomer targets
  are chosen to have no close relatives in the PDB before 2023-01-13, and 0.840 is a published TM-score of unknown
  normalisation; a test of the system against that number is withdrawn and "competitive with RumiFold" is NOT claimed
  from it. If the 330-334 target list can be fetched in an hour, ESMFold v1 is run on it by us (same pipeline, TM
  normalised by full length, pool = training chains released before 2023-01-13) and printed beside the published
  numbers, labelled as such; templates cannot help there by construction, so it tests the engine, not the system.
  (10) *OLMo-2 is causal* (a residue's hidden state sees only the residues before it). If S-LLM is run and a claim that it
  "reads" the sequence is made, a bidirectional control (a second pass over the reversed sequence, concatenated) is
  registered first; otherwise it is reported as a causal-prefix model. (11) *The head's mask* is the padding mask only
  and never the resolved pattern of the labels (renamed `real_mask`; test added). (12) *Engines for the test window.*
  OpenFold3 (OpenBind-0 weights, training cutoff June 2025) and the Protenix base model (30 June 2025) saw part of the test
  window and are NOT run on it; ESMFold v1 (PDB to about May 2020), ESMFold2/2.1 (September 2021) and AlphaFold2 (April
  2018, from WP2, not re-verified here) are admissible; any other engine only after its cutoff is read from its own paper.
  ESMFold2 and SimpleFold were trained with AlphaFold-database distillation, which no PDB date can stratify; this is a
  stated limit, not a fixed one. (13) *The tool.* `fold_sequence` exposes the template identity and E-value (recall made
  visible); it is therefore a separate tool set and is NEVER given to the items of arm T or of any matched-pair arm, because
  its output would reveal the identity of the benchmark protein (the leak `mcp_server.py` guards against).
  **Gate G1 FAILED and I stop the trained arms.** The 10:45 gate reads: fewer than 8,000 training chains after the 95%
  reduction stops the arm and I tell the author. There are 6,391. S-LLM, S-ESM and S0 (the trained arms) are therefore NOT
  run until the author decides; they are not started by this entry. What does not need training continues: ESMFold v1 on
  the 310 validation and 2,173 test chains, the mmseqs search of both against the 6,391-chain pool, the template-completed
  models, the router and calibration fitted on the 310 validation chains (a small fit: six features, least squares; the
  size is stated beside the result), and the scoring. **Planned, NOT registered here:** (i) "do structure predictors read a
  substitution?" on the 200 matched pairs of part 1 (engine confidence and predicted-structure change, with mask, shuffle and
  no-effect controls), to be registered in its own entry before any run; (ii) a template-switchable head on frozen ESM-2
  features, with the template channel real, off, and shuffled, to be registered in its own entry and gated by G1.
  **Cost and order.** ESMFold on 2,483 chains, an estimated 1-2 GPU hours (job <job-1>, ends 10 Dec 17:40); mmseqs on CPU at
  the same time; no API credit is used. Code is frozen in a new deploy copy before the run.
* 2026-12-09 11:18, **CLARIFICATION 3 to part 3, written before any engine output is scored** (ESMFold has run on the
  validation chains and is running on the test chains; no TM-score of any model has been computed or read). What the scoring
  script does, fixed now: (1) *Router fit.* The least-squares router is fitted on the validation chains that have a counted
  hit (233 of 310 by the search of 11:15); the 77 validation chains without a hit have constant features and d = 0 by
  construction, so they are not rows of the fit, and the system returns the engine for them. d is the difference of
  TM-scores normalised by the full chain length. The decision rule and the tie rule are those of Amendment 2. (2) *Tests.*
  The trained arms are stopped by gate G1, so T1-T3 and U3 do not exist; the registered tests that can be computed are U1
  (system minus ESMFold) and U2 (system minus template-only), one Holm family of two on all test chains and one on the test
  chains that have a hit, both on the full-length TM-score, unit = 30% cluster, cluster bootstrap 10,000 seed 0, sign-flip
  Monte Carlo 200,000. Every other quantity (TM by stratum for engine, template-only, template-completed, system and the
  per-chain oracle; lDDT-CA; the resolved-normalised TM) is descriptive, with n_chains and n_units beside each interval; the
  stratum of a unit is that of its most related member. (3) *Calibration.* The pLDDT -> TM map is an isotonic regression fitted
  on the validation chains (mean pLDDT of the chain against the engine's full-length TM); the test report is its Spearman
  correlation with the true full-length TM and the expected calibration error over ten equal-count bins, beside the same error
  for the raw pLDDT divided by 100. (4) *Reading rules* of 10:54 stand as amended by Amendment 2: "the system improves on its
  engine" iff U1 is positive with Holm p < 0.05 on all test chains; otherwise ESMFold is the headline tool and the system is
  reported as no better; the by-stratum table is descriptive and decides nothing. (5) *Code.* The frozen copy is
  `$CODE/fold_recall_d012` (hash of the sorted file hashes of src/, scripts/ and cluster/: 88b15b788af97779), run as
  `scripts/p3_score.py --data <p3 folder> --out <tables>`; on synthetic data (tests/test_fold3_score.py) it runs end to end and
  returns the engine for chains without a hit. The relatedness search that produced the strata ran from `d011`
  (36a76b24823e84c4; mmseqs2 easy-search, `-s 7.5 -e 10 -c 0.5 --cov-mode 2 --max-seqs 300`, hits filtered at E <= 1e-3).
* 2026-12-09 11:40, **AMENDMENT 3 to part 3: an LLM-centred folder with a RECALL SWITCH, trained on PDB plus AlphaFold-database
  models; Gate G1 is set aside on the strength of the author's instruction; written before any model is trained.** On 9 Dec (about 11:30 to 11:45) the
  author said the point of the project is working with language models and showing the skills (LLMs, agents, MCP, RAG, FastAPI,
  LangGraph), asked why the plan could not be RumiFold-style with a twist that makes it novel, asked for a literature search
  (alphaXiv) and told me to execute. This entry replaces the demotion of the trained arms to controls (Amendment 2, the gate
  paragraph) and registers the design below. **Gate G1.** It read: fewer than 8,000 training chains after the 95% reduction stops
  the arm. The PDB-only pool has 6,391, so G1 FAILED for that pool and stays failed in the record; the author, told that G1 had failed
  (my explanation of about 11:20), answered by asking for an LLM-centred folder and saying to execute; I read that as setting
  G1 aside for the arms below, say so here, and the author may object. They train on PDB plus AFDB (N chains, from work package A,
  reported before the first training run) or on PDB only and are then labelled "below the registered size". This is a change of
  a registered gate after the number was known, and every table that uses a PDB-only arm says so.
  **What the literature search changed** (alphaXiv and the web, 9 Dec; read from summaries, not all papers in full): Calpha
  (arXiv 2611.20986; Qwen3.5-9B on ESM2 features with a SimpleFold head) is reported to be within noise of an ESM2-3B + head
  baseline at 100-299 residues, so every LLM arm has a matched protein-encoder arm; RAGFold and RAG-ESM retrieve homolog
  SEQUENCES for a protein language model, and I found no folder conditioned on retrieved STRUCTURES with an on/off switch;
  ProteinTTT adapts to one test chain; Dream-Folding-Bench contrasts closed-book with database access, which is the question
  of this paper at monomer scale. The twist: the recall route is an explicit, switchable input.
  **The folder.** Per-residue vectors from frozen ESM-2 650M (arm S-ESM) or from OLMo-2-1124-7B with LoRA r32/alpha 64/dropout
  0.05 on q,k,v,o,gate,up,down (arm S-LLM, residues as single letters after "Protein sequence:", one token per residue, asserted)
  go to the registered conv StructureHead (10:45), which gets an optional TEMPLATE CHANNEL: the distance classes of the best
  counted hit placed by its alignment (33 classes, one for "no information"), plus identity and coverage. Arms ending in -T
  are trained with the channel zeroed on 50% of chains (seeded). Training templates are the best counted hit among the unreduced
  training chains released strictly earlier than the query and from another entry (AFDB queries: no date rule), which mirrors
  what a test chain meets; validation and test templates are the registered pool of 6,391 reps (hits_val.csv, hits_test.csv).
  Variant x2: the residues are presented twice and the states of the second copy are used, so that every residue has seen the
  whole chain (OLMo is causal; ESM-2 is bidirectional). Controls: S0 (each sequence trained against another chain's structure
  of the same length), random-initialised OLMo (same architecture and LoRA budget), PDB-only against PDB+AFDB. AFDB models: the
  Swiss-Prot set, 30-256 residues, mean pLDDT >= 70 (residues below 70 masked in the loss), every candidate with a counted
  relative (E <= 1e-3, >= 50% coverage) among the validation or test chains REMOVED, then one representative per 50% cluster.
  **Training and scoring** are those of 10:45 (AdamW; LoRA 1e-4, head 5e-4; 3% warm-up, cosine to 10%; clip 1.0; 16 chains per
  step; at most 8 epochs; seed 20261209; one run per arm; checkpoint = highest validation long-range contact precision; no
  search); TM-score normalised by the FULL length is primary (Amendment 2), resolved-normalised beside it. Template mode at test:
  REAL (hits_test.csv), OFF (no channel information), SHUFFLED (the same mask, the classes from a structurally unrelated donor).
  **Registered tests** (test chains; unit = 30% cluster; bootstrap 10,000; sign-flip 200,000; ONE Holm family per subset over the
  tests that exist; subsets: all chains, chains with a hit, and chains without a hit where the test applies): R1 recall gain =
  S-ESM-T real minus off (chains with a hit); R2 the right template matters = real minus shuffled (chains with a hit); R3 reading
  = S-ESM-T off minus S0-ESM (all chains and no-hit chains); R4 the LLM adds to an encoder = S-LLM-T off minus S-ESM-T off (all, no
  hit); R5 reading twice = S-LLM-T x2 minus x1 (off); R6 distillation = S-ESM-T(PDB+AFDB) minus S-ESM-T(PDB) (off); R7 pretraining
  = S-LLM-T pretrained minus random-initialised (off); plus U1 and U2 of Amendment 2 (system minus ESMFold, system minus
  template-only) and the trained arms against ESMFold (descriptive). T1-T3 of 10:45 are replaced by R3, R4 and the comparison with
  the lookup row. Descriptive: TM, lDDT-CA and contact precision by stratum for every row and mode; the causal test of 10:45
  (each test sequence shuffled once, composition kept: the prediction from the shuffled sequence against the true structure and
  against the model's own prediction for the original). **Reading rules, fixed now.** "A trained folder recalls" iff R1 > 0 and
  R2 > 0 with Holm p < 0.05 on chains with a hit. "It reads" iff R3 > 0 with Holm p < 0.05 on the no-hit chains AND the residue
  shuffle loses at least 0.10 TM; otherwise "reading not shown". "The LLM adds to an encoder" iff R4 > 0 with Holm p < 0.05; if
  significantly negative, the encoder is better and that is the finding. "Reading twice helps" iff R5 > 0 with Holm p < 0.05.
  "Distillation helps" iff R6 > 0 with Holm p < 0.05. A null is a null. Nothing is claimed about RumiFold's numbers.
  **Order, kill criteria and time.** (1) S-ESM-T on PDB; (2) S0-ESM; (3) S-ESM-T on PDB+AFDB; (4) S-LLM-T x2 on PDB+AFDB; (5) S-LLM-T
  x1; (6) S-LLM-T x2 random-initialised; each only if time remains, in this order, all training ends by 10 Dec 13:00 so that
  prediction, reconstruction and scoring finish before the job ends (10 Dec 17:40). Stop S-ESM-T if the validation long-range
  precision (top L, |i-j| >= 12) is below 0.25 after epoch 2; stop an S-LLM arm if it is below 0.10 after epoch 1 (reported as
  "did not learn"); any arm whose loss is not finite is stopped and reported. **Agent arm** (work package D): an open-weight LLM
  inside a LangGraph agent over the `fold_sequence` MCP tool decides ENGINE or TEMPLATE_COMPLETED for every test chain that has
  a hit, from the six router numbers in words, two prompts (direct, reason), greedy decoding, never shown any score; scored
  offline against the per-chain TM table; tests: agent minus router, agent minus engine (Holm over the two); "an LLM decides
  better than the router" iff the first is positive with Holm p < 0.05; the faithfulness rate of its explanations (every number
  equals a tool field) is reported. **Substitution test** (work package E) is registered in its own entry. **Limits stated now.**
  One run per arm and one seed; the AFDB models are predictions (distillation, as in ESMFold and RumiFold), kept free of
  relatives of validation and test chains by construction, which RumiFold and ESMFold do not do; the temporal split is not a
  fold split; OLMo-2 and ESM-2 pre-training corpora may contain relatives of test chains (measured for OLMo in part 1: 16 of 100
  stability wild types found); the folder is not expected to approach ESMFold, whose published numbers sit above RumiFold's.
* 2026-12-09 11:43, **CLARIFICATION 4 to part 3 (Amendment 3), before any training: the templates of training chains carry NO release-date rule.**
  Amendment 3 said a training chain's template is the best counted hit among the unreduced training chains released strictly
  earlier than the query. Work package C measured what that does (docs/p3/C_templates.md, counts from `templates/strata_templates.csv`):
  with the rule, 1,085 of the 6,391 training chains (17%) have a template at 90% identity or more and 2,731 (43%) have none;
  without it, 2,323 (36%) have one at 90% or more and 1,553 (24%) none; validation has 47% at 90% or more and 25% none and the 2,173 test
  chains 71% (1,534) at 90% or more and 12% (257) none. The rule only reproduces the ORDER of release inside the training pool,
  while a test chain meets the whole pool, so it widens the gap between what the model is trained on and what it is given. Fixed
  now, before any model is trained: a PDB training chain takes its best counted hit among the unreduced training chains of ANY
  release date but from ANOTHER entry (never its own entry); AFDB training chains likewise (no date, no own entry). Files:
  `templates/train_hits_nodate.csv` (6,391 rows) and `templates/coords_train_unreduced_nodate.npz` (3,962 template entries);
  AFDB rows follow as `train_hits_nodate_afdb.csv`. This lets a training chain see an entry released after it, inside the
  training pool; no validation or test chain, and no entry released in 2024 or later, is ever a template of a training chain.
  The 50% template dropout of Amendment 3 stays, and the gap that remains (36% against 71% at 90% or more) is stated beside every
  template-on result: template-on tables are read per stratum, and the off and shuffled modes isolate the channel.
* 2026-12-09 11:51, **AMENDMENT 4 to part 3, REGISTERED, NOT RUN: do structure-prediction engines read a single substitution?**
  (`src/foldrecall/struct_engines.py`, `scripts/build_struct_items.py`, `run_struct_engines.py`, `analyze_struct_engines.py`, design
  `docs/p3/WP4_variants.md` and the build note `docs/p3/E_subst.md`.) Designed after arm O and the burial analysis, before any structure
  engine has been run on these items. **Question.** Does the structural RESPONSE of an engine to one substitution carry the stability
  signal beyond what its variant-only confidence already gives, and is any variant-only signal more than composition? Context:
  ESMFold's mean pLDDT already scores 0.918 on the corrected units of the 200 matched pairs (arm O entry), so "does it separate the pairs"
  is not the question. **Items** (built on the cluster, 3,300 inputs): the 400 test variants (200 pairs; 96 corrected units decide,
  the registered 100 beside), their 100 wild types, 400 site masks (the substituted residue replaced by X), 1,200 control masks (three
  other positions per variant, at least 3 residues from the site), 1,200 composition-preserving residue shuffles (three per
  variant, seeded). ESMFold v1 runs all of them; cf-ef2 (ESMFold2-fast-600m on ESM-C, through colabfold-cuda; it replaces the AlphaFold2
  replication of the draft because `cf-af2` did not build, so it is NOT an architecture-independent replication, and its weights licence
  is unchecked: research use only) runs variants and wild types. **Primaries** (higher = tolerated; pair outcome 1 / 0.5 / 0 by
  `stats.pair_scores`): (1) variant-only local pLDDT, mean over the residues within 8 of the site (the masked residue left out of every
  mean, because ESMFold gives X no atoms); (2) the WT-relative response = minus the mean C-alpha displacement within 8 residues of the
  site after a global superposition of the variant on its own wild-type prediction, rounded to 1e-4 A so that float noise cannot decide
  a pair; each for both engines = four primaries, ONE Holm family. Secondary (intervals only): mean pLDDT, global RMSD, TM, lDDT,
  distance-map change within 12 A. **Controls**: D = score with the site masked minus the mean of the three control masks, test = mean
  over units of [D broken minus D tolerated]; the three shuffles per variant scored by whole-chain mean pLDDT (the only readout a shuffle
  has) with the part-2 composition margin 0.10 (a second Holm family of two, ESMFold); the no-effect null (a score that depends only on
  the new residue ties on every pair and must give 0.5 exactly); the NOISE FLOOR: 20 seeded wild types folded again with the ESM branch
  cast to fp16 (the released model runs it in fp32 here, the draft's fp32-versus-fp16 contrast does not exist), once more by a repeat and
  once padded in a batch: a readout whose median effect is below the 95th percentile of that floor is reported "not resolved". Statistics: unit
  bootstrap 10,000 seed 0, sign-flip Monte Carlo 200,000 seed 0. **Reading rules, fixed now** (changed from the draft in one place, see
  below): "engines read the substitution" iff the WT-relative primary's interval is above 0.5, Holm p < 0.05 and its paired difference from
  the variant-only local pLDDT is above 0; "engines do not" iff the WT-relative primary's interval includes 0.5 or lies below the
  variant-only readout's; "composition only" iff the shuffles stay within the margin and above chance and the masking contrast's interval
  includes 0; otherwise "not decided". **Change from the draft:** the draft also required that shuffles lose more than 0.10 for "reads";
  a shuffle has no site and no wild type, so only mean pLDDT can be scored on it, and that condition could never be met by a WT-relative
  primary; it is dropped here, before any run. **Limits.** Pair accuracy of an engine is not a stability predictor; the tests cover
  reading, not prediction; a point mutant may sit below the noise floor; relatives in the PDB or AFDB at each engine's cutoff are NOT
  stratified (provenance only); X is a real token of the ESM vocabulary, not a mask (the `<mask>` token is implemented and not run);
  ESMFold2's training data include AFDB distillation. **Cost.** No API credit; about 20 GPU minutes of ESMFold at 0.3 s per item and a
  few for cf-ef2. Code frozen in `$CODE/fold_recall_d013` (hash below), run by `cluster/p3_struct_queue.sh`.
* 2026-12-09 11:51, **CLARIFICATION 5 to part 3 (agent arm of Amendment 3), before it is run.** Work package D built it and smoke-tested
  it on 20 VALIDATION chains (no test chain was shown to any model): the agent is a LangGraph graph fold -> assess -> decide -> explain
  -> check -> finalize over the `fold_sequence` tool, the model is Qwen3-14B served locally in bf16 (chosen because it was the
  largest instruct model in the node's cache that kept the answer format in the smoke test), greedy decoding, two registered prompt
  variants (DIRECT: the decision only; REASON: at most 120 words of reasoning, the decision is the last non-empty line), run on
  the 1,916 test chains that have a template hit (chains without one are ENGINE by construction). A reply that cannot be parsed counts
  as ENGINE and is counted and reported. The model sees only the six router numbers in words and never a score, a label or the
  router's output. Tests, one Holm family of four on the full-length TM-score, unit = 30% cluster: agent minus router and agent minus
  always-engine, for each variant. Reading: "an LLM decides better than the fitted router" iff agent minus router is positive with Holm
  p < 0.05; the faithfulness rate of its explanations (every number equals a tool field, retry once, then a fixed sentence) is reported
  with the fallback count. Code: `$CODE/fold_recall_w_D_agent` as of the smoke test (frozen copy `d014`, hash below).
* 2026-12-09 11:56, **CLARIFICATION 6 to part 3 (Amendment 3), before any model is trained: PDB-only runs first, and what the queue does.**
  Work package B measured the cost (docs/p3/B_model.md, steady-state steps on the RTX PRO 6000): one epoch over the 6,391 PDB
  chains takes about 0.02 GPU hours for S-ESM (optimistic, short chains), 0.11 for S-LLM read once and 0.24 for read twice; the
  AFDB pool (about 100,000 chains, not yet built: the 28.6 GB download needs about two more hours) would cost about 0.3, 1.6 and 3.7.
  Training is therefore cheap and the AFDB download is the slow step, so the arms of Amendment 3 are run on the PDB pool FIRST,
  labelled "PDB only, below the registered size of G1", and again on PDB+AFDB when that pool exists (R6 compares the two for S-ESM-T).
  One queue (`cluster/p3_train_queue.sh`), one seed (20261209), one run per arm, 8 epochs at most, in this order: S-ESM-T (template
  dropout 0.5); S0-ESM (scrambled structures, NO template channel: with dropout it would still carry a real relative's structure);
  S-LLM-T read twice; S-LLM-T read once; S-LLM-T read twice with random-initialised OLMo. The checkpoint of each run is the epoch with the
  highest validation long-range contact precision (10:45), read from the curve, never from the test. Each run is then predicted on the
  2,173 test chains in the modes REAL, OFF and SHUFFLED (S0-ESM: OFF), reconstructed by `fold3.reconstruct` and scored with TM
  normalised by the full length (primary) and by the resolved residues. The tests R1-R7 of Amendment 3 are computed by
  `scripts/p3_analyze_arms.py`, written before any prediction is read, one Holm family per subset over the tests that exist. The kill
  criteria of Amendment 3 apply (S-ESM-T stopped if validation long-range precision is below 0.25 after epoch 2; an S-LLM arm if below 0.10
  after epoch 1); a stopped run is reported as stopped. The shuffled mode keeps the real identity and coverage scalars and changes only
  the content (the donor is a structurally unrelated chain). Code frozen in `$CODE/fold_recall_d015` (hash in the next entry).

* 2026-12-09 13:07, **Amendment 5: a bridged LLM (pLM vectors read by OLMo) and a distractor-trained head, with their own tests; written before any run of these arms exists.**
  **Why.** The author asked (after the 12:09 status) whether OLMo, taught to read pLM embeddings and structure, "should be good". The answer is not "better than ESMFold": the
  LLM can recombine, not add, what ESM-2, a template and ~6,400 PDB chains contain (INFERRED). It is testable now, as a ladder with controls, and the
  trainer already exists. Prior art: Calpha (arXiv 2611.20986, read from secondary summaries) trains Qwen3.5-9B on ESM2 features with a SimpleFold head and is
  reported within noise of an ESM2-3B + head baseline; Prot2Chat, ProteinGPT and PQA wire protein encoders into LLMs for question answering. The bridge is not claimed as new; the
  controlled ladder on a temporal PDB split with relatedness strata and the template switch are what is ours. The story map is `docs/p3/STORIES.md`.
  **Disclosure on the second addition.** The distractor arm D is motivated by an INTERIM reading of S-ESM-T made at about 13:04, before D was designed: with the
  right template the unit-level TM on chains with a hit is 0.855, with no template 0.632, and with a wrong-content template carrying the real identity and
  coverage scalars 0.218 (R2 +0.637; R1 +0.223; R3 +0.411). So D is a post-hoc follow-up to a result already seen; its tests D1-D4 and margins are fixed here
  before any D run exists, and the interim reading is not part of any registered family.
  **Arms (one seed 20261209, one run per arm, PDB pool only until the AFDB pool exists; every table says "PDB only, below the registered size").**
  (a) **S-LLME-T-x2**: OLMo-2-1124-7B with LoRA r32/alpha 64/dropout 0.05 on q,k,v,o,gate,up,down, reading twice (Amendment 3), but the residue tokens of BOTH copies
  are REPLACED by projected vectors from frozen ESM-2 650M (the same features as S-ESM); the prompt words ("Protein sequence:", "Again:") keep their token embeddings; the LLM never
  sees the residue letters (a test asserts that the states do not change when the letters change and the vectors stay). The projector is `fold3_llm.BridgeProjector`: LayerNorm(1280),
  Linear(1280, 4096), GELU, Linear(4096, 4096), a parameter-free LayerNorm and a learned scalar initialised at the RMS of OLMo's input-embedding matrix, so a bridge vector starts at the
  scale of a token embedding (about 22 M parameters; trained at the head's learning rate 5e-4 and weight decay 0.01). Everything else is the registered recipe (AdamW; LoRA 1e-4;
  3% warm-up, cosine to 10%; clip 1.0; 16 chains per step; 8 epochs; template channel zeroed on 50% of chains; checkpoint = highest validation long-range contact precision; no search).
  (b) **S-LLME-T-x2-random**: the same with the random-initialised OLMo (same architecture, fixed seed, fingerprint recorded), the control for language pretraining once the pLM supplies the
  sequence. (c) **S-ESM-D**: the S-ESM head with distractor training: before the 50% dropout, with probability 0.25 per chain the template content is replaced by the coordinates of an
  unrelated donor chain from the training pool (another 30% cluster, similar length; the claimed identity and coverage scalars kept, as in the SHUFFLED test mode); seeded per
  [seed, epoch, chain]. Of the chains that have a template this gives 50% none, 37.5% real, 12.5% wrong content.
  **Kill criteria.** Each arm is stopped if its validation long-range contact precision is below 0.25 after epoch 2 (the bridged arms and S-ESM-D carry ESM-2 information like S-ESM-T,
  which reached 0.768 at epoch 2); a stopped run is reported as stopped.
  **Registered tests** (test chains; unit = 30% cluster; bootstrap 10,000; sign-flip 200,000; full-length TM primary; template OFF unless stated). **Two further Holm families, one per subset
  and family, computed beside the R+U family of Amendment 3 and never merged with it** (the R+U family is recomputed when every arm exists, as registered).
  Family B (subsets: all, no hit; B4-B6: chains with a hit): B1 pLM vectors help the LLM = S-LLME-T-x2 off minus S-LLM-T-x2 off; B2 the LLM in the loop = S-LLME-T-x2 off minus S-ESM-T off;
  B3 language pretraining = S-LLME-T-x2 off minus S-LLME-T-x2-random off; B4 recall gain = S-LLME-T-x2 real minus off; B5 right template = real minus shuffled; B6 = (B4 gain) minus S-ESM-T's recall gain, per chain.
  Family D (chains with a hit unless stated): D1 distrusts wrong content = S-ESM-D shuffled minus S-ESM-T shuffled; D2 cost on real templates = S-ESM-D real minus S-ESM-T real; D3 reading
  (all, no hit) = S-ESM-D off minus S-ESM-T off; D4 recall gain = S-ESM-D real minus off.
  **Reading rules, fixed now.** "pLM vectors help the LLM" iff B1 > 0 with Holm p < 0.05 and the interval above 0 (all chains). "The bridged LLM adds to the pLM head" iff B2 > 0 on the same
  terms; "is no worse than the pLM head" iff the lower bound of B2's 95% interval is above -0.02 TM (a margin about the size of U1, +0.024); if B2 is significantly negative the head is better
  and that is the finding. "Language pretraining matters once the pLM supplies the sequence" iff B3 > 0 on the same terms. "The folder learns to distrust wrong content" iff the lower bound of D1
  is at least 0.10 TM and D4 > 0 with Holm p < 0.05; "robustness costs no recall" iff the lower bound of D2 is above -0.03 TM. A null is a null.
  **Order, time and cost.** The queue `cluster/p3_bridge_queue.sh` runs S-ESM-D, then S-LLME-T-x2, then S-LLME-T-x2-random, each followed by test predictions in the modes REAL, OFF, SHUFFLED and the
  residue-shuffle pass, BESIDE the queue of Amendment 3 (the GPU has 96 GB; an LLM arm peaks near 30 GB; the two LLM arms share the GPU, so each runs slower). Estimated GPU time (docs/p3/B_model.md):
  S-ESM-D about 0.2 h, each bridged arm about 2 h of training plus about 1 h of predictions. All training ends by 10 Dec 13:00; if that is at risk, S-LLME-T-x2-random is dropped FIRST, then S-LLME-T-x1-type
  extras, and the drop is reported. The PDB+AFDB rerun of Amendment 4 (R6) is unchanged and is not displaced.
  **Known property, disclosed.** The per-epoch validation of every LLM arm (S-LLM and S-LLME) leaves the model in training mode, so LoRA dropout 0.05 is active in the validation precision used to
  choose the epoch; test predictions run in evaluation mode. This adds noise to the checkpoint choice and no bias to any test, and it is the same for every LLM arm.
  **Not registered, not claimed:** probes of "biophysics" in the hidden states, a question-answering benchmark (story 6 of STORIES.md, not built), any comparison with RumiFold, and any claim that a
  trained arm beats ESMFold. **Code:** `$CODE/fold_recall_d018` (hash of the sorted file hashes of src/, scripts/ and cluster/: 69eb411da1f10a64) = d017 plus `fold3_llm.BridgeProjector`,
  `olmo_bridge_states`, `OlmoEncoder.forward_bridge`, arm S-LLME and `--distractor` in `p3_train.py`, the bridge branch of `p3_predict.py`, families B and D in `p3_analyze_arms.py`
  (readings added), `cluster/p3_bridge_queue.sh`, and 14 new tests (47 + 2 tests of the trainer and encoder files pass; ruff clean). A real-model smoke test on 48 chains precedes the queue.
  (Time stamps of this entry: it was first written with the guessed time 13:25 and the interim reading as 13:15; the clock said 13:07 when it was written, so both were corrected in place at 13:07, before any run of these arms existed.)

* 2026-12-09 13:12, **RESULT: agent arm (Clarification 5), both variants, as registered.** Qwen3-14B (snapshot 40c06982...), greedy, one decision per distinct sequence (673) applied to the 1,916 test chains with a
  hit (code `d013`/`d017`; run 12:07-12:20; scored offline by `p3_agent_eval.py score` on the per-chain table of `p3_score.py`). Full-length TM, unit = 30% cluster (490 units), paired bootstrap 10,000, sign-flip 200,000, ONE Holm family of
  the four tests. **DIRECT:** agent minus router -0.0252 [-0.0312, -0.0195], Holm 2e-5; agent minus always-engine -0.0008 [-0.0124, +0.0114], Holm 0.896. **REASON:** agent minus router -0.0185 [-0.0238, -0.0135], Holm 2e-5; agent minus
  always-engine +0.0059 [-0.0047, +0.0171], Holm 0.589. **Reading (fixed in advance): "an LLM decides better than the fitted router" does NOT hold in either variant; it is significantly worse.** For reference the router minus engine
  is +0.0244 per unit (U1). Behaviour (descriptive): the agent chose the template-completed model for 99.8% (DIRECT) and 87.1% (REASON) of the chains with a hit, the router for 44.4%; agreement with the router 44.5% and 48.3%;
  agreement with the sign of the true gain 64.7% and 66.7% against 67.9% for the router; the REASON variant failed to give a parseable decision on 8.6% of chains (these fall back to ENGINE by rule), DIRECT on 0%.
  **Faithfulness** of the explanations (every number quoted in the text found in the tool output): 97.8% (DIRECT) and 97.9% (REASON); 64.9% and 68.9% passed on the first try. Chain-level means (not the registered scale):
  agent 0.904 / 0.911, router 0.918, always-engine 0.818, always-template 0.904, oracle 0.923. **Plain reading:** the LLM over-trusts the retrieved template, as the S-ESM-T head does (interim); a six-feature regression
  is the better decider; the agent's value is the faithful explanation, not the decision. Tables: `$E/fold-recall/p3/agent/{DIRECT,REASON}/score/`.
* 2026-12-09 13:12, **RESULT: substitution test on the part-1 matched pairs (Amendment 4), engines ESMFold v1 and cf-ef2 (ESMFold2-fast-600m).** 3,300 inputs folded (ESMFold: WT 100, variant 400, site mask 400, control mask 1,200, shuffle 1,200;
  cf-ef2: variants and WT only; run 11:52-12:22, code `d013`); 200 pairs, 96 units after the unit correction (100 uncorrected), accuracy = share of pairs the readout orders correctly (chance 0.5; the no-effect null ties on all 200),
  unit-corrected, bootstrap 10,000, sign-flip 200,000, ONE Holm family of four primaries. **ESMFold:** local pLDDT change 0.775 [0.713, 0.834], WT-relative displacement 0.839 [0.781, 0.891], Holm 2e-5 each. **cf-ef2:** local pLDDT 0.819 [0.763, 0.871],
  WT-relative 0.787 [0.726, 0.844], Holm 2e-5 each. WT-relative minus local pLDDT: ESMFold +0.063 [-0.010, +0.138], p 0.110; cf-ef2 -0.031 [-0.104, +0.042], p 0.488. **Controls (ESMFold only):** the shuffled-residue accuracy is at chance, 0.498 [0.427, 0.569],
  and falls by 0.415 [-0.500, -0.328] from the real one; the site-mask contrast is +5.13 [3.95, 6.31] (Holm 1e-5); the noise floor (forced fp16 ESM branch) has a 95th percentile of 0.23 pLDDT and a maximum of 4.70 against a median effect of
  1.86, so a few items sit near the floor; repeat and padded settings are exactly 0 and below 0.006. **Registered verdict: "not decided" for both engines.** For ESMFold the WT-relative interval is above 0.5 with Holm p < 0.05, but its difference from the
  variant-only readout includes 0, so "reads the substitution" fails; the masking contrast excludes 0, so "composition only" fails; cf-ef2 has no controls (not run). In plain words: both engines rank the matched pairs well above chance and the signal
  disappears when the residues are shuffled, and the data do not say whether this is reading the substitution or a composition effect. cf-ef2 is not AlphaFold2 (the AF2 build failed) and its weights licence is unchecked. Tables: `$E/fold-recall/p3/struct/tables/`.

* 2026-12-09 13:14, **AFDB distillation pool built; the PDB+AFDB head arm is queued.** Work package A, run on the cluster 13:02-13:04 after the download completed (the archive `swissprot_pdb_v6.tar`, 28,580,050,944 bytes, sha256
  30873553b5f9fb5499be24ade2ec7f0fdbae570dda15237c2dbe1096ecda1eee, CC-BY-4.0 per alphafold.ebi.ac.uk, server date 24 Aug 2025; citation text still to add). **A deviation of the run, not of the design:** the first chain call (12:49) stopped at its
  `download` step because the header request (`curl -I`) returned exit 7 right after the file had finished writing; the file was already complete and checksummed, so the remaining steps (parse, filter, cluster, finalize) were started from a copy of
  the launcher without the download step (`afdb_chain_from_parse.sh`, in the work-package-A folder, 13:02). Counts (manifest `afdb_manifest.json`): 550,122 archive files; kept 215,848 (length 30-256 aa, standard residues, mean pLDDT >= 70; rejected
  318,215 by length and 16,059 by pLDDT); removed 23,434 candidates with a counted relative (mmseqs2 E <= 1e-3 and alignment covering >= 50% of the validation/test chain or of the candidate; 16,068 attributed to test chains, 7,366 to validation) leaving 192,414;
  one representative per 50% cluster (`-c 0.8 --cov-mode 0`): **33,372 chains**, length median 162 (quartiles 111-210), mean pLDDT 87.3, mean resolved share 0.862 (residues below pLDDT 70 are masked in the loss). The pool is NOT the 100,000 chains estimated
  in Clarification 6. Hashes: chains 3db26e0b2983b2711cbbfc128a3636dcd7e8209e150d57b6ac9547e28ccd7e90, coordinates 435f046fbe83e0c00ca799f919a8f542445f653b73eb562cdfe2b49ea96766e3, accession list bf0262e5b08f5f805f22c8510924fac11b46d887f793b0c6d0abcaa454cf238b.
  **G1 for this pool:** 6,391 + 33,372 = 39,763 training chains, above the 8,000 of the 10:45 gate, so arms trained on PDB+AFDB meet the registered size; the PDB-only arms stay labelled "below the registered size". **Templates for the AFDB queries:**
  `p3_train_templates.py --no-date-rule --afdb-only` (13:13, exit 0) wrote `templates/train_hits_nodate_afdb.csv` (33,372 queries) against the unreduced PDB pool. **Queued (13:14):** S-ESM-T on PDB+AFDB with test predictions in the modes REAL, OFF, SHUFFLED
  and the residue-shuffle pass (launcher `cluster/p3_afdb_queue.sh`, not part of the frozen folder `d018`; one seed 20261209, 8 epochs, same recipe), the cheap arm that R6 needs. **Not queued, on purpose:** S-LLM-T-x2 on PDB+AFDB (registered as step 4): at the measured 1,240
  residues/s it costs about 1.4 GPU hours per epoch on 39,763 chains, about 11 h for 8 epochs, on a GPU that already runs two LLM arms; I decide after the PDB-only LLM arms have finished whether to run it with fewer epochs (at most 8 is registered) and will log it before it starts.

* 2026-12-09 13:52, **CLARIFICATION 7: the remaining arms are spread over the author's four batch jobs; nothing about any arm changes.** The author asked (about 13:40, from the clock of the first `<job-status>`) to use all their jobs. `<job-status>` showed <job-1> (<node-1>, RTX PRO 6000 96 GB, ends 10 Dec 17:40),
  <job-2> (<node-2>, L40S 46 GB, ends 10 Dec 13:42) and <job-3> and <job-4> (<node-3>, one L40S 46 GB each, end 13 Dec 11:00), the three L40S with no process on them. Probe: the shared storage, the training environment (torch 2.14.1 + cu130, driver 580.178) and the
  internet are available on them. **Why not just add GPUs:** the <node-1> GPU was already full: the PDB+AFDB head run (13:18) died with a CUDA out-of-memory error because the S-LLM run keeps 46 GB reserved (28.6 GB peak allocated) beside the distractor run, so that run is relaunched.
  **Moves (same code, seed 20261209, recipe, kill criteria and tests as registered):** the two queue shells of Amendments 3 and 5 on <node-1> (pids 1125478 and 1284055, command lines checked) were stopped at 13:48 so that they would not start arms that now run elsewhere; the training
  and prediction processes they had started were not touched (S-LLM-T-x2 at epoch 5 of 8, the S-ESM-D predictions). Each arm now runs through `cluster/p3_arm.sh` (idempotent: waits for a process that is already working on the run, trains unless the run is done, writes only the
  missing prediction tables, then the residue-shuffle pass; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`), from the frozen folder `$CODE/fold_recall_d019` (hash of the sorted file hashes of src/, scripts/ and cluster/: b2bb47e8ab365d98; src/ and scripts/ alone:
  5c7b02a130e9c8c8, identical to `d018`; only `cluster/` gained `p3_arm.sh` and `p3_afdb_queue.sh`). **Where:** <node-1>: S-LLM-T-x2 (continues) then S-LLM-T-x2-random; and, in a second chain, the S-ESM-D predictions then S-ESM-T on PDB+AFDB. <node-2>: S-LLM-T-x1.
  <node-3> (job <job-3>): S-LLME-T-x2. <node-3> (job <job-4>): S-LLME-T-x2-random. The launcher chains are `chain_*.sh` in the author's home on the cluster (each only calls `p3_arm.sh` with the arguments above). L40S nodes carry the model weights as byte-identical copies of the
  <node-1> cache (OLMo-2-1124-7B snapshot 7df9a825..., ESM-2 650M; sizes checked, no dangling links); an L40S has about half the compute of the <node-1> GPU, so epochs there take longer but the numbers of an arm do not depend on the node (bf16, fixed seed; not asserted bit-for-bit).
  **Two incidents, both before any epoch of the affected arm:** (1) the out-of-memory death of the PDB+AFDB head run (above); (2) the second bridge arm on <node-3> died at start (13:50) with a file-replace error because two processes on one node filled the same missing entries of the
  node-local ESM feature cache at the same moment (the temporary file name is not unique per process); the cache was already complete (6,701 files), the arm was relaunched at 13:52 and nothing partial is ever read (files appear by atomic rename). The code is not changed (that would
  need a new freeze); do not start two arms that need uncached ESM features at once on one node. **Order of the S-ESM-D tables:** its three template modes were predicted before the stop; its residue-shuffle pass runs from the new chain.

* 2026-12-09 13:52, **CLARIFICATION 8: S-LLM-T-x2 on PDB+AFDB is queued, with 3 epochs.** The 13:14 entry left it unqueued for lack of GPU time; with four jobs in use it fits. It is step 4 of the order of Amendment 3 (registered: "at most 8 epochs", so 3 is within the
  registration) and its recipe is that of S-LLM-T-x2 (pool = PDB + the 33,372 AFDB chains, AFDB chains trained with their own template hits `train_hits_nodate_afdb.csv`, template channel zeroed on 50% of chains, seed 20261209, checkpoint = best validation long-range contact precision). It runs on
  <node-1> behind the PDB-only chain (`chain_<node-1>_afdb_llm.sh` waits for `chain_<node-1>_llm.sh` to end, then calls `p3_arm.sh ... pdb+afdb S-LLM-T-x2 ... --epochs 3`); 3 epochs are 7,458 steps against 3,200 for the PDB-only arm, so the comparison with the PDB-only arm is a comparison of two
  recipes with a different number of epochs and of steps and is reported as such. At 1.4 GPU hours per epoch (Blackwell GPU, estimate) it ends in the evening of 9 Dec. **Not queued:** a bridged-LLM arm on PDB+AFDB (not registered); I decide after the B-family results exist.
  Estimated ends of the arms now running (INFERRED from the measured step times, a few hours of margin): S-ESM-D tables done; S-ESM-T PDB+AFDB about 14:45; S-LLM-T-x2 about 15:00 plus predictions; S-LLM-T-x1 about 15:30; both bridged arms about 19:00 to 20:00; S-LLM-T-x2-random about 18:00;
  S-LLM-T-x2 on PDB+AFDB about 23:00 to 01:00. The deadline of Amendment 3 (all training ends by 10 Dec 13:00) is met with margin.

* 2026-12-09 13:53, **RESULT: family D (the distractor-trained head S-ESM-D against S-ESM-T), as registered in Amendment 5.** Test chains, unit = 30% cluster, full-length TM, bootstrap 10,000, sign-flip 200,000, one Holm family of its own per subset (both arms are final, so this
  family is not recomputed; the R+U family and family B are computed when their arms exist). Analysis `p3_analyze_arms.py` run on the cluster from `d019` (output `p3/arms_interim2/`). **D1 (chains with a hit; wrong-content template):** S-ESM-D 0.565 against S-ESM-T 0.218, difference +0.347 [0.328, 0.367], Holm 1.5e-5.
  **D2 (real template):** 0.847 against 0.855, difference -0.0076 [-0.0116, -0.0038], Holm 7.5e-5. **D3 (no template; reading):** all chains +0.0026 [-0.0006, +0.0059], Holm 0.115; chains without a hit -0.0043 [-0.0109, +0.0021], Holm 0.200. **D4 (recall gain of S-ESM-D, real minus off):** 0.847 minus 0.637 = +0.210 [0.191, 0.229], Holm 1.5e-5.
  **Readings, fixed in advance: "the folder learns to distrust wrong content" HOLDS (lower bound of D1 0.328 >= 0.10 and D4 > 0, Holm < 0.05); "robustness costs no recall" HOLDS (lower bound of D2 -0.0116 > -0.03).** In plain words: with the same real-template behaviour (0.847 against 0.855 TM, a statistically clear loss of 0.008)
  the distractor-trained head no longer collapses when the template has the wrong content. It does not fully ignore it: with a wrong-content template it scores 0.565, still 0.072 below its own no-template score (0.637), while the head trained on real templates only falls to 0.218, 0.414 below its no-template score. Reading of the sequence is unchanged
  (D3 null) and the residue shuffle still removes 0.417 [0.401, 0.434] of TM (S-ESM-T: 0.411). Caveat: the test-time wrong content is made by the same procedure as the training distractors (an unrelated donor of similar length and another 30% cluster, the claimed identity kept), so this is robustness to that kind of wrong content, not to every kind; one seed per arm.

* 2026-12-09 16:17, **AMENDMENT 6: part 4, LMFold, a sequence-only folding trunk (OLMo-2 over frozen ESM-2 vectors). Registered before any run of it; one Holm family of its own (P4).** **Why.** The author's direction (9 Dec, about 14:30 and 15:50): a template given to the model is not
  a fair way to show that an LLM can fold, so the headline model of part 3 must receive the sequence only: no MSA, no template, no retrieved structure, at training and at prediction. The template arms already registered (Amendments 2 to 5) keep running unchanged as the
  RECALL analysis (how much of the score is copying); this amendment adds the model that cannot copy. CLARIFICATION 8 (S-LLM-T-x2 on PDB+AFDB, 3 epochs) is CANCELLED (the chain `chain_<node-1>_afdb_llm.sh` was never started: <node-1> is used for the arms below); no other
  registered arm is touched. **Design source.** The strategy of RumiFold (Lu, Bau, Jin, arXiv 2611.29444), read first-hand (PDF pages 1 to 14 and 17 to 24; Eq. 1 bridge, bidirectional folding passes with one recycling step, one linear frame head, FAPE + bond + clash loss, LoRA on a frozen
  base). It is not run and nothing of it is reused: LMFold is rebuilt from scratch with OLMo-2 and ESM-2 and differs from it in the points listed in `docs/p4/DESIGN.md` (no question pass; OLMo-2-1124-7B with LoRA r64 on one 46 GB GPU instead of Qwen3-8B with r256 on 8 A100; ESM-2 650M
  instead of ESM-C 6B; 39,763 training chains of 30 to 256 residues instead of 1.6 million assemblies; no function or QA stage). Absolute numbers are therefore NOT comparable with RumiFold's. **Model (code `lmfold.py`, `lmfold_llm.py`; frozen copy `d020`).** Residues -> frozen ESM-2 650M last-layer vectors
  -> bridge (LayerNorm, Linear, GELU, Linear, parameter-free LayerNorm, learned scale initialised at the RMS of OLMo's input embeddings) that REPLACES the residue token embeddings (the prompt words keep theirs; the letters are never seen) -> OLMo-2 read BIDIRECTIONALLY (a 4D additive mask lets every real token
  see every real token; asserted at the start of every run by changing the last residue and requiring the first residue's state to move) -> pass 1 without gradient, recycled into pass 2 as h0 + lambda tanh(g) LN(s1) (g = 0 at the start, so training begins as one pass) -> one linear head (LayerNorm + Linear to 9 numbers per residue:
  a position and two vectors, Gram-Schmidt to a rotation) -> N, CA, C. Loss: FAPE over all ordered residue pairs and the three atoms (clamp 10 A, a tenth of the excess kept) + 0.5 bond (C to N of the next residue) + 0.01 clash; unresolved residues (and AFDB residues below pLDDT 70) are masked. **Arms.** P4-LLM (pretrained base);
  P4-LLM-R (the same architecture, base weights re-initialised from the seed: the text-pretraining control; the base is frozen in both, only LoRA, bridge, gate and head train, identical budget); P4-SCR (no LLM: a 12-layer, d 1024 transformer trained from scratch on the same ESM-2 vectors with the same bridge-style input projection, gate, head, loss and data; its learning rate is chosen on VALIDATION
  among 1e-4, 3e-4 and 1e-3 so that the baseline is not run at one arbitrary setting; only the chosen one is scored on test). **Data (all from the part-3 files; no new filtering).** Training: the PDB pool (6,391 chains, released up to 2023-12-31) + the AFDB distillation pool (33,372 chains; its candidates with a counted relative of a validation or test chain were removed, entry of 13:14) = 39,763 chains;
  validation: 310 chains (2024), used for the epoch and for the P4-SCR rate only; test: 2,173 chains of 490 units (released from 2025-01-01), read once per arm. Backbone atoms from `p3/bb/` (sha256 in the 15:00 entry of the memory file; CA slice equals the part-3 C-alpha arrays, 0 mismatches). **Recipe (fixed, not searched):** AdamW; LoRA lr 1e-4 (no weight decay);
  bridge, gate and head 5e-4 with weight decay 0.01; 3% warm-up then cosine to 10%; gradient clipping 1.0; 16 chains per step grouped by length; bf16 base, fp32 LoRA/bridge/head; seed 20261209; LoRA r 64, alpha 128, dropout 0 (the two passes must see the same weights). **Epochs:** 6 for P4-LLM and P4-LLM-R (the same number for both), or 4 for both
  if the measured time of one epoch of P4-LLM on 39,763 chains exceeds 2.5 hours (decided once, from the smoke run, before the real runs start; at most 8 is the limit of Amendment 3). The epoch is the one with the best validation full-length TM-score (C-alpha trace). **Tests (family P4; unit = 30% cluster of the test chains, unit means, full-length TM; bootstrap 10,000 over units for the interval,
  sign-flip 200,000 for the p-value, Holm over the three):** P1 P4-LLM minus P4-LLM-R (does text pretraining help); P2 P4-LLM minus P4-SCR (does the LLM trunk beat a trunk trained from scratch on the same vectors); P3 P4-LLM on the real sequence minus P4-LLM on the residue-shuffled sequence (composition kept, shuffle seeded by [0, index]; is the order read). **Readings, fixed in advance:**
  "text pretraining helps" holds iff the lower bound of P1 is above 0 with Holm < 0.05 and the difference is at least 0.02 TM; "the LLM trunk beats a from-scratch trunk" holds iff the lower bound of P2 is above 0 with Holm < 0.05; "the model reads the sequence" holds iff the lower bound of P3 is at least 0.05. Anything else is reported as "not decided" or as the negative it is, with the relative size.
  **Reported, not tested:** by relatedness stratum as in R1 to R7 (the stratum with no relative in the training pool is the one that matters for the question of recall against folding); ESMFold (the reference above us, `p3/esmfold_test.npz`) and the part-3 no-template ESM-2 head (S-ESM-T, template off) side by side with intervals; seconds per chain and peak GPU memory; the validation curves.
  **Kill and stop rules:** a non-finite loss stops the arm; if the validation TM-full of P4-LLM is below 0.20 after epoch 2 the run is stopped and the cause is diagnosed and logged (never tuned on test). One seed per arm (stated, no seed hedges in the claims). **Compute.** P4-LLM on <node-2> (job <job-2>, ends 10 Dec 13:42); P4-LLM-R and the P4-SCR rates on <node-1> (job <job-1>, ends 10 Dec 17:40) beside the
  running template arm; ESM-2 vectors of all 42,000 chains are computed once into the shared cache `$E/fold-recall/p4/feats` (`p4_features.py`; the file-replace race of Clarification 7 is fixed in `d020` by a per-process temporary name). **Stage 2, announced and not registered here:** an implicit transfer operator head (Schreiner, Winther, Olsson, NeurIPS 2023) on the states of this trunk, with its own Amendment 7 written BEFORE any
  dynamics data is read. Prior art to cite there and not to claim: PLaTITO (Antoniadis et al. 2026, ESM-C embeddings, a starting structure as input) and ProTDyn (ICLR 2026).
  **Frozen code and smoke.** `$CODE/fold_recall_d020` (203 files, made read-only; sha256 of the sorted file hashes of src/, scripts/ and cluster/: c24b9e11de268fcd; src/ and scripts/ alone: 426240430f5256f3; the method is `find ... | sort | xargs sha256sum | sha256sum`, so it is not comparable with the hashes of d018 and d019).
  Smoke run on <node-2> (16:14 to 16:17, flagged `smoke`: 96 training chains, 16 validation chains, 6 steps; no number of it is used for any claim): the bidirectional guard passed on the real model with transformers 5.27 (the first residue's state moved by 5.25 when the last residue changed); 182.0 M trainable parameters; about 1,300 residues/s on one L40S, which is about 1.4 hours per epoch
  of 39,763 chains (INFERRED: about 6.5 million residues per epoch, not counted); the validation TM-full computed inside the trainer and by `p4_predict.py` on the same 16 chains agree (0.1590 and 0.1590), peak GPU memory of prediction 17.7 GB. **By the epoch rule above (1.4 h is not above 2.5 h) both LLM arms train for 6 epochs.**

* 2026-12-09 16:25, **LAUNCH of the part-4 arms of Amendment 6 (nothing about them changes).** The shared ESM-2 feature cache was complete at about 16:23 (42,246 chains, `$E/fold-recall/p4/feats/DONE.json`; the job ran on <node-2> from 16:18). The three chains were started at 16:18 and waited for it (`cluster/p4_arm.sh`, `cluster/p4_scr.sh`, launchers `~/p4_launch/*.sh`, logs `$E/fold-recall/p4/logs/`),
  code `d020`. Checked at 16:24 from the logs: P4-LLM (<node-2>, job <job-2>) and P4-LLM-R (<node-1>, job <job-1>) each print 182.0 M trainable parameters and 14,916 steps for 6 epochs (2,486 per epoch); the bidirectional guard passed on both (the first residue's state moved by 1.82 in P4-LLM-R; the pretrained run printed its value above the log tail I read);
  P4-SCR (<node-1>, learning rate 1e-4 first) runs at 5,000 to 9,000 residues/s. First losses (FAPE term about 10 to 11 at the start) are not read as evidence of anything. **Speed:** P4-LLM about 1,100 to 1,400 residues/s on the L40S, which puts its end at about 01:00 on 10 Dec (INFERRED from the first 40 steps, 14,916 steps at about 2 s); the <node-1> arms share the GPU with the running template arm
  S-LLM-T-x2-random and with each other, so their end is not estimated yet and will be logged when two epochs have finished. The deadline that matters is the end of the jobs (<node-2> 10 Dec 13:42, <node-1> 10 Dec 17:40).

* 2026-12-09 16:33, **WITHDRAWAL of the "Stage 2" announced in Amendment 6 (an implicit transfer operator head on the trunk).** The author's direction (9 Dec, a message between my 16:26 status and 16:33): the extra deep-learning element must follow from the goal (an approach to train an LLM to fold by reasoning well), not be added for its own sake; ITO was only an example, and a dynamics head does not serve that goal.
  What had been done before the stop, for the record: an agent wrote a module and a toy test for the operator (`lmfold_ito.py`, `tests/test_lmfold_ito.py`; its slow toy validation was RED against its own 15% tolerance, never accepted), and another agent started a public-data pipeline (ATLAS, CC BY-NC 4.0; `scripts/p4_build_md.py`, `tests/test_p4_md.py`) and downloaded 10 trial chains (about 0.3 GB), which were
  deleted again; no trajectory was analysed, no model was trained on them, and nothing of another project or of any collaborator was touched. Both agents were stopped; the files are moved to `docs/p4/parked/` (not part of `src/`, `tests/` or `scripts/`) and nothing of them is used. Amendment 6 itself (arms P4-LLM, P4-LLM-R, P4-SCR, family P1 to P3) is unchanged and running.
  **What replaces it, to be registered as Amendment 7 BEFORE any run of it:** a verifiable structural rationale ("fold notes") that the LLM writes from the sequence and that the fold is then conditioned on; the design is in `docs/p4/DESIGN.md`.

* 2026-12-09 16:47, **STAGE 2 (fold notes) IS POSTPONED by the author's instruction: "first just make it work like RumiFold for protein structure prediction; later we worry about the rationalization part".** Nothing of stage 2 is registered (no Amendment 7), launched or deployed to the cluster except the extractor's outputs (`$E/fold-recall/p4/notes/`: notes for the 42,246 chains and the validation of the secondary-structure assignment against the deposited
  annotation on 400 training chains, median per-chain Q3 0.911; these files are data derived from the true training/validation/test backbones by `notes.py` and are not read by any running job). The code that exists in the working tree and is NOT used by any running or frozen job: `src/foldrecall/notes.py` (+ `tests/test_notes.py`), `lmfold_notes.py`, `scripts/p4_build_notes.py`, `p4_notes_train.py`,
  `p4_notes_predict.py`, `p4_notes_analyze.py` with their tests (all pass on CPU with a tiny model). Priority now: stage 1 (Amendment 6) must work like RumiFold; the headline question is how far a LoRA-adapted OLMo over frozen ESM-2 vectors gets on the 2025 test set, with ESMFold as the reference above it. **A lever not in Amendment 6:** RumiFold trains on about 1.6 million PDB and AFDB assemblies;
  ours is 39,763 chains, and the P4 arms learn slowly (first validation scores: P4-SCR 0.267 TM after epoch 1; the LLM arms had not finished an epoch at 16:45). The AFDB pool of 33,372 chains is the 50%-identity representatives of 192,414 candidates that already passed the leakage filter; a pool of the 90%-identity representatives (a few times larger, same filter, same source, same pLDDT rule) is being built
  (`$E/fold-recall/p3/afdb_big/`, backbones `p3/bb/coords_bb_afdb_big.npz`). Whether and how it is used (an arm "P4-LLM-B" on PDB + that pool, trained in pseudo-epochs, selected on validation, scored once on test) will be registered as Amendment 6a BEFORE the arm starts; the registered arms of Amendment 6 keep running unchanged.

* 2026-12-09 16:58, **AMENDMENT 6b (written BEFORE any test prediction of any part-4 arm exists; no test number has been computed): the 30%-identity subset is the headline, and the epoch is chosen on it.** Why: the test split is a temporal split, not an identity split. By the part-3 strata (best hit with E <= 1e-3 and query coverage >= 0.5 against the training chains), 1,534 of 2,173 test chains (70.6%) have a training relative at >= 90% identity, 150 at 50-90%, 142 at 30-50%, 90 at < 30% and 257 have no hit ("novel"); by unit (RCSB 30% cluster `c30`) 490 units, of which 339 chains lie in units
  whose most related member is "novel" or "< 30%" (`unit_stratum`). A mean TM-score over all test chains therefore mostly measures how well an arm recalls near-duplicates of its training set, which is not what a sequence-only folding claim needs. The `c30` clusters stay what they were, the statistical unit of the bootstrap; they are NOT a train/test separation.
  **Rules (replace nothing of Amendment 6 except where stated):** (1) **Primary subset "le30":** the test (and validation) chains whose unit has `unit_stratum` in {novel, < 30%}. Every headline number, every reading and the Holm family of Amendment 6 are computed on "le30" (`scripts/p4_analyze.py` as rewritten at 16:40: subsets "le30" and "all", Holm per subset). The all-chains numbers and the per-stratum table are reported beside it as descriptive, never as the claim. Wherever the text says "the test set" about LMFold it will say which subset.
  (2) **Strict check, reported beside it:** `scripts/p4_strict30.py` searches the validation and test chains (mmseqs2 `-s 7.5 -e 1e-3 --max-seqs 1000`) against the 6,391 PDB training chains AND all 192,414 leakage-filtered AFDB candidates (a superset of every AFDB pool any arm can train on), WITHOUT the coverage condition of the part-3 strata. A chain passes ("le30_strict") if it has no hit of >= 30 aligned residues at >= 30% identity; a unit passes only if every member passes. The strict subset is reported as a second table with the same analysis; if its conclusion differs from "le30" the text states both.
  (3) **Epoch selection on the validation subset:** the trainer's `best_epoch` is the epoch with the best mean TM-full over all 310 validation chains, of which 152 have a training relative at >= 90%. For every arm the epoch used for every test number is instead the one chosen by `scripts/p4_select_epoch.py` on the 82 validation chains of the "le30" subset (highest mean TM-full; ties go to the earlier epoch), computed from the saved epoch checkpoints; the test split is never read by it. `cluster/p4_arm.sh` of `d020` writes test predictions automatically at the trainer's best epoch BEFORE this selection runs.
  Those files are produced by a deterministic procedure from a fixed rule, so they cannot carry a test-based choice; they are analysed only if the selected epoch equals that epoch. Otherwise the test predictions are redone with `--epoch N` into `p4/pred/<run>_sel/`, and the automatic ones are kept unanalysed and named as such in the manifest (`p4/INDEX.md`). (3b) **The learning rate of P4-SCR is chosen the same way:** among its three runs (1e-4, 3e-4, 1e-3) and their epochs, the pair with the highest mean TM-full on the validation chains of the "le30" subset (ties to the lower rate, then the earlier epoch), instead of the best all-validation score used by `cluster/p4_scr.sh` of `d020`. Reason: a baseline must be tuned on the same criterion as the headline, otherwise a rate that recalls near-duplicates better could handicap it on the subset the claim rests on. The script of `d020` will write test predictions for the all-validation choice after the third rate finishes (about 21:00); like the other automatic files they are analysed only if they equal the choice of this rule, otherwise the pair of this rule is predicted with `--run-dir`/`--epoch` into its own folder. Written at 17:52, before any test prediction of any arm exists; the first run of the sweep (1e-4) had finished training and its validation curve was known (all-validation TM-full 0.27, 0.42, 0.55, 0.61, 0.63, 0.65 over its six epochs), the other two had not.
  (4) The stop rule, the recipe, the arms, the seed and the 6-epoch budget of Amendment 6 are unchanged.
  (5) **Honest limits of this check.** A search with mmseqs2 at E <= 1e-3 does not see every remote homologue (fold-level similarity below ~20% identity is invisible to any sequence search), so "le30" means "no detectable relative above 30%", not "a new fold". The AFDB pool was filtered against the validation and test chains at E <= 1e-3 and coverage >= 50% (Amendment 6, part-3 build); the strict check is the first one without the coverage condition, and the AFDB pool of an arm is re-checked against it before the arm is scored (any chain of the pool with a strict hit to a test chain is listed in the report; none is removed after the fact).
  **Code:** `scripts/p4_strict30.py` (+ `tests/test_p4_strict30.py`, 6 tests), `scripts/p4_select_epoch.py` (+ `tests/test_p4_select_epoch.py`, 2 tests); they run on the cluster from a new frozen folder (`d021`); `d020` and the running arms are not touched.

* 2026-12-09 17:04, **Execution record of Amendment 6b (inputs only: no model score of any arm exists or was read).** Code `d021` frozen at 17:02 (`$CODE/fold_recall_d021`, 206 files, read-only; sha256 of the sorted file hashes of src/, scripts/ and cluster/: 8adad94f5791e760; of src/ and scripts/ alone: 908e52fbceeeb2c7; the same method as d020). **Clarification:** `d021` was first frozen at 16:58 and deleted again at 17:02 because the first run of `p4_strict30.py` labelled every target "afdb": mmseqs2 reads the header `pdb|ID` as a database identifier and
  reports only `ID`, so the prefix test found no PDB target; the any-hit counts were not affected, only the source labels and the "PDB-only" flag. The prefixes are now `PDBTRAIN__` and `AFDB__`. The folder was re-frozen with the fix and the search re-run from scratch (mmseqs2, 2,483 queries, 198,805 targets = 6,391 PDB training chains + 192,414 leakage-filtered AFDB candidates, 4 threads on a <node-3> node, about 1 minute; `$E/fold-recall/p4/eval/strict30/`).
  **Result (a property of the benchmark, not of any model).** Test, 2,173 chains in 490 units: 326 chains have no hit of >= 30 aligned residues at >= 30% identity (E <= 1e-3, any coverage); counting a chain only if every member of its unit passes, **317 chains** are "strict 30%", against the 339 chains of the part-3 "le30" subset (252 "novel" + 87 "< 30%"), so the strict rule removes 22 chains (6.5%); 14 chains of "novel" units and 10 of "< 30%" units have a partial-coverage relative above 30%;
  2 chains of units that part 3 placed at 30-50% have none under this search (different alignment settings). AFDB candidates matter little: the PDB training chains alone would pass 331 chains instead of 326 (13 of 1,847 chains with a relative have their best one in AFDB). Validation, 310 chains in 278 units: 80 chains pass, 79 under the unit rule, against 82 in the part-3 "le30" subset (76 "novel" + 6 "< 30%"); 230 validation chains have a relative above 30%.
  The test split is therefore 70.6% >= 90%-identical chains, 15.6% (339) <= 30% by the part-3 rule and 14.6% (317) by the strict one. The strict table of the final analysis is built from `strict30_test.csv` (column `unit_le30_strict`); `strict30_afdb_relatives.txt` lists the 437 AFDB accessions with a hit, to audit the pool of any arm that trains on AFDB before it is scored (Amendment 6b, rule 5). **Pool audit:** 125 of these accessions are in the 50%-identity pool the running arms train on (0.37% of its 33,372 chains) and 283 in the 90%-identity pool of `afdb_big` (0.28% of 100,834); they are partial-coverage relatives (coverage < 50%) of validation or test chains, which is why the part-3 filter did not remove them.
  The strict subset is safe against them by construction (a test chain with a relative in ANY of the 192,414 candidates fails the strict rule); the part-3 "le30" subset may contain a few of the 24 chains concerned, which is disclosed with the table. The registered arms keep their pool unchanged; the pool of any arm registered later (Amendment 6a) excludes these accessions BEFORE its training starts.

* 2026-12-09 17:06, **AMENDMENT 6a (registered BEFORE the arm starts; nothing of it has run): arm P4-LLM-B, the same model on a larger and more diverse distillation pool at equal compute.** **Question:** does a 3x larger set of AFDB chains (the 90%-identity representatives instead of the 50%-identity ones) improve what the model folds on chains with no relative above 30% identity, when the number of steps, the share of PDB chains and everything else are unchanged? **Why this and not more steps:** RumiFold trains on about 1.6 million assemblies, ours on 39,763 chains; the only lever on data that is
  clean, already filtered against the test set and needs no new source is the AFDB pool (100,834 chains, `p3/afdb_big`, one per 90% cluster of the 192,414 leakage-filtered candidates, mean length 156, mean pLDDT 89.2, built 16:53 to 17:02 with the same rules as the 50% pool; its coordinates agree with `coords_afdb.npz` on the 32,717 chains they share, 0 mismatches). **Design (only these differ from P4-LLM):** (1) pool = the 6,391 PDB training chains + the 100,834 AFDB chains minus the 283 whose accession has a >= 30% identity hit to a validation or test chain in the strict check
  of Amendment 6b (100,551 AFDB chains; the list is built by `scripts/p4_pool_list.py` into `p4/eval/pool_B/train_chains.txt` with a manifest and sha256, and given to `p4_train.py --chain-list`); (2) every pseudo-epoch holds ALL 6,391 PDB chains plus 33,372 AFDB chains taken in turn from one seeded permutation (`--epoch-chains 39763 --pdb-every-epoch`; 39,763 is the size and the PDB share of an epoch of P4-LLM, so 6 pseudo-epochs are the same 14,916 steps and the same compute, and the AFDB chains seen are about two passes over the pool instead of six over 33,372).
  Everything else is the recipe of Amendment 6 (OLMo-2-1124-7B pretrained, LoRA r64, the same optimiser, seed 20261209, bidirectional guard, ESM-2 650M vectors from the shared cache). **Launch conditions, all of them:** (a) `p4/feats/DONE_afdb_big.json` exists (68,117 new chains' ESM-2 vectors; 41,591 already cached); (b) P4-LLM passed the stop rule of Amendment 6 (validation TM-full >= 0.20 after epoch 2), otherwise the arm does not start before the cause is found; (c) a GPU on which the arm fits next to what already runs there: free memory (nvidia-smi) of at least 1.3 times the peak of P4-LLM's first epoch (`peak_gpu_bytes` in `runs/P4-LLM/epoch_01/DONE`), and preferably a GPU that is not shared with a training run, since a shared GPU slows both (at 17:08 the four GPUs hold 20 GB of 46 on <node-2>, 58 of 98 on <node-1> and 30 of 46 on each <node-3> job; the part-3 template arms on <node-3> are expected to end about 19:00 to 20:00); the first version of this condition said 40 GB, written before the memory of the running arms was read; (d) code frozen as a new folder `d022` (d021 plus the options `--pdb-every-epoch` and the list script, the same trainer otherwise; hash recorded here before the start).
  **Selection and test:** the epoch is chosen by Amendment 6b (validation chains with no relative above 30%); the test set is scored once, and the arm is not scored on test by anything else. **Reading:** one planned comparison, P4-LLM-B against P4-LLM, paired over units on the "le30" subset (sign-flip over units, 200,000 permutations), in its own family of ONE test (alpha 0.05, not merged into the Holm family of Amendment 6, which keeps its arms unchanged); the all-chain and per-stratum numbers are reported beside it. **Which model is "LMFold" in the text:** the one of P4-LLM and P4-LLM-B with the higher validation TM-full on the "le30" subset at its selected epoch (decided before the test split is read); both are always reported.
  A pool-level audit (rule 5 of Amendment 6b) is part of the manifest: the 283 accessions are excluded before training and the exclusion is disclosed; the running arms of Amendment 6 train on the 50% pool that contains 125 of the 437 accessions (0.37% of its chains), unchanged.
  **Code freeze for 6a (17:07):** `$CODE/fold_recall_d022` (207 files, read-only; sha256 of the sorted file hashes of src/, scripts/ and cluster/: 191fbec2d8e11698; of src/ and scripts/ alone: aa2184f0e0add258). It differs from d021 by exactly two files: `scripts/p4_train.py` (the option `--pdb-every-epoch`, the fixed-composition pseudo-epochs and their test) and the new `scripts/p4_pool_list.py`.
  **Pool built and verified (17:13; condition (a) of 6a is met).** `p3/afdb_big/chains_afdb.csv` sha256 53649cdc5146463342edc1a28f54b7807ac21875a9b5a21dcf94541d6511db50 (100,834 chains; length median 156, quartiles 109 and 207, range 30 to 256; mean pLDDT median 91.2, quartiles 85.6 and 94.6, minimum 70); `p3/afdb_big/coords_afdb.npz` c3bdf16059283f3de7d10fa2206ddf0b6ff1d707648b5baf0d48012fd143259c; `p3/bb/coords_bb_afdb_big.npz` ccd3f48288c9ee4b12c41dd854a4e6db75e8f5a5f821fc844e1616c150f46029; accession list c121ac0ca25574f11206e5685cda74fe9b28fca6ee7e02631de36223d4e11df4.
  Checks by the build: 0 of the 23,434 removed accessions are in the pool; the C-alpha of the 32,717 chains shared with the 50% pool equal `coords_afdb.npz` exactly; the backbone verify has 0 mismatches over 100,834 chains; clustering at 90% identity (`-c 0.8 --cov-mode 0 -s 7.5`) gave 100,834 clusters over 192,414 sequences, so the cap of 150,000 did not apply. ESM-2 vectors: 68,117 new chains added to the shared cache (`p4/feats` 29 G to 42 G; `DONE_afdb_big.json`, 109,708 chains), about 13 minutes on <node-2> beside the running P4-LLM. The three scripts that built it (`p3_afdb_big_pool.py`, `p4_features.py`, `p4_build_backbone.py`) are byte-identical to their copies in `d022`; the launcher `bigpool_run.sh` was run from `$CODE/fold_recall_bigpool_scripts` and is now also in `cluster/` of the repository.
* 2026-12-09 18:00, **LAUNCH of P4-LLM-B (Amendment 6a) on job <job-3> (<node-3>), with one disclosed deviation from its launch conditions.** Condition (a) was met at 17:06 (features) and (d) at 17:07 (`d022`, `p4/eval/pool_B/train_chains.txt`, sha256 91183cd3888548c3f6923dca63aa5944ec72ca3b6ab8edf8c80c5c1242e0ca21, 106,942 chains = 6,391 PDB + 100,551 AFDB). Condition (c): the peak GPU memory of P4-LLM's first epoch was 19.19 GB (`runs/P4-LLM/epoch_01/DONE`), so 1.3 times is 24.9 GB; at 17:57 the part-3 arms of <node-3> had finished training and were only scoring (0% GPU utilisation, 16.9 GB used of 46.1 GB on each GPU), which leaves 29 GB and an idle GPU.
  **Deviation (b):** the stop rule was judged on epoch 1 instead of epoch 2: P4-LLM's validation TM-full after epoch 1 is 0.509 (2.5 times the 0.20 threshold of Amendment 6), so an epoch-2 value below 0.20 is not a realistic outcome; the arm is stopped if it happens (P4-LLM's epoch 2 is expected about 19:15). The reason for not waiting was to use a GPU that was idle for the next hour. Nothing about test data differs. Command: `TRAIN_ONLY=1 p4_arm.sh d022 P4-LLM P4-LLM-B --epochs 6 --pool pdb+afdb-big --epoch-chains 39763 --pdb-every-epoch --chain-list .../p4/eval/pool_B/train_chains.txt` (launcher `~/p4_launch/arm_llm_b.sh`, log `p4/logs/arm_P4-LLM-B.log`, run folder `p4/runs/P4-LLM-B`).
* 2026-12-09 19:12, **Code freeze `d023`** (`$CODE/fold_recall_d023`): d022 plus `scripts/p4_select_epoch.py` with output files named after the run (`epoch_selection_<run>.csv`, `selected_epoch_<run>.json`; in d022 they were named after the arm, so the three P4-SCR runs would have overwritten each other) and the option `--partial`, which scores the epochs finished so far of a run that is still training, writes `epoch_selection_<run>_partial.csv` and chooses nothing. It reads the validation split only and is used for monitoring (does the model fold unseen families?); the choice of Amendment 6b is made only with the final, non-partial run. d023 has 208 files, read-only; sha256 of the sorted file hashes of src/, scripts/ and cluster/: ef73b077b2c1a03a; of src/ and scripts/ alone: add198597e36bdab; it differs from d022 by exactly two files, that script and `cluster/bigpool_run.sh` (the launcher of the afdb_big build, copied into the repository at 17:13). P4-LLM's epoch-2 validation TM-full (all 310 chains) is 0.6360 (lDDT 0.5990), epoch 1 0.5090.
* 2026-12-09 19:57, **REGISTRATION of analysis SC (structural claims in the recorded answers); exploratory, written before any SC number exists.** Status: post hoc. The test items have been read by many earlier analyses, so nothing here is confirmatory. No new model call and no API spending: only the recorded answers of part 1 are used. What already exists on these fields and stays as reported: the wild-type Q3 and P@L/5 of arm M (effort high) and the "structure change" score (section 5 and its RESULT entry). Motivation: the models state a fold for the wild type that is far above chance (P@L/5 0.52/0.45/0.32 against 0.067), yet separate broken from tolerated variants poorly (0.63 to 0.71). SC asks whether the structure a model states contains the information needed to separate them, and whether its stability answer uses it.
  **SC1 (primary), own-contact rule.** For model m and a test pair of domain d with mutated positions p_brk and p_tol: take m's answer to the wild-type item of d (arm M, effort high, replicate 1) and its parsed contact list (registered parser: valid indices, separation of at least 12, deduplicated). The stated contact number of a position p is c(p) = the sum of the stated probabilities of the contacts that have an end within 2 residues of p. The rule calls the variant with the larger c "broken"; a pair scores 1, 0.5 (tie) or 0. A domain whose wild-type answer has no valid contact list scores 0.5 on its pairs and is counted. Sensitivity, shown beside and never replacing the primary: windows of 0 and 1 residue, and unweighted counts. Statistics as in section 6: accuracy over the 200 test pairs, bootstrap over the 96 corrected units (10,000 draws, seed 0). Per model: (i) the rule against 0.5 (unit-level sign-flip test); (ii) the rule minus the model's own p_fold pair accuracy on the same pairs (paired, unit-level). Family: the three (ii) tests, Holm. References computed the same way and shown beside: the same rule on the AlphaFold wild-type contact map (number of C-beta contacts with separation of at least 12 and an end within 2 residues of p), the burial rule and ESM-2 (existing numbers).
  **Reading rules for SC1, per model.** "The stated structure suffices and the stability answer does not use it" if (ii) is at least +0.10 with Holm p below 0.05. "The stated structure does not suffice" if the interval of the rule's accuracy includes 0.5. Anything else is "not decided". Every statement of SC1 carries this caveat: the rule is told which positions were mutated and the model was not, so a positive reading says the missing step is locating the substitution or applying what is stated, not that the model could have answered as asked.
  **SC2 (secondary), own-secondary-structure rule.** A position that the model's wild-type answer labels H or E counts as structured, C as not; the variant mutated at the structured position is called broken, ties 0.5; an invalid string scores 0.5 and is counted per model (about 37% of Sonnet's wild-type strings are invalid). Reference: the same rule on the DSSP string of the AlphaFold model.
  **SC3 (secondary), link between structural and stability accuracy.** Per model, the Spearman correlation over corrected units between the unit mean pair score (p_fold, arm M, effort high) and the unit mean P@L/5 of the wild-type answers; unit bootstrap interval; permutation p (10,000). Holm over the three models. The same with Q3 is descriptive. A positive association says the models are better where they state the fold better; it is not causal.
  **SC4 (secondary), does the stated structure react at the mutated site.** For each variant answer of arm M (effort high), d(p) = c(p) from that answer's own contact list minus c(p) from the model's wild-type answer, window 2. Pair statistic: d(broken) minus d(tolerated); mean over pairs, unit bootstrap interval, unit-level sign-flip test, Holm over the three models. Negative means fewer contacts are stated around the broken site. A pair lacking a valid list in any of its three answers is dropped and counted. Descriptive beside it: Q3 and P@L/5 of the variant answers against the wild-type reference, broken against tolerated.
  **SC5 (descriptive only, no tests).** SC1 repeated on arm L (effort low, the wild-type answer of arm L), on arm R (replicate 2, 56 domains) and on the open-weight verbal answers (`open_v1/*_V.jsonl`), each with the per-model rate of valid contact lists.
  **Not done.** No new prompt, no re-scoring of a registered part-1 outcome, no choice of window or weighting after seeing results (the primary is fixed above). Code freeze `d024` and its hashes are recorded when made.
* 2026-12-09 20:06, **AMENDMENT 7 (stage 2, fold notes): registered before any GPU run of the notes code.** User decision of 9 Dec, about 20:05 (question dialog): run the notes arm overnight, compared with fold-only at the same training budget, on validation. This lifts the postponement recorded above ("STAGE 2 IS POSTPONED") for the two arms below only. Design text: `docs/p4/DESIGN.md` (arms C/A/R, tests N1 to N4); the code was CPU-tested only.
  **Arms (one seed, 20261209).** Both warm-start from the same checkpoint: the epoch of the finished P4-LLM run selected by Amendment 6b (validation le30), passed with a new option `--init-epoch`; the sha256 of that `trainable.pt` is recorded at launch. **P4N-R**: the model writes the notes and folds seeing them (`p4_notes_train.py --arm P4N-R`, defaults: 2 epochs, 16 chains per step as 8 x 2, pool PDB 6,391 + AFDB 33,372, notes loss weight 1, true notes corrupted with probability 0.3 during training). **P4-LLM-C** (control): `p4_train.py --arm P4-LLM-C --init-from` the same checkpoint, 2 epochs, stage-1 recipe, no notes. **P4N-A** (notes loss present, fold does not see the notes) is not run tonight. Without it, R minus C cannot separate "the fold sees the notes" from "an auxiliary loss on the notes"; this is stated with every reading of N1, and A is run only if the user approves it.
  **Evaluation tonight is validation only; the test split is not read.** Every epoch of each arm is scored on the 310 validation chains; R in mode `gen` (its own greedy notes), the only mode that counts as a prediction. The epoch of each arm is chosen on the 82 le30 chains (highest mean TM-full, ties to the earlier epoch). **N1 (primary):** mean TM-full of R(`gen`) minus C over the 82 le30 validation chains at each arm's chosen epoch, paired by chain, bootstrap over c30 units (10,000 draws, seed 0), unit-level sign-flip test (200,000). Reading: "notes help" if the difference is at least +0.02 and its interval excludes 0; "notes hurt" if at most -0.02 and the interval excludes 0; otherwise "no difference shown". The epoch is chosen on the same 82 chains, so N1 is a development reading: both epochs of both arms are tabulated, and any claim needs the test split, read once under a separate registration after the user decides.
  **Descriptive, beside N1:** the same on all 310 chains; lDDT; the quality of R's own notes (share parsed, Q3, segment, pair and pack F1); mode `oracle` (true notes given), reported as a ceiling and never as a prediction; C against the chosen epoch of P4-LLM (what two more epochs give without notes). `bestof` and `donor` (N3, N4) are deferred.
  **Known differences between R and C (disclosed, not corrected):** a step of R is two length groups of 8 chains, a step of C one group of 16; R's sequences are longer by the notes (about 100 to 130 tokens); about 2,490 against 2,486 steps per epoch; R validates by generation.
  **Launch conditions.** (a) The code is frozen in a new deploy folder and its hashes recorded. (b) A GPU smoke test passes (640 training chains, 32 validation chains, warm start from an existing epoch of the still-running P4-LLM, outputs under `scratch/`; its scores are not results and are not reported as such): losses finite, the notes loss falls, generated notes parse, and peak memory leaves at least 10% of the target GPU free. (c) P4-LLM has finished and its epoch is chosen. (d) No arm is placed where its memory does not fit beside a running arm, and no stage-1 arm is stopped or delayed on purpose for this.

* 2026-12-09 21:51, **CODE FREEZE and RESULT of analysis SC (exploratory; registered 19:57).**

  **Freeze and conduct.** Code frozen in `$CODE/fold_recall_d024` (210 files; sha256 over the sorted per-file sha256 list `07009cd06c8a2fcd5cd1a3aaa28b04f6fac229958839fae5efc8012087188da2`; `src/foldrecall/structclaims.py` `13a1ba2aeedabd06b30b4756fca944f1bf2473564fc24151231eda6f78caa517`; `scripts/analyze_sc.py` `2bfb48956825260d9a63f6fdf37ee694669436bc5841eda366de83ebb5e322da`; both identical to the local files). The run log shows one completed run (20:08:51, exit 0); outputs in `$E/fold-recall/runs/results/sc_v1`, copied to `results/tables/sc_*.csv`. Disclosed: the implementing agent was stopped by the user before it reported, so the number of earlier attempts is not known from a report, only from the log; an independent read-only review of the code against the registration was done afterwards (21:50) and found no material deviation; 16 unit tests pass, ruff clean; the sanity gate reproduces the existing p_fold pair accuracies exactly (0 of 200 pairs differ per model) and the index check puts the best agreement at shift 0. Arm M effort "high" confirmed from the run manifest. One wording difference: SC4 was registered as a mean over pairs, and the CI and test are on unit-weighted means; the unit-weighted value is the one quoted.

  **SC1, primary (own contacts within 2 residues of the site, weighted; 200 pairs, 96 units).** Rule accuracy / own p_fold accuracy / difference (95% CI; Holm p): Fable 0.731 (0.668–0.793) / 0.715 / +0.016 (−0.070 to +0.104; 0.77); Opus 0.686 (0.617–0.754) / 0.629 / +0.057 (−0.036 to +0.151; 0.72); Sonnet 0.736 (0.674–0.797) / 0.686 / +0.050 (−0.039 to +0.138; 0.72). Ties 6 / 5 / 3 pairs; Sonnet has 2 pairs with no valid wild-type list (scored 0.5). All three rules are above 0.5 (p ≤ 1e-5). **Registered reading: "not decided" for all three models.**

  **SC1, registered sensitivity rows (not in the Holm family, p unadjusted).** Window 0 (contacts at the mutated residue itself): 0.875 (0.833–0.914) / 0.840 (0.792–0.885) / 0.837 (0.794–0.878); difference to own p_fold +0.160 (+0.091 to +0.228) / +0.211 (+0.137 to +0.286) / +0.151 (+0.081 to +0.223); ties 24 / 22 / 36 pairs, scored 0.5. Window 1: 0.804 / 0.787 / 0.799, differences +0.089 / +0.158 / +0.112. Window 2 unweighted: 0.728 / 0.671 / 0.724. References: the same rule on the AlphaFold wild-type contact map gives 0.644 (window 2), 0.765 (window 1), 0.844 (window 0; 0.797–0.885); burial rule 0.943; ESM-2 0.906. The window-2 primary was a weak choice of rule (it is weak on the true map as well); the window-0 pattern is the same in three models but is a sensitivity row, so it supports no reading here. It is taken to a separate registered replication (SC6 below).

  **SC2 (own secondary-structure rule).** 0.611 / 0.632 / 0.601, with 62% / 58% / 54% of scorable pairs tied and 1 / 5 / 37 domains with an invalid string; below the model's own answer for Fable (−0.104, p 0.004) and Sonnet (−0.086, p 0.026), level for Opus (+0.003). DSSP on the AlphaFold models gives 0.630. Nothing here.

  **SC3 (link between wild-type P@L/5 and pair score, unit level).** Spearman −0.06 (−0.27 to +0.14) / +0.06 (−0.15 to +0.25) / +0.06 (−0.14 to +0.25); Holm p 1.0 for each. No link shown.

  **SC4 (site reaction, window 2, unit-weighted).** d(broken) − d(tolerated): Fable −0.80 (−1.02 to −0.58), Opus −0.42 (−0.60 to −0.24), Sonnet −0.70 (−0.88 to −0.52; 190 pairs, 95 units, 10 pairs dropped for a missing list); Holm p ≤ 1.5e-5 each. Mean change at the site, broken vs tolerated variant: −0.90 vs −0.12, −0.46 vs −0.04, −0.70 vs −0.00 stated contacts. The stated contact list reacts to a breaking substitution and not to a tolerated one. Limit: this can follow from the model having already judged the variant broken; it is not evidence that the list is used to judge.

  **SC5 (descriptive, window 2).** Arm L 0.754 / 0.662 / 0.723; arm R 0.737 / 0.683 / 0.688 (56 units); open-weight models 0.48–0.57 with valid wild-type lists for 23%–100% of domains (missing lists scored 0.5, so these are diluted).

* 2026-12-09 21:51, **REGISTRATION of analysis SC6 (replication of the at-residue contact rule); written before any SC6 number exists.**

  **Origin, stated plainly.** The rule below was chosen after seeing the SC1 sensitivity rows on arm M. SC6 asks whether it holds on answers that have not been scored with it: SC5 scored arms L and R with window 2 only.

  **Rule.** As SC1, with window 0: c(p) = sum of the stated probabilities of the parsed wild-type contacts that have p as an end; the variant with the larger c is called broken; pair score 1 / 0.5 (tie) / 0; a missing or invalid wild-type list gives 0.5 and is counted.

  **Data.** Primary: arm L (`armL_r1`, effort low; the same 200 test pairs, 96 corrected units; three models). Secondary: arm R (`armR_r2`; 112 pairs, 56 units; three models). The wild-type list and the p_fold answers both come from the arm being scored.

  **Tests.** Per model: rule accuracy minus that arm's own p_fold pair accuracy, paired at unit level; bootstrap over units (10,000, seed 0); unit-level sign-flip. Holm over the three models within arm L (primary family) and, separately, within arm R (secondary family).

  **Reading rules.** "Replicates" if all three arm-L differences are ≥ +0.10 with Holm p < 0.05; "replicates in part" if one or two are; "does not replicate" if none is. Arm R is reported beside it with the same thresholds and its smaller n named.

  **Descriptive.** Per model and arm (M, L): the 2×2 table of rule right/wrong against own answer right/wrong, ties listed apart; tie rates; counts of missing lists; the AlphaFold-map window-0 reference (0.844) and the burial and ESM-2 rules beside every number.

  **Limits, stated with every SC6 number.** Same proteins and mutated positions as SC1: this is a replication across independent answers, not across proteins. The rule is told which position was mutated. A burial rule on the predicted structure (0.943) and ESM-2 (0.906) remain better predictors; the claim under test is only that a model's stated structure carries more than its own stability answer uses.

  **Conduct.** New code-freeze folder with hashes recorded; one run; no API calls.

* 2026-12-10 09:10, **AMENDMENT 8 (training extension to 12 epochs): registered before any P4 test score has been read.**

  **Why.** User decision (10 Dec, about 09:05). At epoch 6 every arm was still improving on validation (all 310 chains, TM-full, last-epoch gain): P4-LLM 0.7205 → 0.7323, P4-LLM-R 0.6801 → 0.6940, P4-LLM-B 0.7313 → 0.7420, P4-SCR-lr1e-4 0.632 → 0.646. No arm had converged at the registered budget.

  **State of the test set.** No P4 test score has been read: the automatic test predictions exist as files, and the registered test analysis has not been run. The agent doing the 6-epoch epoch selection was told at 09:10 to do validation-only work and to start no further test predictions.

  **What changes.** Every arm (P4-LLM, P4-LLM-R, P4-LLM-B, and P4-SCR at all three learning rates) is resumed from its own epoch-6 state (weights and optimizer state) for 6 further epochs, epochs 7–12. Same data, pool, batch, losses, seed stream and code path; the only change is the learning-rate schedule of the added epochs: a second cycle of the same shape as the first (3% warm-up, cosine to 10% of the base rate) over the 6 added epochs, i.e. cosine with one warm restart. All arms get the same schedule, so they stay matched to each other.

  **Selection and scoring.** Unchanged in form, extended in range: the epoch of each run is chosen on the 82 le30 validation chains over epochs 1–12 (Amendment 6b); rule 3b is applied to the extended P4-SCR runs; the LMFold decision (P4-LLM vs P4-LLM-B) is made on validation le30 on the extended runs. The test set is scored once, after the extension, by the registered analysis (families, Holm, le30 primary, strict table) without change. The 6-epoch state is reported on validation only.

  **Disclosed.** (1) The budget was extended after seeing the 6-epoch validation curves; validation is development data, so this is allowed, and it is stated. (2) Two cosine cycles of 6 epochs are not the same as one 12-epoch cosine; the result is described as "12 epochs, cosine with one warm restart". (3) One seed per arm, as before. (4) A further extension would need a new amendment written before any test score is read.

  **Launch conditions.** (a) The resume code is the stage-1 training code plus the schedule/resume change only, frozen in a new deploy folder with hashes recorded; the unreviewed stage-2 edits of 9 Dec are not in the training path. (b) Each run's pre-extension state (`state.pt`, `training_summary.json`, `train_log.jsonl`) is backed up before the resume; epoch folders 1–6 are not modified. (c) A resume smoke test passes: the training loss in the first steps after the resume is in line with the end of epoch 6, and the rate follows the registered second cycle.

* 2026-12-10 09:23, **RECORD: the notes arm (Amendment 7) was cancelled; code freeze d026 for the extension (Amendment 8).**

  **Amendment 7 not executed.** The user cancelled the stage-2 fold-notes arm on 9 Dec (~22:30) as part of winding the project down. Only a smoke test had been run (`$Q/scratch/notes_smoke`); its launcher chain was armed on the frontend at 22:09 and killed at ~22:15 before any training step of the arm. No result of Amendment 7 exists and none is reported. Its leftovers (`$CODE/fold_recall_d025`, `~/p4_launch/notes_*.sh`) are not used by anything below. Analysis SC6 (registered 9 Dec 21:51) has also not been run.

  **Freeze d026.** `$CODE/fold_recall_d026` (read-only): 210 files plus `MANIFEST.sha256` (sha256 of the manifest `157d4be63d897a74d1090c17af9d6b92e945bca72577798d2f020ba5492900aa`). It is d024 with one file changed, `scripts/p4_train.py` (sha256 `283f896803c3174b79e3a4e1dbea329b0faa3f6fbd1b9de41131566584aa5c5c`), which adds `--extend-epochs`: for step s > 14,916 the learning rate is `lr_at(s − 14,916, 14,916)`, the first 14,916 steps are unchanged; the run must be finished at 6 epochs and match in arm, pool, chain list, seed, learning rates, base fingerprint and step counts or the resume refuses. It contains none of the stage-2 notes code. Unit tests `tests/test_p4_extend.py` pass locally.

  **Launch conditions (b) and (c).** Every run has `pre_extension/` with `state.pt`, `training_summary.json`, `train_log.jsonl` and `SHA256SUMS.txt`, verified with `cmp`. Resume smoke on a scratch copy of P4-SCR-lr1e-4 (50 steps, `$Q/scratch/extend_smoke`): resumed at step 14,917; mean loss of the first 50 steps of epoch 7 was 6.46 against 6.33 for the last 50 of epoch 6 (6.41 over all of epoch 6); learning rate 1e-5 at step 14,916, 2.237e-7 at 14,917, 1.1186e-5 at 14,966, as a second warm-up should give. Passed.

  **Launch condition (a), disclosed difference.** P4-LLM-B was trained from d022, whose training path is byte-identical to d024. P4-LLM, P4-LLM-R and the three P4-SCR runs were trained from d020, whose `scripts/p4_train.py` and `src/foldrecall/fold3_llm.py` are older than d024's: d024 adds options (`--pool pdb+afdb-big`, `--epoch-chains`, `--pdb-every-epoch`, `--chain-list`, the `--init-from` path) that the d020 arms do not use. So for those five runs the resume code is "the d024 training code plus the schedule change", not literally the code they were trained with. Decision (orchestrator, before any launch): use d026 for all six runs only if a run-level check shows the default path is the same, namely (i) identical logged losses over the first steps of a fresh P4-SCR run started from d020 and from d026 with the same arguments and seed, and (ii) identical batch index lists for epoch 1 and epoch 7. The outcome of the check is recorded in the next entry; if it fails, nothing is launched from d026 for those runs.

* 2026-12-10 09:27, **AMENDMENT 8 WITHDRAWN before launch (user decision); 6-epoch validation record; LMFold decision. No P4 test score has been read.**

  **Withdrawal.** On 10 Dec at about 09:27 the user decided to stop at the registered 6-epoch budget of Amendment 6 and not to run the extension of Amendment 8. No extension run was ever started; the run folders hold epochs 1–6 only, and `pre_extension/` is an untouched copy of the 6-epoch state. The decision was taken knowing the 6-epoch validation numbers below (development data) and no test number. Everything from here on follows Amendments 6, 6a and 6b as written: selection on the 82 le30 validation chains over epochs 1–6, the test set scored once. `d026`, `~/p4_launch/ext_run.sh` and the scratch folders of the checks are left unused.

  **Equivalence check of launch condition (a), for the record (moot after the withdrawal).** Fresh P4-SCR-lr1e-4 run, 40 steps, same L40S, from d020, from d026 and from d020 a second time (control). Batch order: identical in d020 and d026 for all 2,486 batches of epoch 1 and of epoch 7 (default pool, 39,763 chains). Losses: step 1 identical (11.882478713989258), then not bit-identical: d020 vs d026 7 of 40 steps identical, largest absolute difference 0.0040; d020 vs d020 (control) 9 of 40, largest 0.0060. The literal criterion (identical to printed precision) was therefore not met, by an amount no larger than the run-to-run noise of the same code on the same GPU; the agent stopped as instructed and nothing was launched.

  **Epoch selection (Amendment 6b rule 3), validation only, 10 Dec 09:05–09:22, `p4_select_epoch.py` from d023 (sha256 `dd36538f8c2f7171343398aa1701d51e02a4a0181d849b1ffe76f854d39b4542`; P4-SCR-lr1e-4 was selected earlier from d022, script sha256 `9305e288d8957b98ebd012414695b451a90985bb01fa130db7de5260138f30f0`).** Mean TM-full on the 82 le30 validation chains, epochs 1 to 6, one seed per run:

  | Run | 1 | 2 | 3 | 4 | 5 | 6 | Selected |
  |---|---|---|---|---|---|---|---|
  | P4-LLM | 0.4425 | 0.5216 | 0.5455 | 0.5527 | 0.5600 | 0.5620 | 6 |
  | P4-LLM-R | 0.2552 | 0.4140 | 0.4910 | 0.5075 | 0.5220 | 0.5281 | 6 |
  | P4-LLM-B | 0.4706 | 0.5362 | 0.5536 | 0.5666 | 0.5695 | 0.5693 | 5 |
  | P4-SCR-lr1e-4 | 0.2611 | 0.3509 | 0.4320 | 0.4642 | 0.4749 | 0.4837 | 6 |
  | P4-SCR-lr3e-4 | 0.2604 | 0.3088 | 0.3838 | 0.4275 | 0.4414 | 0.4494 | 6 |
  | P4-SCR-lr1e-3 | 0.1885 | 0.2067 | 0.2329 | 0.2583 | 0.2768 | 0.2919 | 6 |

  On all 310 validation chains the final-epoch TM-full is 0.7323 (P4-LLM), 0.6940 (P4-LLM-R), 0.742 (P4-LLM-B) and 0.646 (P4-SCR-lr1e-4). The trainer's all-validation best epoch is 6 for every run and differs from the le30 choice only for P4-LLM-B (epoch 5). Outputs: `$Q/p4/eval/epoch_selection/<run>/`.

  **Rule 3b.** The P4-SCR pair with the highest le30 validation TM-full is learning rate 1e-4 at epoch 6 (0.4837; 3e-4 0.4494; 1e-3 0.2919), the same as the all-validation choice already written in `P4-SCR_chosen_lr.txt`. P4-SCR in every test table is P4-SCR-lr1e-4 at epoch 6.

  **Which predictions are analysed (rule 3).** The automatic test predictions of P4-LLM, P4-LLM-R and P4-SCR-lr1e-4 were written at epoch 6, which equals the selected epoch, so they are the ones analysed. P4-LLM-B was trained with `TRAIN_ONLY=1` and has no test prediction; its predictions are made at the selected epoch 5.

  **LMFold decision (Amendment 6a, made here, before the test split is read).** P4-LLM-B at its selected epoch has 0.5695 on the le30 validation chains, P4-LLM 0.5620: B is higher by 0.0075 TM (1.3% relative, 82 chains, one seed, no interval; a small difference). By the registered rule "LMFold" in the text is **P4-LLM-B**; both are always reported. The Holm family of Amendment 6 (P1, P2, P3) keeps its arms: P4-LLM, P4-LLM-R, P4-SCR, and P4-LLM real against shuffled. P4-LLM-B against P4-LLM is the one-test family of Amendment 6a.

  **Open before the single test analysis.** `scripts/p4_analyze.py` (sha256 `bec16197cfe704f3524111b8454da55015f94889791d370978d118a49e10986a`, d021–d025) does not yet produce the strict-30% table of Amendment 6b rule 2 nor the one-test family of Amendment 6a. Both are registered analyses; they are added and tested on synthetic and validation inputs only, frozen in a new folder, and the freeze is recorded before the test split is scored.

* 2026-12-10 09:43, **CODE FREEZE d027 for the single test analysis of part 4; written BEFORE the test split is scored. No P4 test score has been computed or read.**

  **Freeze.** `$CODE/fold_recall_d027` (read-only, 211 files): d024 plus `scripts/p4_analyze.py` and `tests/test_p4_analyze.py`; `scripts/p4_train.py` is d024's (sha256 `72d118c8960e36c3121786e3261baeabde82442e5dcf46c70c8b3890eec5533b`), the withdrawn extension patch is not in it (kept locally in `wip_extend_2026-12-10/`). `MANIFEST.sha256` `75ed1398d596bece04a54e72daa3559eed1b118fc0f11129f3f7889d146f1390`; `p4_analyze.py` `5d6344d8965268325d96a96784b9f9d4dc74fe4666696c08f24ba624d4d99d54` (equal to the local file; diff against d024 read by the orchestrator); `p4_predict.py` `0ae3a3276801fd9d3f8666fa08a27a20674bae5129b77c6b0e2235a393e4f952`. The folder was built once, a file-name bug was found (below), and it was rebuilt before any output of the analysis was read; the first build ran only the P4-LLM-B prediction, with the unchanged `p4_predict.py`.

  **What changed in `p4_analyze.py` (+202/−29 lines; P1–P3, the Holm family per subset and the three readings are unchanged).** (a) The strict-30% subset of Amendment 6b rule 2, from `strict30_test.csv`; a unit passes only if every member passes, recomputed and refused if it disagrees with the file's `unit_le30_strict` column; it gets the same Holm family and the same readings, written beside le30. (b) The one-test family of Amendment 6a, P4-LLM-B minus P4-LLM on le30 (unit means, bootstrap 10,000, sign-flip 200,000 over units, alpha 0.05, outside the Holm family); the same difference on all chains, the strict subset and every stratum is written with an interval and no p-value. (c) An explicit prediction folder and epoch per arm; the epoch of every analysed file is read from its `meta.json` and checked against `selected_epoch_<run>.json`; the analysis refuses on a mismatch or on a missing or incomplete input. (d) `--split val` for a dry run, and a cost table (seconds per chain, peak GPU memory; "reported, not tested" in Amendment 6). (e) Bug fixed: the part-3 template-off head (S-ESM-T, a "reported, not tested" reference) was never read because the code looked for `pred_S-ESM-T_off_*.csv` while the files are named `pred_S-ESM_off_*.csv`. Tests: 15 in `tests/test_p4_analyze.py` (12 new: every-member rule, planted effect and null, B kept out of Holm, epoch-mismatch and missing-input refusals, validation split, the S-ESM file name) and 32 other part-4 tests pass.

  **Clarifications fixed here, before the scoring.** (1) The sign-flip p-values are two-sided, for P1–P3 as already coded and for the Amendment 6a test; the registration did not say. (2) Amendment 6a registers no reading sentence for P4-LLM-B against P4-LLM beyond alpha 0.05, so the result is reported as the difference, its interval and p, with its relative size; no directional claim is attached unless the interval excludes 0 and p < 0.05. (3) The analysis uses unit-weighted means (as registered); the epoch selection used chain means, so the validation le30 values differ slightly between the two (dry run below).

  **Predictions.** P4-LLM-B at its selected epoch 5, real sequence, validation and test: `$Q/p4/pred/P4-LLM-B_sel/` (job <job-3>, 09:31–09:37; its stdout is in a folder nobody read). No shuffled run for B (P3 is P4-LLM only). Inventory by counts only: every analysed file has 2,173 test rows and 310 validation rows, no missing id, no empty or NaN value, no duplicate; 339 le30 and 317 strict test chains. From the `meta.json` files the automatic files of P4-LLM (real and shuffled), P4-LLM-R and P4-SCR-lr1e-4 are at epoch 6 and B is at epoch 5, as selected.

  **Dry run on validation (d027, `$Q/p4/eval/analysis_dryrun_val/`).** All epoch checks pass. Chain means on le30 reproduce the selection table (P4-LLM 0.5620, P4-LLM-R 0.5282, P4-SCR 0.4837, P4-LLM-B 0.5695); unit-weighted means are 0.5644, 0.5305, 0.4867, 0.5732. P3 is not computed on validation (no shuffled validation files).

  **The single test run.** `~/p4_launch/final_analysis_test.sh`: `p2_run.sh d027 scripts/p4_analyze.py --split test --pred-root $Q/p4/pred --tables $Q/p3/results --out $Q/p4/eval/analysis_final_test --scr-lr 1e-4 --select-dir $Q/p4/eval/epoch_selection --strict30 $Q/p4/eval/strict30/strict30_test.csv --p3-pred $Q/p3/pred --arm P4-LLM=…/P4-LLM:6 --arm P4-LLM-R=…/P4-LLM-R:6 --arm P4-SCR=…/P4-SCR-lr1e-4:6 --arm P4-LLM-B=…/P4-LLM-B_sel:5`. It is run once; a crash before any table is written is fixed and disclosed, a completed run is never repeated.

* 2026-12-10 09:45, **RESULT of part 4 (LMFold), the single test analysis (Amendments 6, 6a, 6b). Scored once.**

  **Run.** `~/p4_launch/final_analysis_test.sh` from d027, job <job-3> (CPU), 10 Dec 09:43:19 to 09:43:33, exit 0, no refusal, warning or NaN. Outputs `$Q/p4/eval/analysis_final_test/` (made read-only), copied to `results/tables/p4_final/` with `SHA256SUMS.txt`. Every analysed file passed the epoch check (P4-LLM real and shuffled 6, P4-LLM-R 6, P4-SCR-lr1e-4 6, P4-LLM-B 5). Subsets, chains / units: le30 339 / 170, strict 317 / 156, all 2,173 / 490. Unit-weighted mean full-length TM-score; 95% bootstrap intervals over units; one seed per arm.

  **Registered tests (le30 is the claim; strict beside it; all chains descriptive).** Every raw p is 5e-06, the smallest value 200,000 sign-flips can give, so it is a bound (p ≤ 5e-06; Holm ≤ 1.5e-05).

  | Subset | Test | a | b | a − b | 95% interval |
  |---|---|---|---|---|---|
  | le30 | P1 P4-LLM − P4-LLM-R | 0.599 | 0.558 | +0.040 | 0.031 to 0.051 |
  | le30 | P2 P4-LLM − P4-SCR | 0.599 | 0.514 | +0.085 | 0.071 to 0.099 |
  | le30 | P3 real − shuffled sequence | 0.599 | 0.200 | +0.399 | 0.372 to 0.426 |
  | strict | P1 | 0.606 | 0.565 | +0.042 | 0.031 to 0.053 |
  | strict | P2 | 0.606 | 0.520 | +0.086 | 0.072 to 0.102 |
  | strict | P3 | 0.606 | 0.201 | +0.405 | 0.377 to 0.433 |
  | all | P1 | 0.706 | 0.667 | +0.040 | 0.034 to 0.045 |
  | all | P2 | 0.706 | 0.610 | +0.096 | 0.088 to 0.105 |
  | all | P3 | 0.706 | 0.190 | +0.517 | 0.498 to 0.535 |

  **Readings, as registered (all three hold, on le30 and on the strict subset; the two tables agree).** "Text pretraining helps": holds; the gain is +0.040 TM, 7% relative to the random-initialised model, twice the registered minimum of 0.02: consistent but modest. "The LLM trunk beats a from-scratch trunk on the same vectors": holds, +0.085 TM (17% relative). "The model reads the sequence order": holds, +0.399 TM.

  **Amendment 6a, P4-LLM-B − P4-LLM (one planned test, le30).** 0.603 against 0.599: +0.004 (−0.003 to +0.011), p 0.284: **not decided**; the larger pool at equal compute shows no detectable gain. Descriptive rows: strict +0.000 (−0.006 to +0.007), all +0.003 (−0.001 to +0.007), novel +0.004, <30% +0.006, 30–50% +0.008, 50–90% +0.005, ≥90% −0.003. "LMFold" in the text stays P4-LLM-B by the validation rule; on test it is indistinguishable from P4-LLM, and the Holm family is on P4-LLM as registered.

  **Reported, not tested.**

  | Subset (chains / units) | P4-LLM | P4-LLM-R | P4-SCR | P4-LLM-B | ESMFold | ESM-2 head, no template (pdb+afdb / pdb) |
  |---|---|---|---|---|---|---|
  | le30 (339 / 170) | 0.599 (0.572–0.627) | 0.558 (0.532–0.587) | 0.514 (0.488–0.541) | 0.603 (0.575–0.631) | 0.847 (0.823–0.871) | 0.572 (0.546–0.600) / 0.524 |
  | strict (317 / 156) | 0.606 | 0.565 | 0.520 | 0.607 | 0.848 | 0.577 / 0.530 |
  | all (2,173 / 490) | 0.706 | 0.667 | 0.610 | 0.709 | 0.866 | 0.633 / 0.594 |
  | novel (257 / 150) | 0.577 | 0.539 | 0.499 | 0.582 | 0.840 | 0.555 / 0.507 |
  | <30% (90 / 27) | 0.738 | 0.697 | 0.631 | 0.744 | 0.879 | 0.693 / 0.646 |
  | 30–50% (142 / 90) | 0.737 | 0.710 | 0.648 | 0.745 | 0.887 | 0.682 / 0.634 |
  | 50–90% (150 / 88) | 0.741 | 0.701 | 0.647 | 0.746 | 0.862 | 0.651 / 0.628 |
  | ≥90% (1,534 / 171) | 0.784 | 0.740 | 0.675 | 0.781 | 0.873 | 0.658 / 0.627 |

  Paired difference to ESMFold on le30: P4-LLM −0.249 (−0.274 to −0.223), P4-LLM-R −0.289, P4-LLM-B −0.245; on all chains −0.159, −0.199, −0.156. The part-3 template-only model has 0.084 on le30 and 0.928 on ≥90%. Prediction cost on the test set (different cards, co-tenancy not controlled, indicative only): 0.03–0.08 s per chain; peak GPU memory 19.0 GB for the LLM arms, 2.1 GB for P4-SCR.

  **Limits, stated with the result.** (1) LMFold is far below ESMFold on chains with no detectable training relative (−0.25 TM); it is a controlled comparison of trunks, not a competitive folding model. (2) The part-3 ESM-2 head without the LLM reaches 0.572 on le30, so the pretrained LLM trunk is +0.027 above it (not a registered test, different training recipe; descriptive). (3) One seed per arm; the intervals are over test units, not over training runs. (4) "le30" means no detectable relative above 30% identity by sequence search, not a new fold. (5) On validation the pretrained lead over the random-initialised model shrank from 0.25 (epoch 1) to 0.04 (epoch 6) and was nearly flat over the last two epochs; the runs were not trained longer (Amendment 8 withdrawn), so whether the gap closes with more training is not known.

* 2026-12-10 11:22, **RECORD: structure videos and images for the project page (visualisation only; no score from this export enters any table or test).**

  **What was made.** Two looping videos and three still images of N, CA, C predictions drawn as PyMOL cartoons next to the experimental structure (`site/media/`, scripts in `scripts/viz/`). The per-epoch coordinates were re-exported from the saved checkpoints of P4-LLM and P4-LLM-R with a copy of the d027 code (`$CODE/fold_recall_viz`; d027 itself was not touched), on batch scheduler job <job-3>, cluster time 11:07:02 to 11:20:10 on 10 December. Outputs are in `$Q/p4/viz/`.

  **Selection rule, fixed before any structure was looked at.** Chains with no training relative above 30% identity and 60 to 150 residues long (32 validation chains, 182 test chains), sorted by the epoch-6 TM-score of P4-LLM; the pick is the nearest-rank 25th, 50th or 75th percentile. Picks: q25 val00240 (68 residues, rank 9 of 32, TM 0.444), q50 val00182 (126, rank 17 of 32, 0.612), q75 val00112 (84, rank 24 of 32, 0.712; also the chain of the learning video), and for the shuffled-order video the 75th percentile of the test list, test00724 (126, rank 137 of 182; real order 0.869, shuffled order 0.197). The test split had already been scored once at 09:43; the test chain was chosen from those saved scores by the same rule and nothing was re-scored for a claim.

  **Check.** The re-exported epoch-6 predictions reproduce the saved per-chain TM-scores within 0.0005 (largest coordinate difference 0.37 Å). TM-scores of the video chain over epochs 1 to 6: P4-LLM 0.345, 0.605, 0.637, 0.742, 0.708, 0.712; P4-LLM-R 0.280, 0.415, 0.467, 0.555, 0.583, 0.585. These are one chain and are shown as an illustration; the result is the registered table above.

  **Display choices, stated.** Predictions are superposed on the experimental structure; colour runs blue to red along the chain; residues that are unresolved in the experiment (5 to 7%) are left out of the experimental panel; the learning video cuts from epoch 6 back to epoch 1 when it loops. Three examples at the quartiles are shown so that the page does not show only a good case. The media were rendered a second time with a closer camera (same chains, epochs, timings and scores; 480 by 480 panels; one camera distance per video, shared by its panels, set so that the structure spans 0.83 of the panel at the widest frame), cluster time 11:30:07 to 11:44:31 on the same job; the intermediate image frames were deleted afterwards.

* 2026-12-10 14:04, **RECORD: style-only pass over the code after the last result (no analysis re-run, no number changed).**
  - The exact as-run bytes of every file are kept in git under the tag `as-run-2026-12-10` (commit `86af984`). Every hash cited in this protocol refers to those bytes or to the frozen code folders named beside it.
  - After that tag: `ruff format` and `ruff check` over the repository; file headers and comments shortened; star imports in `scripts/packaging/` made explicit (the generated page, NUMBERS.md, report source and bibliography are byte-identical before and after). A check on every restyled file showed the same syntax tree once docstrings are removed.
  - Not touched, byte-identical to the tag: the 14 Python files listed under `extend-exclude` in `pyproject.toml` (their hashes are cited here or in a freeze record), this protocol, and every file under `results/`, except four captured logs where a storage path was replaced by `$Q`.
  - Two code changes are not style: a lock around reads of one shared `.npz` handle in `src/foldrecall/foldcached.py` (several threads read it; one Python 3.12 patch release raised `BadZipFile` in a unit test; no stored result came from that interpreter), and the `scipy` lower bound in `pyproject.toml` (1.18 to 1.17, so the package installs on Python 3.11).
  - Two unit-test files of arms that never ran (`test_p4_notes_train.py`, `test_p4_warm_start.py`) are moved to `docs/p4/parked/tests/`: they import names that the as-run `scripts/p4_train.py` does not have.
  - The report is cut from 8 to 4 pages; the long text and the 8-page PDF stay in the private repository. No statement was strengthened and every limit is kept.

* 2026-12-10 14:36, **RECORD: scripts regrouped and the cancelled-arm files removed after the last result (no analysis re-run, no number changed).** (a) Every as-run script moved from `scripts/<name>.py` to `steps/<name>.py`. 88 of the 89 files are byte-identical to the commit before; `steps/p3_agent_eval.py` differs by one word (the folder it loads `p3_score.py` from). The 14 hash-pinned files have the same sha256 as under the tag `as-run-2026-12-10`. (b) `scripts/` now holds 11 numbered entry points, one per stage, that only start a step as its own process: `python scripts/NN_stage.py <step> [args]` runs `steps/<step>.py`. Every `scripts/<name>.py` cited in this protocol is today `steps/<name>.py`; `docs/SCRIPTS.md` has the table. The entries above are not rewritten. (c) Removed: the files of the cancelled retrieval-notes arm, which never produced a result (`p4_build_notes.py`, `p4_notes_train.py`, `p4_notes_predict.py`, `p4_notes_analyze.py`, `notes.py`, `lmfold_notes.py`, their three test files and `docs/p4/parked/`). They stay in the as-run tag. The suite goes from 1188 to 1140 tests for that reason alone. (d) README cut to 80 lines.

* 2026-12-10 14:46, **RECORD: how the public copy of this repository is made (no analysis re-run, no number changed).** The public repository is one commit produced from the private one by `tools/public_snapshot/make_snapshot.py`, which is not part of the copy. It replaces strings that name machines, accounts, job ids and an unrelated project by placeholders, in this file too, and never adds or removes a line; it leaves out three operational files. Four hash-pinned or checksummed files change by that replacement: `steps/p4_train.py` and `steps/p4_predict.py` (one default path each), `results/tables/p4_final/p4_epochs.csv` (a storage path column) and the checksum list beside it. The sha256 values that the entries above quote for these files are those of the as-run bytes, kept in the private tag `as-run-2026-12-10`; in the public copy they do not match the files, and `PROVENANCE.md` there lists both values. The hashes of the frozen code folders describe folders that are in neither repository.

## DEVIATIONS

* 2026-12-08 13:20: the smoke test of `scripts/analyze_arm.py` was run on the pilot's two dev domains and
  printed pair accuracy for those 4 pairs (all other pairs counted as missing). It was a test of the code, the numbers
  are noise (4 pairs) and no decision was taken from them; stated here because section 4 says pilot accuracy would
  not be computed.
* 2026-12-08 16:00, **provenance strata and corrected units, analysis side only (independent review P0-1, P1-1 to P1-4,
  P1-6; `REVIEW.md`).** The registered stratum is a name rule (`data.py`: a bare PDB id is "natural"); the frozen items,
  units and registered tables are unchanged. All 108 dev and test names were checked against the RCSB entry records and
  the source table (`src/foldrecall/provenance.py`, `results/tables/strata_provenance.csv`). The 50 test "designed"
  domains are 44 de novo designs and 6 Tsuboyama "v2" constructs of natural proteins (parents 2HDZ, 2LC2, 2LXE, 2M5A,
  2L3X, 2N5D); the 50 test "natural" domains are 45 natural proteins, 3 PDB entries of de novo designs (5UYO = the test
  design HEEH_rd4_0097, 5UP5 = EHEE_rd1_0284, 7BPM = the designed fold NF2) and 2 engineered variants (5UBS, a protein G
  B1 pentamutant; 1TUD, a circular permutant of the spectrin SH3 domain). Two of the 44 designs have PDB entries of their
  own (HEEH_rd4_0097 = 5UYO, HHH_rd1_0142 = 5UOI). The 42 designs without an entry are classed by name family and by the
  source table's topology cluster, not checked against any record. Units: a numeric homology cluster was the unit only
  for registered-natural domains, so v2_2LC2 / 3ZGK (cluster 16) and v2R14S|R16S_2L3X / 2RJV (cluster 139) counted as
  four units, 5UYO / HEEH_rd4_0097 (identical over 41 residues) as two, and 2RJV / 1YRF (both chicken villin headpiece,
  97% identical, source clusters 139 and 97) as two; v2_2M5A (test) shares cluster 71 with the dev domain 2B88 (dev was
  used for formatting only). The 100 test domains are 98 units by cluster alone, 97 with the cross-strata same-protein
  pair (the review's definition), 96 with the villin pair as well. Family-level homology (five SH3 domains, two
  chromodomains, two CUE, two WW) is not merged, so the corrected units still overstate independence. Reported side by
  side (`scripts/analyze_strata.py`; `strata_accuracy.csv`, `strata_counts.csv`, `strata_shared_units.csv`); every
  registered row is reproduced exactly. Arm M, all 200 pairs on 96 units: Fable 0.715 [0.655, 0.773], Opus 0.629 [0.573,
  0.682], Sonnet 0.686 [0.632, 0.740] (registered 0.713, 0.628, 0.688; ESM-2 0.906 vs 0.910). By provenance, de novo
  designs (44) 0.676 / 0.608 / 0.733 and natural proteins (45 domains, 44 units) 0.744 / 0.670 / 0.611 (Fable / Opus /
  Sonnet), against 0.695 / 0.590 / 0.755 and 0.730 / 0.665 / 0.620 under the registered labels; the 11 constructs and
  design entries are descriptive only. Strata are shown side by side; no designed-minus-natural test was registered and
  none is computed; per-stratum p-values are secondary and not Holm-corrected (Sonnet effort low on corrected natural:
  0.571, p 0.106 where the registered label gave p 0.024). The statement that designed domains "cannot be recalled by
  name" (section 2 and the 13:01 DECISIONS entry) is withdrawn: de novo designs have no natural homologue, but some have
  PDB entries and the models name them. Arm P with the truth taken from the provenance map (own entry, the parent of a v2
  construct, the deposited structure of a design; `armP_*_corrected.csv`): recognised Fable 26, Opus 11, Sonnet 2 of the
  58 test domains that have an entry (registered 22 / 9 / 2 of 50); the additions are 2HDZ, 2N5D, 5UYO (for
  HEEH_rd4_0097) and 5UOI (for HHH_rd1_0142) by Fable, 5UYO and 5UOI by Opus. The registered split re-run on these 58
  domains: Fable 0.808 vs 0.703 (permutation p 0.21), Opus 0.659 vs 0.633 (p 0.88), Sonnet 1.000 vs 0.647 (2 recognised,
  p 0.15); on the 45 natural proteins p 0.61, 0.47, 0.08; the conclusion is unchanged (small n, not "no effect"). For
  designs the models often name one of the four Rocklin design entries (Fable 20 of 44, Opus 26, Sonnet 2), mostly the
  wrong one. Code changes that move no registered number: `analysis.load_responses` treats a truncated answer as missing,
  as section 6 says (0 truncated answers in arms M, L, P, R, T; analyze_arm M and L, analyze_retest, analyze_tool_arm and
  the registered analyze_probe tables re-run byte-identical). `scripts/analyze_structure.py` now keeps replicate 1, uses
  the registered 10,000 resamples (was 2,000), scores an answered wild type with no valid long-range contact as 0 (1 Sonnet
  answer: P@L/5 0.323 on 99 -> 0.320 [0.286, 0.355] on 100) and reports n and the valid-string rate (Q3 on 99, 95 and 63
  of 100 wild types; 0.865, 0.843, 0.685 with an invalid string at the random level); tables
  `armM_high_structure_*_corrected.csv`, the old ones kept. Monte Carlo p-values at the floor are written "<=5e-6" in the
  new tables. The tool-arm calibration set was not checked for homologues of the constructs.
* 2026-12-08 22:58, **gate G3: the 15% reserve is released for arm W, by the author** ("go ahead with arm W, lift the
  reserve", 8 Dec, about 22:57). Credit before arm W: $16.58 of $100 ($83.42 spent by arms M, L, P, R, T and the smoke
  tests). Arm W runs as registered (2026-12-08 17:45): first the trial of 2 development items x 3 models (replicate 0,
  cap $0.25), then the 400 test variants x 3 models under a cap of $16.00, against an estimate made from the trial's
  measured tokens; if that estimate is above the cap, Fable is dropped, then Opus, as registered. The rest of G3 is
  unchanged: every submission states its estimate and its cap, the helper refuses above the cap, and all spending ends
  10 Dec 2026 18:00. The batch price is paid on the tokens actually used, so the spend can exceed the estimate if answers
  are longer than in the trial; what was spent is reported from the collected usage.
* 2026-12-09 01:45: **part 2, clarifications to the 01:10 registration, written after the pairs were built and
  before any training or any scoring of a test item.** (1) The pool counts of the registration are counts of domains.
  What can be trained on is the domains that have both a broken and a tolerated substitution with the same new amino
  acid: of the 38 P_clean domains, 30 do (8 are the validation domains, 7 natural and 1 designed, 628 validation
  pairs; the other 22, 20 natural and 2 designed, give 5,212 training pairs at the cap of 300 per domain); F3 trains
  on 59 domains (25 natural, 34 designed), 10,142 pairs. `runs/p2/manifest.json` has the counts. (2) The 12-residue
  window check is enforced for the validation pairs and the F1 and F0 pairs (0 sequences share one with the benchmark,
  as required) and only counted for F3, whose pool holds relatives of the test proteins on purpose: 294 of its 8,350
  sequences share a window with the benchmark. The 01:10 text said "asserts" for every arm; this is what the builder
  does. (3) F3 has 59 training domains against F1's 22, so a positive F3-minus-F1 on the related pairs (registered test
  3) mixes "relatives help" with "more training domains help". The reading rule is therefore tightened before any
  result: test (3) alone is read as "F3 helps on the related pairs"; "the trained model is helped by relatives of the
  test proteins" additionally needs the F3-minus-F1 gain on the related pairs to exceed the gain on the other pairs,
  the difference of the two gains having a unit-bootstrap interval that excludes 0 (an interval, no p-value, no
  extra test). (4) The F0 checkpoint is the one at F1's selected epoch of the same four-epoch schedule (every epoch is
  saved), not a run with a shorter schedule; this is what "its epoch count is F1's" means. (5) Validation accuracy
  during training is computed in bfloat16, like training; only the reported numbers are float32.
* 2026-12-09 00:52: **the two part-2 entries above, stamped 01:10 and 01:45, carry clock times that had not yet
  happened.** The clock of this machine and of the cluster read 00:45 when this was found. The evidence for when they
  were written: `docs/PART2_PLAN.md` was last changed at 00:28:51, `runs/p2/pairs_val.csv` and `runs/p2/manifest.json`
  were created at 00:34:02 and 00:34:04, and PROTOCOL.md was last changed at 00:34:40 before the arm G entry of 00:50. So
  the registration (stamped 01:10) was written between about 00:29 and 00:34, before the pairs were built, and the
  clarification (stamped 01:45) at about 00:34, after them; in both cases before any training code was run and before
  any test item was scored by a trained model, which is what the entries say. The order of the entries in the file is
  the order in which they were written. The stamps are left as they are because the file is append-only: read them as
  "between 00:29 and 00:34" and "about 00:34". Why the stamps are ahead was not established; the file times above are the
  record. The entries' text was not compared against an earlier copy, so this note says when they were written, not that
  nothing in them was edited afterwards.
* 2026-12-09 10:01: **correction to the exploratory variant-only hydropathy-sum rule of the 04:01 and 06:48 entries
  (a floating-point artefact; no registered number moves).** The rule sums the Kyte-Doolittle hydropathy of the variant's
  residues and was computed in `analyze_part2.py` as a floating-point sum in sequence order. Two variants of a pair that
  have the same composition (the two wild-type residues that were replaced are the same amino acid) have exactly equal
  sums in exact arithmetic, but not in floating point, so a true tie could be decided by rounding. Found while writing the
  composition control, where shuffles of a variant must have its exact sum: the sum is now added in tenths as integers
  (`part2.hydropathy_sum`), identical for any order of the same residues. Re-run of the whole analysis on the same
  score files (`results/tables/p2_comp_*`): the rule 0.854 [0.805, 0.901] with 6 tied pairs (before: 0.852 [0.799, 0.898],
  5 ties); F1 minus the rule -0.059 [-0.116, -0.004] (before -0.056 [-0.115, 0.000]); F3 minus the rule -0.039 [-0.107,
  +0.029] (before -0.037 [-0.102, +0.029]); the outcome of F1 equals the rule's in 82.0% of the 194 pairs both decide
  (before 81.5% of 195), F3 80.9% (before 81.0%), F0 50.5% (50.8%), the untrained model 53.6% (53.3%); by provenance the
  rule is 0.801 natural and 0.869 designed. The registered tests, which do not use the rule, reproduce to the digit
  (T1 +0.2370, T2 +0.3151, T3 +0.0778 with p 0.0916; masking F1 +0.728, p 0.399). The reading of the 06:48 entry stands
  and is slightly firmer on one point: the rule is not only level with F1 but ahead of it, by 0.059 with an interval
  that now excludes 0 by 0.004 (an exploratory contrast, no test, added after seeing F1). The earlier tables
  `results/tables/p2_arm_f_*` keep the old values of the rule; `p2_comp_*` hold the corrected ones and are the ones the
  README and the site use from now on.
* 2026-12-09 11:14, **correction to Amendment 2 of part 3 (11:13) and its code freeze.** Amendment 2 says the eight work
  packages reported "between 11:05 and 11:25"; the clock then read 11:13 and the engine-operations report (colabfold-cuda
  built on the node, MSA-free engines only, `docs/p3/WP1_cuda.md`) arrived after the entry was written, so the entry does not
  use it. The correct statement is "between 11:05 and about 11:13", and nothing in Amendment 2 depends on the later
  report. The frozen code of the ESMFold run is `$CODE/fold_recall_d010` on the cluster (hash of the sorted file hashes
  of src/, scripts/ and cluster/: 15086513104e8b95); the run is `cluster/p3_esmfold_queue.sh` (validation then test,
  `facebook/esmfold_v1` as released, one chain per forward pass, started 11:14). A first launch of the same run failed at once
  (a quoting error of the launcher, no chain processed) and was replaced by the queue script.
* 2026-12-09 11:19, **correction to Clarification 3 (11:18).** The hash given there for the relatedness-search copy `d011` (36a76b24823e84c4)
  was computed before the launcher `cluster/p3_search.sh` was written into that copy; the hash of the copy as it ran is
  66e0b19b5eba0f7c. The search code itself (`scripts/p3_search.py`, `src/foldrecall/fold3_search.py`) is identical in
  `d011` and `d012`.
* 2026-12-09 11:52, **code freeze for Amendment 4 and Clarification 5.** The substitution test and the agent arm run from ONE frozen
  copy, `$CODE/fold_recall_d013` (hash of the sorted file hashes of src/, scripts/ and cluster/: 8eb958d92c88e5dc); the
  `d014` named in Clarification 5 does not exist. The substitution queue (`cluster/p3_struct_queue.sh`) started at 11:52 from it. The
  reading rule of Amendment 4 was changed in `struct_engines.reading` (the shuffle condition removed) before this copy was made and before
  any engine was run on an item; the 23 tests of that module pass with the change.
* 2026-12-09 11:56, **code freeze for Clarification 6.** The training queue runs from `$CODE/fold_recall_d015` (hash of the sorted file
  hashes of src/, scripts/ and cluster/: a2df04e1b63b7664; it contains the part-3 code up to this entry, including `fold3_llm.py`, `p3_train.py`,
  `p3_predict.py` and `fold3_tfeat.py`; the labels-hidden test of the head was widened to admit the optional template inputs `tbins` and
  `tscal`, and the tfeat stub of `tests/test_p3_train.py` was made order-independent, both test-only changes). Queue started at 11:56:
  `cluster/p3_train_queue.sh d015 pdb`. The substitution queue of Amendment 4 is still running on the same GPU (d013).
* 2026-12-09 11:58, **correction and re-freeze of the training queue.** The queue launched from `d015` stopped at its first step with an error
  in `fold3_llm.read_hits` (11:56:42, no chain trained, no epoch written): the training hit table has one row per query and the rows of the 1,553
  queries without a hit have empty fields, which the reader did not skip. Fixed (the reader skips a row with no target or no E-value; a test
  with such rows was added). The queue now runs from `$CODE/fold_recall_d016` (hash of the sorted file hashes of src/, scripts/ and
  cluster/: 85389b98daabc7c4), same steps, same seed, started 11:58; `d015` is retired. `scripts/p3_analyze_arms.py` (R1-R7, U1-U2, the readings of Amendment 3,
  one Holm family per subset) was written and tested on synthetic tables before any prediction exists; it is in `d016`.
* 2026-12-09 12:05, **code freeze for the residue-shuffle test.** `$CODE/fold_recall_d017` (hash 57e194d83fcf109d) = d016 plus `p3_predict.py --shuffle-sequence`
  (each test chain's residues shuffled once, composition kept, seeded by [seed, chain index], the same permutation for every arm; the encoder and head
  run on the shuffled sequence with the template OFF; TM against the true structure of the original chain, and against the run's own OFF prediction)
  and `cluster/p3_shufseq_queue.sh`. This is the causal test of 10:45 that the reading rule of Amendment 3 ("the residue shuffle loses at least 0.10 TM")
  needs; it adds no new arm. The training queue (d016) is unchanged and still running; the shuffle passes run from d017 after each run's OFF predictions exist.
* 2026-12-09 12:06, **agent queue started; note on the frozen copies.** The agent arm of Clarification 5 runs from `d013` (code) with the launcher
  `cluster/p3_agent_queue.sh` (Qwen3-14B, snapshot 40c06982..., prompt variants DIRECT then REASON, greedy, test chains with a hit, output
  `p3/agent/<variant>`). The launcher was added to the `cluster/` folder of `d013` and `d017` after their hashes were logged (code unchanged;
  the hashes of src/ and scripts/ are unaffected); the hashes of src+scripts+cluster as they now stand are printed in the cluster log of each queue.
* 2026-12-09 12:07, **correction to the agent queue.** Its first launch stopped at once, before any decision, with "two chains with a hit share a
  sequence": the 1,916 test chains with a hit carry only 673 distinct sequences (many PDB entries of one protein), and `p3_agent_eval.py run`
  refused duplicates. Fixed in `d013` and `d017` (`scripts/p3_agent_eval.py` only): the agent decides once per distinct sequence, as the
  tool does (`foldcached.sequence_to_chain` already maps a sequence to its first chain), and every chain with that sequence receives that
  decision; the manifest reports n_distinct_sequences. The scoring is per chain and per unit as registered. Relaunched 12:07.
