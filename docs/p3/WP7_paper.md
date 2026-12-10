# WP7: paper architecture (fold-recall, 9 Dec 2026)

Scope: storyline and skeleton only, no prose. Sources are PROTOCOL.md (10:45, 10:54, 10:59 entries of 9 Dec; RESULT entries of 8-9 Dec), README.md, results/ (file listing), site/index.html (section list), docs/PART2_PLAN.md, rumi.txt (RumiFold text, local extract), and web checks listed in section 5. Tags: VERIFIED (seen in a source or file) or INFERRED.

## 0. Verdict

One question across all three parts: **does a model answer from the sequence it is given, or from a relative it remembers?** The structure tool is the constructive answer and should be framed as a system around ESMFold, not as a new folding network. Two findings from the registrations matter most (section 3, R2): the "recall" reading rule of the 10:54 entry cannot discriminate by construction, and no causal test is registered for ESMFold or for the system.

## 1. Three storylines

1. **Read or recall, end to end (recommended).** Claim: "The same stratified, intervention-based question separates what language models and structure predictors do with a protein sequence; a routed structure tool that names its template source is the constructive case, and its gains are the honest measure of recall." Coherent because each part answers the same question with the same tools (relatives, lookup baseline, an intervention). Reader learns: the test, the null results, and when a template actually helps. Skills: LLM evaluation, MCP tool, FastAPI service, agent, LangGraph guard, HPC scheduling, 864 tests. Weakness: part 3 has no intervention on ESMFold unless we add one.
2. **A structure tool that says where its answer came from.** Claim: "An agent-callable service that returns coordinates with a predicted TM-score and its template provenance is more useful and more auditable than an engine alone." Strong engineering and product story, weak science: the parts 1-2 results become an appendix. Risk: reads as a product brochure, and the RumiFold comparison dominates.
3. **Where a protein model's knowledge lives: substitutions, fine-tuning, folds.** Claim: "Each modality fails or succeeds in a different place; the common lesson is that held-out and causal tests change conclusions." Honest, but three separate results with no system; the structure contribution is a footnote. Good for a workshop, weak for a skills showcase.

Candidate theme check. "A leakage-aware audit of how language models and structure predictors use a protein sequence, from substitutions to folds, and a tool that makes recall visible" works, with two edits: "how structure predictors use a sequence" overclaims (we run no intervention on ESMFold), and "makes recall visible" is true only if the template source is reported in the output, which the 10:54 entry does. Proposed wording: "Read or recall? Stratified, intervention-based tests of protein sequence use in language models, and a routed structure tool that reports its sources."

## 2. Recommended storyline (storyline 1)

**Titles**
- Read or recall? Stratified, intervention-based tests of protein sequence use, from substitutions to folds
- Recall is visible: leakage-stratified evaluation of language models and a routed structure tool
- Reading the sequence or remembering the protein: one audit across stability, fine-tuning and folding

**Abstract skeleton (bullets; numbers are from tables that exist, placeholders marked TBD)**
- Problem: a protein answer can come from reading the sequence or from recalling a relative; benchmarks rarely separate the two.
- Approach: one registered protocol, matched pairs (part 1-2), relatedness strata with lookup baselines and shuffle or masking interventions (all parts), a routed structure system around ESMFold with a template channel (part 3), exposed as an MCP tool and a FastAPI service.
- Result 1 (LLMs, existing): frozen models 0.61-0.74 pair accuracy from the variant alone; told the wild type, 0.95 (arm W); ESM-2 0.91; burial rule 0.94; open models 0.40-0.60; recall not shown (measurement C).
- Result 2 (trained, existing): OLMo-2 7B with LoRA 0.80 against 0.48 with scrambled labels; the masking test is null (+0.73, p 0.40); a hydropathy rule scores 0.85 (exploratory); under shuffled residues 0.75, not decided by the registered rule.
- Result 3 (structure, TBD): on temporally novel chains (no training relative at E <= 1e-3), the system equals ESMFold by construction; on chains with relatives, TM gain TBD with interval; FoldBench head-to-head TBD (labelled as published numbers unless run).
- Result 4 (tool and calibration, TBD): pLDDT-to-TM calibration on test (Spearman, calibration error); the answer names its template and E-value.
- Limits: one dataset per part, one run per arm, temporal split is not a fold split, ESMFold is not ours, no side chains, no complexes.

**Sections and page budget.** arXiv has no page limit (user 27 Nov: never trim for length), so the budget is a guide for the author.
1. Introduction, 1 p.
2. The question and the audit principles (matched pairs, strata, interventions), 0.75 p.
3. Frozen language models (arms M, L, W, O, G, T, Claude masking), 1.5 p.
4. A trained open model (part 2), 1 p.
5. A routed structure system (part 3), 2 p.
6. Structure results, 1.5 p.
7. System and engineering (MCP, FastAPI, agent, cluster run), 0.5 p.
8. Limits, related work, and what would change the conclusions, 0.75 p.
Annex: registry index, every reading rule and its verdict, data build, full tables, reproduction.

**Figures** (priority: H = must, M = should, L = optional)

| # | shows | data source | status | priority |
|---|---|---|---|---|
| F1 | matched-pair test design | results/figures/fig_design.png | exists | H |
| F2 | pair accuracy, frozen models and references | fig_main_accuracy (exists), armL/W tables | exists, check labels | H |
| F3 | told the wild type: paired change per model | armW_low_pair_scores.csv, armL_low_pair_scores.csv | needs script, no GPU | H |
| F4 | trained model: scores, scrambled control, masking test | p2_arm_f_pair_scores.csv, p2_arm_f_masking.csv | needs script, no GPU | H |
| F5 | shuffle and composition control | p2_comp_composition_change.csv, p2_comp_curves.csv | needs script, no GPU | M |
| F6 | structure: TM by relatedness stratum with intervals | p3 score tables | needs run | H |
| F7 | system minus engine by stratum, plus oracle and routed share | p3 score tables | needs run | H |
| F8 | pLDDT-to-TM calibration on test | p3 scores | needs run | M |
| F9 | one answer with its template source and E-value | service output | needs run (service exists, fold_sequence not yet) | M |
| F10 | architecture, updated with the system | fig_architecture (exists) | needs edit | M |
| F11 | retrieval ladder (arm G) | g1_ladder_*.csv | needs script, no GPU | L |

No part-2 figure exists yet; the part-2 tables exist (results/tables/p2_*).

**Tables**
- T1 frozen models and references: all rungs, with intervals (from existing tables).
- T2 registered-rule verdicts for every reading rule in parts 1-3 (outcome and p), including every "not decided" and "null". Strongest credibility device.
- T3 part-3 main table: TM, lDDT-CA and contact precision by stratum, all rows, with cluster intervals (needs run).
- T4 comparisons U1, U2, U3 and T1-T3 with Holm (needs run).
- T5 FoldBench, published numbers only, labelled as such (RumiFold 0.840, SimpleFold 700M 0.832, Calpha 0.808 secondary report), plus our system if run.
- T6 engineering: test count, latency per chain, GPU hours, cost (API $0 since 8 Dec).

**Annex:** A registry index (dates, amendments, what changed and why); B all reading rules with verdicts; C data build and strata counts (results/tables/strata_counts.csv exists); D sensitivity (ESMFold and template thresholds, not tuned); E reproduction (docs/REPRODUCE.md); F the MCP tool and the service contract; G full negative results.

**Headline, supporting, negative**
- Headline: (1) told-what-changed lifts the models to 0.95; (2) the trained model reaches 0.80 but the masking test is null; (3) the structure system result on relatives, with the novel-stratum result stated as "no change".
- Supporting: arm G retrieval (negative), open models at chance, tools 0.86 on 40 pairs, hydropathy 0.85 (exploratory), shuffle 0.75 (not decided), Claude masking null.
- Negative findings, framed as findings: retrieval did not help Qwen3-8B; masking null on both the trained model and Claude; relatives not shown to help F3; model size not shown to help; S-LLM if it does not learn (10:45 rule).

## 3. Claims and evidence matrix

Status: DONE = in a table or RESULT entry; RUN = needs a registered run; RISK = at risk of not being supported.

| # | claim | evidence | status | overclaim risk, safe phrasing |
|---|---|---|---|---|
| C1 | frozen Claude 0.61-0.74 on variant alone | arms L/P/M; armL_low_accuracy.csv | DONE | "LLMs cannot tell" overclaims; use "on this pair task, without context" |
| C2 | told the wild type: 0.95 | arm W; armW tables | DONE | confounds position and wild type; say both were given |
| C3 | recall not shown | arm O, arm G, measurement C | DONE | "no memorisation" overclaims; use "no detectable effect at this n" |
| C4 | retrieval did not help Qwen3-8B | arm G, Holm p 1.00-0.23 | DONE | negative; say "in this model and set-up" |
| C5 | tools lift Opus 0.56 to 0.86 | 40-pair subset | DONE, small | "tools are used and do the work" only; full-set reporting per memory rule |
| C6 | trained OLMo 0.80, scrambled 0.48 | arm F1, F0 | DONE | "learns the substitution" is NOT supported; use "separates the pairs" |
| C7 | masking test null | F1 masking, p 0.40, 48 units | DONE | "does not read" overclaims; say "no evidence of reading; under-powered" |
| C8 | hydropathy rule 0.85 | exploratory, post hoc | DONE | label exploratory; do not present as a baseline |
| C9 | shuffled residues keep 0.75 | p2_comp | DONE | "not decided" is the registered verdict; do not say "composition suffices" |
| C10 | Claude masking gap not on changed residue | p 0.80 | DONE | say "not shown", with the interval |
| C11 | system improves on ESMFold (U1, all chains) | 10:54 entry | RUN, RISK | if U1 is not positive, ESMFold is the headline tool (registered) |
| C12 | gain comes from relatives | U1 by similarity bin | RUN, RISK | the novel-stratum rule is uninformative (R2); report gain vs identity |
| C13 | router is fitted on validation only | 10:59 OLS, val 2024 | RUN | state the split; no test chain used |
| C14 | pLDDT maps to TM (calibration) | isotonic on val | RUN | report Spearman and calibration error on test, not a claim of accuracy |
| C15 | answer names template source and E-value | fold_sequence | RUN (code), at risk on time | say only what the tool returns; no claim beyond it |
| C16 | competitive with RumiFold on FoldBench | 10:54 item 5 | RUN, RISK | ESMFold reference is above RumiFold's published figure (verified, read from figure); safe: "not shown" unless the interval excludes 0.840 |
| C17 | structure-from-map pipeline is correct | G2 gate (TM 0.95 on true maps) | RUN, cheap | state before any model read |
| C18 | S-LLM learns to fold from sequence | T1 | RUN, low priority | claim only if run; "not learned" is a valid finding |
| C19 | 864 tests | README (8 Dec) | DONE | re-run count before citing |
| C20 | one run per arm | all parts | DONE as limitation | no seed-based hedges (user 20 Nov); say once in limits |

## 4. RumiFold comparison

- Verified: RumiFold's text reports FoldBench TM 0.840 (SimpleFold 700M 0.832, ESM3-open 0.783, DPLM-2 3B 0.709), CASP16 0.714 (SimpleFold 700M 0.706), and in Figure 3 an ESMFold reference (hatched) that is higher, about 0.87 and 0.77 read from the figure (rumi.txt lines 313-350; the figure values are approximate).
- Consequence: an ESMFold-based system that beats 0.840 says little about RumiFold; the comparison is only informative against the system's own engine (U1).
- Rules: (1) no RumiFold run; (2) the FoldBench row sits beside published numbers, labelled as such; (3) report the template-pool date rule (PDB before the benchmark release date), because template hits make FoldBench partly a recall benchmark; (4) no claim on CASP16 or on any quantity we did not run; (5) state the TM-score convention caveat from 10:54.

## 5. Related work plan

| paper | position | status of check |
|---|---|---|
| RumiFold, Lu, Bau, Jin, arXiv 2611.29444 | closest method: frozen encoder, LoRA, interventions; we borrow the recipe, not the model | VERIFIED (local text) |
| SimpleFold, Wang et al., arXiv 2509.18480; apple/ml-simplefold | flow-matching folder on transformers; baseline (conditional on weights) | VERIFIED (search, arXiv v4 listed) |
| ESMFold, Lin et al. (2023) | our engine; training cutoff about 2020 (from the 10:54 entry) | cited by RumiFold; full record not checked (INFERRED) |
| Calpha, arXiv 2611.20986 | direct competitor: LLM with SimpleFold head, reported FoldBench-334 TM 0.808 | existence VERIFIED; numbers only from news, UNVERIFIED; must read the paper before citing numbers |
| AgentFold, arXiv 2608.26747 (Liu, Zeng) | agent searches model design around ESMFold; our agent is a tool-user, not a designer | existence VERIFIED; code github.com/lmqfly/AgentFold |
| Fang et al., arXiv 2610.00898 | biology models barely use their biological input; our masking test is the same question | existence and title VERIFIED (aggregators); numbers from snippets only, not cited as numbers |
| Wu et al., "Rethinking Text-based Protein Understanding: Retrieval or LLM?", EMNLP 2025, arXiv 2505.20354 | leakage and retrieval-beats-LLM; supports the recall theme | VERIFIED (ACL anthology page and arXiv) |
| Tsuboyama et al., Nature 620:434-444 (2023), doi 10.1038/s41586-023-06328-6 | data source | VERIFIED |
| colabfold-cuda (sokrypton) | speed and engineering context; not an accuracy competitor | page text read (local extract), repo name from page; search did not find a separate repo; sokrypton/ColabFold found |
| OpenFold3, Boltz-2, AlphaFold3 | context for open structure models | NOT checked here; cite only after verification |
| FoldBench, Xu et al. 2025, BEAM-Labs/FoldBench | benchmark source | per PROTOCOL; not checked here |

Positioning sentence to test: "We do not propose a folding network. We ask which answers rest on relatives, and make that visible."

## 6. Timeline and cuts

GPU job <job-1> ends 10 Dec 17:40 (hard). No API credit. Only WP1 may use the GPU (15 minutes, one process), so the GPU plan below depends on WP1's allocation (assumption).

Order:
1. Now (CPU, no GPU): build figures F3-F5, F11 and T2 from existing tables; draft the storyline in the Annex registry. Do not touch part-3 outputs.
2. Before any structure is scored: register an addendum (see R2): explicit shuffle control for ESMFold and the system, one template threshold (E <= 1e-3 everywhere), the template-date rule for FoldBench, and the novel-stratum expectation (U1 = 0 by construction).
3. GPU: ESMFold on validation and test; template search; system scores; G2 pipeline check (cheap, first).
4. FoldBench head-to-head, if time.
5. S-ESM and S-LLM only if GPU remains; S-LLM last, 13:00 gate.
6. Freeze tables (generated, not typed), then the author writes prose.

Minimum set to call the paper complete by 12 Dec: items 1-3 plus the addendum. Cuts, in order: S0 control and S-LLM (report as not run); SimpleFold (already conditional); FoldBench head-to-head (keep the sentence "not run" or label as published only); oracle and calibration figure (keep T-values in the annex); F9 service screenshot (keep a code example). Never cut: the novel-stratum result, the registered verdicts table, and the negative results.

## 7. Three risks to credibility

- **R1. The system is ESMFold plus a lookup, and reviewers will say so.** Guard: the engine is named in the title block and the abstract; U1 is the main test; the headline is "the system does or does not improve its engine"; ESMFold is headline if U1 is not positive (registered); the oracle is labelled an upper bound.
- **R2. The registered design cannot show what the paper claims.** Two facts from the registrations: (a) the template channel uses the same E <= 1e-3 threshold that defines the novel stratum, so on novel chains the system equals ESMFold by construction and U1 there is zero; the 10:54 reading rule "improvement is recall" is therefore satisfied trivially. Guard: report the novel stratum as a no-change check and make the recall claim from the gain against relatedness bins. (b) The 10:45 shuffle test names "the model", and no shuffle is registered for ESMFold or the system. Guard: the addendum above, registered before scoring. Also the lookup in 10:45 uses E <= 10 but the template uses E <= 1e-3; use one threshold or state both.
- **R3. Overreach from one narrative across different tasks and sizes.** Parts 1-2 use 200 pairs, part 3 uses about 2,600 test chains, and the methods differ. Guard: one question stated per part; no numerical comparison across parts; each claim in section 3 carries its safe phrasing; the verdict table (T2) shows every null; one run per arm stated once.

## 8. Assumptions and what I could not check

- Assumed the GPU plan is granted by WP1 and that ESMFold runs on the cluster (10:54 gate E1).
- Not checked: the Calpha numbers (news only), the figure values in RumiFold (read from figure, approximate), ESMFold's training cutoff, FoldBench release dates, OpenFold3 and Boltz-2 papers, the colabfold-cuda GitHub repo itself (page text only).
- Not checked: whether any existing figure needs regenerating after the 9 Dec part-2 follow-ups; figure styling must follow the memory rule (no titles, plain words).
