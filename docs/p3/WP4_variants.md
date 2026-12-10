# WP4: do structure-prediction engines read a substitution? (design, not run)

Status: design for review. Nothing here is registered or run. Sources: VERIFIED = read in a file or page; INFERRED = reasoning or memory, not checked here.

## 0. Bottom line

- The matched-pair benchmark (200 pairs, 96 corrected units, 100 registered units, 400 variants) already has a strong variant-only engine number: ESMFold mean pLDDT, pair accuracy **0.918** on the corrected units (VERIFIED, PROTOCOL.md section for arm O, results line 531; ESM-2 pseudo-likelihood 0.906; burial rule 0.943, B2 entry).
- The open question is therefore not "does ESMFold separate the pairs" (it does) but "does the engine's **structural response** to the substitution carry information beyond its variant-only confidence, and is that response more than composition?"
- Recommendation: a small, fully controlled study with **ESMFold v1 as the primary engine**, one second engine (AlphaFold2 model_1 via colabfold-cuda, single-sequence) as a replication, and no third engine unless the first two justify it. Expected outcome: a clean negative or a weak effect; the controls are what make either publishable.
- Confidence that it yields a publishable finding either way: about 70%. Probability of a clear positive (structural response beats variant-only pLDDT with the interval excluding 0): about 15%.

## 1. What each engine can give per variant

Per variant, relative to the wild-type (WT) prediction of the same engine. Orientation for every score: **higher = more tolerated** (so displacement enters with a minus sign).

| Readout | Needs WT? | Could carry a stability signal? | Note |
|---|---|---|---|
| Mean pLDDT (whole chain) | no | yes, already measured (0.918) | Largely a burial/hydrophobicity proxy; per-domain constants cancel in a within-domain pair |
| Local pLDDT at site, ±4 and ±8 residues | no | plausible | Destabilised cores may lose confidence locally |
| pTM / ipTM | no | weak | Chain-level; single chains give little beyond pLDDT |
| PAE to the site (mean PAE from site to all residues) | no | plausible | Only for engines with PAE (AF2 yes; ESMFold v1 has none in our wrapper, INFERRED) |
| C-alpha RMSD, TM-score, lDDT of variant vs WT prediction | yes | plausible, noisy | Global superposition dilutes a one-residue effect |
| Per-residue displacement within ±8 residues after superposition on WT | yes | most plausible | Local, sub-Å scale, needs a noise floor |
| Distance-map change (CA-CA, within 12 A of site) | yes | plausible | Rotation-free; reported as mean absolute change |

**Primary statistic per engine (fixed now, before any run):**
- ESMFold v1: pair accuracy of the **local pLDDT over ±8 residues** of the site, as a variant-only readout. Mean pLDDT is reported as the reference (it is already known, 0.918).
- ESMFold v1 structural response: pair accuracy of **minus the mean per-residue displacement within ±8 residues** after superposition on the WT prediction. Registered as the single WT-relative primary.
- AlphaFold2 (secondary): the same two, plus mean PAE to the site as a secondary readout only.

Why these: the within-domain pair design cancels domain-level constants (length, natural vs design, WT stability); what remains is the substitution's effect. A global RMSD over a 50-100 residue chain for a one-residue change is mostly superposition noise, so the local readout is the primary.

**Avoiding forking paths.** The primary readout and its direction are fixed here; the others are secondary and reported in a table with no test. The outcome rule is the one already in the code: `pair_scores` gives 1 if the tolerated score exceeds the broken one, 0.5 on exact equality, 0 otherwise (`src/foldrecall/stats.py`, VERIFIED). Exact float ties are kept as ties, not broken by a secondary score.

**Noise floor (required).** ESMFold's ESM-2 branch runs in fp16 (`fp16_esm`, VERIFIED in `src/foldrecall/baselines.py` load code). Sub-Å displacements can be numerical noise. Register: fold each of 20 WT sequences twice in fp32 and once with a different batch composition; the WT-to-WT displacement sets the floor. A readout whose effect is below the floor is reported as "not resolved".

## 2. Causal controls (same spirit as parts 1-2)

Each control answers a different question; all use the same 96 units and the same pair outcome.

1. **Mask the substituted residue** (X, the unknown token; `MASK_CHAR = "X"` in `finetune.py`, VERIFIED). D = score(masked at site) minus the mean score with three control residues masked (same ≥3-residue distance rule as `control_positions`). Reading: if the engine reads the residue, masking should raise harmful variants more than harmless ones. Check that ESMFold and AF2 accept X (INFERRED: both do with a warning; to be verified on the cluster before registration).
2. **Give the WT for the pair.** Structural response is already WT-relative, so this is the "what changed" condition. Its effect on variant-only readouts is nil by construction; it is run only to show the WT-relative primary is not a different thing from what the WT-informed rules in `baselines.py` measure.
3. **Shuffle residues, keeping composition** (3 shuffles per variant, `shuffled_variants`, differing at ≥50% of positions). Reading: if shuffles keep the pair accuracy (within 0.10, the `COMPOSITION_MARGIN` already registered in part 2), the engine's signal is composition, not order. Shuffles of harmful variants are not a physically meaningful sequence, so a high shuffle score is itself a warning sign.
4. **No-effect null.** Pairs share the new residue. A score that depends only on the new residue (`mut_identity`) ties exactly at 0.5 on every pair (VERIFIED, `baselines.py`). Run it as a built-in check that the pairing and tie handling are correct: it must return 0.5 exactly.

What each control would show:
- Engine reads the residue: masking separates harmful from harmless (D broken > D tolerated), shuffles lose accuracy, WT-relative displacement beats variant-only pLDDT.
- Composition only: shuffles keep the accuracy and masking changes nothing.
- Recall/memory: not testable here beyond the leakage strata in section 3; a model that has seen the structure gives high pLDDT for both members of a pair and no response.

## 3. Leakage and recall strata

Provenance (VERIFIED, `results/tables/strata_provenance.csv`, columns `provenance`, `verified_pdb`, `unit_corrected`): natural, natural_construct and design. Row counts per stratum (45 natural, 44 designed, and constructs) are as given in the brief and were not recounted here.

Record per domain, at each engine's own cutoff:
- **PDB relative**: mmseqs2 search against PDB seqres, E ≤ 1e-3, released before the engine's training cutoff. Record the best E and the entry.
- **AFDB relative**: same against AlphaFold DB, since AF2 and ESMFold-era systems were trained with or distilled from predicted structures (INFERRED).
- **Design domains**: no PDB entry; record the AFDB hit only.

Engine cutoffs: ESMFold v1 and AF2 cutoffs must be taken from their papers before registration (not checked here: INFERRED ESMFold ~2020, AF2 2018-04-30). Boltz-2 cutoff not checked.

Analysis: unit accuracy against a relative flag (yes/no) for each engine, with interval and a permutation of the flag only between units of the same provenance (the stratified test used in part 2 and arm O). Registered question: does the primary readout's accuracy depend on having a relative, beyond provenance? Reading: "recall helps" only if the difference is positive with Holm p < 0.05. Otherwise "not shown".

## 4. Statistical frame

- Units: the 96 corrected units, with the 100 registered units reported beside them. Each unit weighted equally.
- Intervals: unit bootstrap, 10,000 draws, seed 0 (`stats.unit_bootstrap_ci`, VERIFIED).
- Test vs chance: sign-flip on per-unit (unit accuracy − 0.5). With 96 units the exact test is out of reach, so Monte Carlo with 200,000 draws, seed 0, +1 correction (`stats.sign_flip_test`, VERIFIED). Floor p ≈ 5e-6.
- Sign convention: positive = the engine's direction (tolerated higher). For D (masking), the contrast is mean over units of [D broken − D tolerated]; positive = masking raises harmful variants more, which is what reading predicts (as in `part2.masking_test`, VERIFIED).
- Family: Holm over the registered primaries only, one per engine: ESMFold local pLDDT, ESMFold WT-relative response, AF2 local pLDDT, AF2 WT-relative response (family of 4, plus masking and shuffle tests in a second family of 4). Secondary readouts: intervals only.

**Reading rules (fixed now).**
- "Engines read the substitution" if the WT-relative primary has a unit-accuracy interval above 0.5, Holm p < 0.05, **and** the paired difference against variant-only local pLDDT is positive with an interval above 0, **and** the composition control loses more than 0.10 of accuracy.
- "Engines do not read the substitution" if the WT-relative primary's interval includes 0.5, or its interval sits entirely below the variant-only readout's.
- "Composition only" if shuffles keep the accuracy within 0.10 and masking shows D broken − D tolerated with an interval including 0.
- Anything else: "not decided".

## 5. Compute and logistics

Sequences per engine: 400 variants + 100 WT = 500 base folds. Controls on ESMFold only: 400 masks × 4 (site + 3 controls) = 1,600; 400 variants × 3 shuffles = 1,200. Total ESMFold ≈ 3,300 folds; AF2 base only (500) unless the ESMFold result justifies controls, to be decided before running.

Time estimates (INFERRED, not measured here): ESMFold v1 at 50-150 residues is well under a second per fold on a modern GPU, so 3,300 folds is minutes to about an hour on <node-1>. AF2 via colabfold-cuda: the vendor reports 1.69 s end-to-end and 0.96 s folding-only for 512 residues on A100 (VERIFIED from the project page, vendor-measured); 100-residue sequences should be faster; batching and model load dominate.

Install (VERIFIED from the GitHub README, https://github.com/sokrypton/colabfold-cuda):
- Requires a GPU of compute capability 7.5 and up, CUDA 12.x or 13.x, and "12.8 or newer for Blackwell". <node-1> is sm_120 (RTX PRO 6000), so the build must target that arch (`bash build.sh --archs="120"` or the default detection). Not verified on this node.
- Clone, `bash build.sh`, then `./cf-af2` (AF2 model_1_ptm weights ~74-117 MB, downloaded to `~/.cache/localfold` or `--weights-dir`). Note: a cached weights directory must not sit in `$HOME` (home caches live on shared storage; set `--weights-dir` to the project area).
- Licence: AF2 parameters CC BY 4.0. AF3-lineage weights (including Boltz-2 in `./cf-af3`) have different terms; AF3 is non-commercial academic only (VERIFIED from README). Boltz-2 licence not checked.
- ESMFold v1 already runs on the cluster (existing cache, no network).

Storage: 500-3,300 PDB files of about 100 KB each per engine is under 1 GB; weights under 1 GB. Well inside the 50 GB limit.

Order (cheapest first): (1) ESMFold v1 base + controls; (2) AF2 model_1 single-sequence base via colabfold-cuda; (3) AF2 controls only if (2) shows a response; (4) Boltz-2 only if both earlier steps leave the question open. No engine is run until the protocol entry is registered.

Ownership: GPU use by this study belongs to WP1's 15-minute allowance or a later registered slot, not assumed here.

## 6. Expectation

- Variant-only pLDDT already reaches 0.918 on these pairs (VERIFIED), so the structure engines clearly carry substitution-sensitive signal in the confidence head. That is most likely a burial/hydrophobicity effect, which the burial rule (0.943) matches.
- Literature (from memory, INFERRED, not checked here): AlphaFold2 and ESMFold-family predictions are known to be weak predictors of point-mutation ΔΔG, and most point mutants move the predicted backbone by a fraction of an Ångström, comparable to the noise floor. Expect the WT-relative response to be near chance or weak, and the composition and burial controls to explain most of any variant-only pattern.
- Probabilities: clear positive for WT-relative response beyond variant-only pLDDT ~15%; clean negative with controls ~65%; inconclusive ~20%.

## 7. Draft registration text (for PROTOCOL.md; do not paste before review)

* 2026-12-09 HH:MM, **REGISTERED, NOT RUN: arm S, do structure-prediction engines read a substitution?** (`src/foldrecall/struct_engines.py`, `steps/run_struct_engines.py`, `steps/analyze_struct_engines.py`, `docs/p3/WP4_variants.md`). A post hoc addition to the matched-pair benchmark, designed after arm O and the burial analysis, before any structure engine has been run on these items. **Question.** Does the structural response of a structure-prediction engine to a single substitution carry the stability signal beyond what the engine's variant-only confidence already gives, and is any such response more than composition? **Items.** The 400 test variants of the 200 pairs (96 corrected units, 100 registered units beside), their 100 wild types, and for ESMFold v1 only: masks (the substituted residue and three control residues, X) and three residue shuffles per variant. **Engines.** ESMFold v1 (primary; existing cache), AlphaFold2 model_1_ptm single-sequence through colabfold-cuda (replication); no third engine is registered now. **Readouts and primaries (fixed).** Score orientation: higher = tolerated. ESMFold and AF2 local pLDDT over ±8 residues of the site (variant-only). WT-relative response: minus the mean per-residue C-alpha displacement within ±8 residues after superposition on the engine's WT prediction. Secondary, intervals only: mean pLDDT, pTM, mean PAE to the site, global RMSD, TM-score, lDDT, distance-map change. Pair outcome 1 / 0.5 / 0 as in `stats.pair_scores`. **Noise floor.** 20 WT sequences folded twice in fp32 and once with different batch composition; displacements below the floor are "not resolved". **Controls.** (a) D = score with the site masked minus the mean of three control masks; test is the mean over units of [D broken − D tolerated]. (b) Shuffles keeping composition; composition margin 0.10. (c) The no-effect null: `mut_identity` must return 0.5 exactly. **Statistics.** Units as above; unit bootstrap 10,000, seed 0; sign-flip Monte Carlo 200,000, seed 0; Holm over the four primary tests (ESMFold and AF2, local pLDDT and WT-relative response); masking and shuffle tests in a second Holm family of two per engine. Strata: provenance (natural, natural_construct, design) and relatives in PDB or AFDB at each engine's cutoff (mmseqs2, E ≤ 1e-3), tested by a flag permutation within provenance. **Reading rules, fixed now.** "Engines read the substitution" if the WT-relative primary's interval is above 0.5 with Holm p < 0.05, its paired difference from the variant-only local pLDDT is above 0, and shuffles lose more than 0.10. "Engines do not" if the WT-relative primary's interval includes 0.5 or lies below the variant-only readout's. "Composition only" if shuffles stay within 0.10 and the masking contrast's interval includes 0. Otherwise "not decided". A relative in the PDB or AFDB helps only if its difference is positive with Holm p < 0.05. **Limits.** Pair accuracy on a single engine is not a stability predictor; the tests cover reading, not prediction. Point mutants at 50-150 residues may sit below the noise floor. No engine's training cutoff is assumed beyond what its paper states. **Cost.** No API credit; ESMFold on the cluster; AF2 weights ~0.1 GB under `--weights-dir` on shared storage; GPU only in a registered slot.

## 8. What I could not check

- Whether ESMFold and colabfold-cuda accept X, and the exact engine training cutoffs (no source read).
- Boltz-2 and AF3-lineage licences and install on sm_120 (not checked).
- Row counts of the strata (45/44) and the 400 items (taken from the brief; the local `results/tables` directory was empty, so the pair-level table `b2_pairs.csv` could not be read).
- Timing on <node-1> (estimates only).
- The "structure predictors and point mutations" literature claims are from memory and need citations before any paper use.

Sources: https://sokrypton.github.io/colabfold-cuda/ ; https://github.com/sokrypton/colabfold-cuda ; repo files PROTOCOL.md (arm O results), README.md, src/foldrecall/baselines.py, stats.py, part2.py, finetune.py, results/tables/strata_provenance.csv.
