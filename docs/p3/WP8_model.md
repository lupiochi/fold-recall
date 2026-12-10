# WP8: a trainable structure component for part 3 (three designs, ranked)

Status: proposal only. Nothing registered in PROTOCOL.md, nothing run, no file in the repo edited. Labels: VERIFIED (seen in a source or read in code) or INFERRED.

## What exists (VERIFIED, read-only)

- `src/foldrecall/fold3_model.py`: `StructureHead` (LayerNorm, linear projection to 128, pair map from left and right terms plus a relative-position embedding, six dilated residual blocks at 64 channels, 32-bin distogram, torsion head), `targets`, `structure_loss` (distogram CE plus 0.1 times torsion CE), `scramble_structures` (control S0), `length_batches`. Never run.
- `src/foldrecall/fold3.py`: 32 distance bins (2 to 22 A plus a tail bin), 36 torsion bins, `tm_score` (TM-score with a fixed correspondence), `lddt_ca`, `contact_precision`, `reconstruct` (L-BFGS from a distogram, CPU), `onehot_maps`.
- `src/foldrecall/fold3_templates.py`: `thread` (template coordinates placed by an alignment), `fill_by_interpolation` (the lookup row), `complete` (template core plus engine model superposed on it), `Router` (least squares on six features, fitted on validation only), `isotonic_fit`.
- Gap: the head has no template input channel. Designs A and B both need one.

## Design A (build first): a template-switchable distogram head on frozen ESM-2

- **Hypothesis.** Once templates are a controlled input (on, off, or a wrong template), the head's error on test chains splits into a recall part (copy from template) and a read part (predict from sequence embedding). The read part is what matters for novel folds.
- **Inputs.** Frozen ESM-2 650M last-layer residue vectors (1280-d, computed once). Template channel: the 32-bin distogram of `thread` plus `fill_by_interpolation` (or a zero map with a mask bit where the template is absent), and template identity, coverage and log E broadcast over the pair map.
- **Targets and loss.** Existing `structure_loss` (distogram CE plus 0.1 torsion CE). The only architectural change is a linear map of the template channel added to the pair map before block 1.
- **Data.** Train PDB chains with release date up to 2023-12-31 (25,209). Val 2024 (1,155) for early stopping and for fitting the router. Test 2025-01-01 or later (2,661), touched once. Templates for train chains come from the other ≤2023 entries, excluding the chain's own PDB entry. Templates for test come from the ≤2023 pool, as registered.
- **Leakage controls.** (1) Compare the identity histogram of train-to-pool templates with the test-to-pool histogram; if they differ, reweight train by identity bin before training. (2) ESM-2 was trained on UniRef data from before its own cutoff, so embedding recall is possible and is reported as a stratum, not hidden. (3) ESMFold v1 saw PDB to about 2020 (from the brief, INFERRED for the exact cutoff). It is a baseline, not a training signal here.
- **Switch conditions, all evaluated on test.** Real template; template off (zeros plus mask bit 0, trained with template dropout p = 0.3); shuffled template (a template of an unrelated chain of similar length from the same identity stratum). Output: TM-score per stratum with `reconstruct` on CPU across about 60 workers.
- **Baselines.** Template lookup (`fill_by_interpolation`), template-completed (`complete`), ESMFold v1, the existing `scramble_structures` control (S0), and the router of `fold3_templates.Router` over the head.
- **Reading rules (fixed now).** Primary: test TM per stratum, cluster bootstrap 10,000 over homology clusters, sign-flip test on the paired difference (real minus off, real minus shuffled), Holm across strata. Read = real minus off; recall = real minus shuffled. Three seeds, mean and SD, claims only where all three agree.
- **Compute.** Embeddings about 0.3 GPU-h. Training 3 seeds at about 1 GPU-h each (INFERRED: a 6-block 64-channel 2D net at L up to 256 is small). Inference and reconstruction mostly CPU. Total about 4 GPU-h.
- **Expected effect (INFERRED priors).** Real minus off at identity of 90 percent or more: +0.05 to +0.10 TM. Below 30 percent identity: within ±0.01. Shuffled close to off in the low strata.
- **Null meaning.** If real minus off is about 0 at high identity, the head ignores the channel (or ESM-2 already carries the family). Report as a negative, not a failure of the write-up. If real and shuffled are equal, the head uses a generic prior, not the template, and the "read/recall" claim is dropped.
- **Novelty vs prior work.** RumiFold (arXiv 2611.29444, VERIFIED abstract) learns folding inside an 8B chat model; it does not expose templates as a switchable input. Calpha (arXiv 2611.20986, VERIFIED abstract) feeds ESM2 features into Qwen3.5-9B and a pretrained SimpleFold head; it uses no template channel. SimpleFold (arXiv 2509.18480, VERIFIED via search snippet) is a flow-matching model with no templates. The controlled recall/read split is the contribution.
- **Risk.** Low to medium. Main risk is a pair channel that the head ignores. The mitigation is the shuffled control, which is registered.

## Design B (build second): a multi-engine critic and router, with cutoffs checked

- **Hypothesis.** Engine confidences plus inter-engine agreement predict the TM-score of each candidate better than any single engine's pLDDT. A router that uses this beats the best single engine on the test stratum.
- **Inputs.** Per chain: ESMFold v1 mean pLDDT; AF2 pLDDT and pTM; Boltz-2 confidence; pairwise TM between engines; template identity, coverage and log E; length; resolved share. Target: TM-score against the experimental structure.
- **Engines (colabfold-cuda, VERIFIED on https://sokrypton.github.io/colabfold-cuda/).** The page lists AF2, Boltz-2, Chai-1, OpenFold3 and ESMFold2.1 in one program. Reported times at 512 tokens: a whole AF2 run 1.5 to 8.8 s, and the AF3-family models 2.6 to 8.8 s on A100, 1.5 to 4.9 s on GH200. The page's measured hardware is A100, GH200, RTX PRO 6000 Blackwell and B200, so <node-1> is listed (sm_120 support not verified). The repos linked are github.com/sokrypton/colabfold-cuda and github.com/mirditalab/colabfold-kernels (URLs from the page; not opened, licences unchecked).
- **Leakage controls.** Training cutoffs differ and must be read from each model card before any use: AF2, AF3, Boltz and Chai are believed to predate 2024 (INFERRED from memory, not checked). ESMFold2.1's cutoff is unknown. If any engine saw 2024 chains, that engine is dropped from the critic. Critic trained on val 2024 only, with cluster-grouped CV; tested on 2025+ once.
- **Baselines.** Best single engine by pLDDT; the registered six-feature `Router`; ESMFold v1 alone.
- **Reading rules.** Cluster bootstrap 10,000, sign-flip test, Holm. Full sets only: no selection of chains by an engine's outcome (user rule, memory).
- **Compute.** ESMFold v1 about 1 GPU-h for 3,816 chains (INFERRED). AF2 at 2 to 9 s each: about 2 to 9 GPU-h. Boltz-2 similar. So two heavy engines are 10 to 12 GPU-h, the top of the budget. Stage it: ESMFold plus one heavy engine (about 5 to 6 GPU-h), then the second engine only if the first passes its kill check.
- **Expected effect (INFERRED).** A gain of 0.01 to 0.03 mean TM over best single-engine pLDDT. Smaller than design A's effect.
- **Null meaning.** If the critic does not beat pLDDT, consensus adds nothing beyond confidence and the router stays as it is.
- **Novelty.** Low to medium. Confidence-to-quality estimation is established. The new part is multi-engine agreement with cutoff-clean training data, and the router in `fold3_templates.py` already exists. An LLM that "reads the critic output" would need a local model (no API credit); it adds little scientifically and is not recommended.
- **Risk.** Medium-high: weights and licences, GPU fit on sm_120, and wall time. The job ends 2026-12-10 17:40, so the full engine run is probably out of reach. Design B is more likely to be a stated plan than a result.

## Design D (control only): does text pretraining help the structure head?

- **Hypothesis.** OLMo-2-7B hidden states at residue tokens, through a LoRA budget equal to a random-initialised model with the same architecture, give better distograms than random weights. Then a shuffled-sequence test checks whether the model reads sequence order.
- **Inputs and loss.** Residue hidden states from OLMo-2-7B (or random init), the existing `StructureHead`, `structure_loss`. Shuffled-sequence control: shuffle residues, keep coordinates.
- **Compute.** About 1 GPU-h per run, 2 arms times 3 seeds, so about 6 GPU-h (INFERRED).
- **Expected.** Pretrained beats random on contact precision, mainly at short range; both are far below ESMFold on TM. The point is the control, not the score.
- **Kill.** If after 1 seed the pretrained-minus-random difference has a CI crossing 0 at 2 GPU-h, report text pretraining as not helping for this head.
- **Risk.** Low for the science, but it does not compete with RumiFold and it duplicates arm S.

## Design E (cheap probe, optional): point-mutant robustness of the prediction

- Run ESMFold v1 on wild type and single-site variants of the 200 Part 1 pairs (about 400 runs, under 1 GPU-h, INFERRED). Ask whether the predicted change at the substituted site tracks the measured stability label. Cheap, ties to Part 1; not a trainable component. Fold it into design A as a diagnostic.

## Design C (drop): distilling the consensus into a student

- A student needs engine labels on tens of thousands of chains. At 2 to 9 s per chain for one heavy engine, labels alone use most of the 25 GPU-h. A student is also capped by its teacher, and the page already shows 1.5 to 9 s end to end, so a speed claim is weak. Drop.

## Budget and ranking

| Design | GPU-h (estimate) | Role | Kill criterion (number and time) |
|---|---|---|---|
| A switchable template head | about 4 | build first | After 1 seed and 1.5 GPU-h: if the head does not beat template lookup by 0.02 TM at identity of 90 percent or more, stop the head. If shuffled is within 0.01 of real at identity of 90 percent or more, drop the "read" claim. Hard cap 6 GPU-h. |
| B multi-engine critic | 10 to 12 | build second, staged | After ESMFold plus one engine (about 6 GPU-h, or by 2026-12-10 12:00): if the critic does not beat best single-engine pLDDT by 0.02 mean TM with a CI excluding 0, stop. If an engine's weights or licence block it by 2026-12-10 12:00, drop the engine. |
| D text-pretraining control | about 6 | control, only if time | After 1 seed and 2 GPU-h: CI crossing 0, report as null. |
| E mutant probe | under 1 | optional diagnostic | Run only inside A's write-up. |
| C distillation | n/a | drop | n/a |

Total for A plus B plus D plus E is about 21 to 24 GPU-h. Wall time is the binding constraint: about one day until the job ends, so only A is realistic to finish. B should be a plan, not a result, unless engine setup is quick.

## Honest limits

- No design here beats ESMFold v1 on general TM. A distogram head trained on 25k chains on frozen ESM-2 will not. The defensible headline is the controlled recall/read split and the router's calibrated gate, not a new state of the art. RumiFold's own Figure 3 has the open ESMFold reference above RumiFold (from the brief; RumiFold text not re-read).
- The 2024 and 2025 windows are clean for the old engines only if their cutoffs are as believed; this is INFERRED until the model cards are read.
- Not checked: the registered text of part 3 in PROTOCOL.md (my shell grep was blocked by a hook and I could not read it); the colabfold-cuda repos and licence; SimpleFold2 (arXiv 2612.08478) beyond its search snippet; RumiFold's FoldBench and CASP16 numbers (only the brief's figures); prior work on template dropout and template-switchable heads (searched, the search tool was blocked, so no citations are given).

## Recommendation

Build A first. Make B a stated second step with the cutoff check and the engine gate. Run D only if time is left, and drop C. Confidence: high that A is feasible in the budget and gives a clean test; medium that it yields a publishable effect; low that any of this reaches RumiFold's accuracy. What would change my mind: ESM-2 embeddings already reach the template-on accuracy without a template (then A's read claim collapses to a null), or colabfold-cuda installs and runs on <node-1> in under an hour (then B moves up).
