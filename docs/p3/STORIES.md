# Which stories can the paper tell (9 Dec, 13:10)

Written after the author asked: "if we could train (or post-train) OLMo to understand pLM embeddings and the protein structure biology and biophysics in detail, it should be good?" Tags: VERIFIED = run or read in a table; INFERRED = reasoning; INTERIM = computed on the arms finished so far (the registered Holm families are recomputed when every arm exists).

## The short answer to the idea

"Good" has to be made specific, because three different things can be meant.

1. **A better folder than ESMFold: no.** INFERRED. All the structural information an LLM could use sits in the ESM-2 vectors, in a retrieved template, and in the few thousand PDB chains we train on. An LLM between them can recombine that information; it cannot add to it. ESMFold has a 48-block trunk trained on far more structures. The interim S-ESM-T row says the same about our own head: 0.594 TM without a template against 0.866 for ESMFold (VERIFIED, INTERIM).
2. **A model that is not worse than the specialist while being able to use language: plausible, and testable now.** The bridge arm (Amendment 5) feeds the frozen ESM-2 vectors into OLMo through a trained projector, with LoRA, and reads the structure head off OLMo's states. The pre-registered question is non-inferiority to the plain ESM-2 head (margin 0.02 TM), plus whether OLMo's text pretraining matters at all once the pLM supplies the sequence (random-initialised OLMo as the control).
3. **A model that "understands biophysics in detail": only as far as we can measure it.** Measuring it needs tasks with ground truth computed from the experimental structure (burial, secondary structure, contacts) and a temporal split. That is a separate build (see story 6). Nothing in this paper may say "understands" without such a measurement.

Prior art (checked 9 Dec, from summaries): Calpha (arXiv 2611.20986, reported by secondary sources) trains Qwen3.5-9B on ESM2 features with a SimpleFold head and is reported within noise of an ESM2-3B + head baseline at 100-299 residues; Prot2Chat, ProteinGPT and PQA wire protein encoders into LLMs for question answering. So the bridge itself is not new and is not sold as new. What is ours: the controlled ladder (text-only OLMo, bridged OLMo, random-initialised OLMo, the ESM-2 head, the scrambled-structure control) on a temporal PDB split with relatedness strata, and the template switch.

## The spine: one paper, "Read or recall?"

The thread across parts 1-3: when a model predicts a protein property, is it reading the input or recalling something it was shown? Part 1 asked it of LLMs on stability. Part 3 asks it of structure folders, where we can intervene: give the model a similar known structure, withhold it, or give it the wrong one.

| # | Story | Claim the data can carry | Evidence now | Status | Shows (skills) | Main risk |
|---|---|---|---|---|---|---|
| 1 | **Recall is a switch you can audit** (retrieval for structure) | A folder given a retrieved structure copies it; the gain on chains with a close relative is large, the template content is what is used, and without a template it still reads the sequence | S-ESM-T, test, unit = 30% cluster, INTERIM: recall gain (R1) +0.223 TM [0.203, 0.244]; right-template (R2) +0.637 [0.617, 0.656]; reading (R3, vs scrambled-structure control) +0.411 [0.394, 0.428]; shuffling the residues loses 0.411 | S-ESM-T, S0-ESM done; LLM arms training | retrieval-augmented modelling, leakage-aware split, causal controls | the shuffled-content test is out of distribution by construction (story 2) |
| 2 | **The model trusts wrong retrievals, and training can fix it** | A head trained only on real templates collapses when the content is wrong but the claimed identity is high (TM 0.218 against 0.632 with no template); a head trained with wrong-content distractors mostly stops doing so | VERIFIED (family D, registered, final): wrong-content TM 0.565 for S-ESM-D against 0.218 for S-ESM-T (+0.347 [0.328, 0.367]); real-template TM 0.847 against 0.855 (-0.008 [-0.012, -0.004]); reading unchanged (D3 null). It still scores 0.072 below its own no-template level, so the check is partial | done | robustness of retrieval-augmented models; adversarial context | the test wrong content is made like the training distractors; one seed |
| 3 | **Does the LLM add anything?** (ladder) | Four-rung comparison on the same data: ESM-2 head, OLMo reading letters, OLMo reading ESM-2 vectors, the same with random weights | R4, R5, R7 (registered 9 Dec) and B1-B3 (Amendment 5) | LLM arms training, bridge queued | controlled LLM fine-tuning (LoRA, init control), HPC | single seed per arm; PDB-only pool is below the registered size |
| 4 | **A tool, an agent and a router** | A six-feature regression chooses between the engine and the template-completed model better than an LLM agent does; the agent's explanations are faithful | VERIFIED, unit level: router minus engine +0.024 [0.015, 0.035] (U1); agent (Qwen3-14B) minus router: DIRECT -0.025 [-0.031, -0.019], REASON -0.018 [-0.024, -0.014] (Holm 1e-5); agent minus always-engine: DIRECT -0.001 [-0.012, +0.011], REASON +0.006 [-0.005, +0.017]; the agent picks the template for 99.8% (DIRECT) and 87% (REASON) of chains with a hit, the router for 44%: the LLM over-trusts the retrieval, as the head does (story 2); 8.6% of REASON decisions unparsed; explanations pass the number check 98% | done | agent (LangGraph), MCP + FastAPI tool, evaluation of faithfulness | the honest reading is a negative: the agent's value is explanation, not accuracy |
| 5 | **Structure engines and stability** (bridge to parts 1-2) | The part-1 matched pairs are ranked above chance by ESMFold's local pLDDT change and by the WT-relative displacement; the signal vanishes when residues are shuffled, and sits far above the numerical floor | VERIFIED: ESMFold local pLDDT 0.775 [0.713, 0.834], WT response 0.839 [0.781, 0.891], Holm 2e-5; cf-ef2 0.819 and 0.787 (controls not run on it); shuffled-residue accuracy 0.498; floor p95 0.23 against an effect of 1.86 pLDDT | done; the registered verdict reads "not decided" for both engines (WT-relative minus local pLDDT +0.063 [-0.010, +0.138] includes 0, and the masking contrast excludes 0) | experimental design with noise floors and masks | cf-ef2 is not AF2 and its licence is unchecked |
| 6 | **Biophysics questions with programmatic answers** (optional) | An LLM given pLM vectors and post-trained on structure-derived facts answers burial, secondary structure and contact questions on post-2024 structures better than the zero-shot LLM and about as well as the tool route (call the folder, compute from its structure) | nothing yet; no benchmark of this kind was found in two searches (not exhaustive) | NOT built, NOT registered | the closest match to "understands biophysics" | build cost (question generators, a second training run); do it only if 1-5 finish early |

## What goes in the paper, in order

1. Stories 1 and 2 are the result: recall is large, it is trusted blindly, and a distractor-trained head does or does not learn to check.
2. Story 3 places the LLM on that ladder, and is the answer to the author's idea. Either outcome is reportable: "no worse and language-capable" or "the specialist head wins".
3. Story 4 shows the tool and the agent, with the negative stated plainly.
4. Story 5 closes the loop with parts 1-2.
5. Story 6 is a stretch.

## Claims we will not make

- That the trained LLM beats ESMFold or any structure predictor.
- That an LLM "understands biophysics" without a measured task (story 6).
- Anything about the novel stratum from the template: by construction the system equals the engine there.
- That PDB-only arms meet the registered size (G1): they are labelled below size.
- Anything about RumiFold's numbers.
- Chain-level means as headline: the test set has 2,173 chains but 490 units and 673 distinct hit sequences; the unit-level numbers lead (for example the router minus engine is +0.024 per unit and +0.100 per chain).

## Known wrinkle to disclose

The per-epoch validation of every LLM arm (including the bridge) is computed with the model left in training mode, so LoRA dropout (0.05) is active during validation; test predictions use evaluation mode. It adds noise to the checkpoint choice, not bias to the test.
