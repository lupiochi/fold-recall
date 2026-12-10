# Part 4: an OLMo that folds from the sequence alone, and moves (design, 9 Dec; updated 16:20)

Why this exists: the author's correction of 9 Dec ("giving them a template is cheating; read what RumiFold did; I want something very similar").
The template channel of part 3 turns the folding question into a lookup, so it is kept only as an ANALYSIS (how much a model recalls) and as a
BASELINE (nearest-structure lookup), never as an input of the main model. Source read in full on 9 Dec: arXiv 2611.29444 (Lu, Bau, Jin), pages 1-14 and 17-24 of the PDF;
the page, equation and table numbers below are the paper's.

## What RumiFold does (first-hand)

- **Input: the sequence only.** A frozen ESM-C-6B encoder gives the final-layer vector of each residue (2560-d). No template, no MSA, no retrieval (Sections 1, 3.1). Retrieval appears only as a BASELINE: "lookup in its input embedding" (Fig. 4b) and
  every function result is stratified by sequence identity to the training set (Section 2).
- **Bridge (Eq. 1, Eq. 4):** h0_i = lambda * LayerNorm(W LayerNorm(e_i) + b) (+ a learned "chain start" vector), lambda = RMS entry of the LLM's token-embedding matrix, so a residue enters at the scale of an ordinary token. Replaces the token embedding.
- **Trunk:** Qwen3-8B, all 36 blocks FROZEN, LoRA rank 256 on q,k,v,o and the three MLP projections (~700M trainable parameters).
- **Three passes with the same weights (Section 3.1, Fig. 9):** two FOLDING passes over the protein alone with the causal mask REMOVED (every residue attends to every residue); the first pass is recycled into the second,
  h_in = h0 + lambda * tanh(g) * LayerNorm(s1), g a learned scalar initialised to 0, and the first pass runs WITHOUT gradient (A). Then a causal QUESTION pass in which the text attends to the keys and values of the second folding pass at every layer ("the protein memory");
  the protein never attends to the question, so the structure cannot depend on what is asked.
- **Structure head (Section 3.1):** ONE linear layer (about 45 thousand parameters) on the LayerNorm of the second pass's final states, per residue: 9 numbers = a position t_i and two vectors that are Gram-Schmidt orthonormalised into a rotation R_i; backbone atoms N, C-alpha, C = R_i u_a + t_i with fixed idealised local coordinates u_a.
  NO pair representation, NO distogram, NO diffusion.
- **Loss (Eq. 5-6, A.2):** frame-aligned point error (FAPE) of AlphaFold2: d_ij,a = || T_i^-1 p_j,a - T_i*^-1 p*_j,a ||, clipped at 10 A, a tenth of the uncapped error added back; plus 0.5 * bond-length term (consecutive residues, difference from the true bond length) and 0.01 * clash term (atoms closer than 1.5 A).
  AdamW, lr 1e-4, weight decay 0.01, gradient clip 1.0, batch 24 assemblies.
- **Data (3.2, A.3):** PDB biological assemblies released up to 1 Jan 2022 (X-ray/cryo-EM <= 3.5 A, >= 30 residues per chain) plus AlphaFold-database models with global pLDDT >= 70: about 1.6 million assemblies of up to 2,048 residues; AFDB chains with >= 30% identity to a CAMEO22 or CASP14 target removed with their clusters.
- **Four cumulative stages (Fig. 2, gated by performance, not schedule):** (1) fold (updates 0-9k) until held-out lDDT about 0.7; (2) structural questions whose answers are COMPUTED FROM THE MODEL'S OWN PREDICTED COORDINATES (distance between two residues, burial, contacts), a quarter of them on a deliberately noised fold so that answers cannot be read from the encoder features (B);
  (3) function (GO/EC/residue labels, screened against the test sets at 30% identity with MMseqs2); (4) task fine-tuning. Language replay (Tulu-3 prompts, KL to the base model) throughout. About three weeks on 8 A100 for stages 1-3.
- **Results (Fig. 3, Table 6), single-sequence folding, C-alpha TM-score:** FoldBench monomers (334) RumiFold 0.840, SimpleFold-700M 0.832, ESM3-open 0.783, DPLM-2 0.709, ESMFold 0.871 (a pair-representation model, shown as a reference ABOVE it), AlphaFold3 0.937 (with MSA);
  CASP16 0.714; CAMEO22/CASP14 (screened at 30%) 0.805/0.522 against SimpleFold-700M 0.816/0.575.
- **Tests that the model USES its biology (Sections 5-6, B.1, C.1, D):** a matched "no folding" control (same bridge, LoRA and data, adapters never trained to fold) and a "ESMFold2 states in place of folding" control; mutate-an-annotated-residue-and-RESTORE-only-its-memory (32% of answers lost, 90% of those recovered by restoring the memory at those residues, 3% at other residues);
  zeroing attention heads (the contact heads are the heads that match repeated tokens in the base LLM); a text-pretraining control (pretrained vs from-scratch vs shuffled weights): with the base frozen the pretrained LLM helps by 0.05-0.08 lDDT, with all weights trained the advantage is gone by 16k updates (C.1).
- **Costs and limits they state (7):** backbone only; comparable to, not better than, dedicated folders (SimpleFold is ahead on lDDT, on CAMEO22 and CASP14); 14-21 points lost on general language benchmarks; only the final encoder layer used.
- There is NO reinforcement-learning component in this paper (an earlier note of mine said there was a "RumiFold-RL"; a search finds none).

## What we build (the part-4 model, called LMFold here)

Same strategy, our own choices, at the scale of a day of GPU:

| | RumiFold | LMFold (ours) |
|---|---|---|
| Encoder | frozen ESM-C-6B, final layer | frozen ESM-2 650M, final layer (ESM-C 6B is not open; features already cached) |
| LLM | Qwen3-8B, frozen, LoRA r256 | **OLMo-2-1124-7B**, frozen, LoRA r64 (same projections); fully open data, so a corpus audit is possible |
| Bridge | Eq. 1 | the same form (`fold3_llm.BridgeProjector` is close; the new one follows Eq. 1 exactly) |
| Passes | 2 bidirectional folding passes (+ question pass) | the same two folding passes with recycling (the question pass belongs to later stages) |
| Head | linear, frames, FAPE + bond + clash | the same (`foldrecall.lmfold`) |
| Data | 1.6 M assemblies | PDB chains released <= 2023 (our split) + the AFDB pool (33,372 chains), 30-256 residues |
| Template / MSA | none | **none** |

Evaluation (what we already have, reused): the 2,173 test chains released from 2025 (490 clusters), relatedness strata to the training set, full-length TM-score, ESMFold as the reference ABOVE us, a nearest-structure LOOKUP (the template-only model of part 3) as the recall baseline, a specialist head on the same frozen encoder (S-ESM without templates) as the SimpleFold-like baseline, and the residue-shuffle test.
Causal tests in the spirit of Section 6: residue shuffle; the part-1 matched pairs (does the predicted structure respond to the substitution; mutate-and-restore of the fold memory at the mutated residue); the pretrained-versus-random-initialised OLMo control of C.1.

Registered as Amendment 6 (PROTOCOL.md): arms P4-LLM (pretrained OLMo), P4-LLM-R (random-initialised OLMo, the text-pretraining control), P4-SCR (a transformer trained from scratch on the same ESM-2 vectors, learning rate searched on validation); one Holm family P1-P3.
Built: `lmfold.py` (frames, head, loss), `lmfold_llm.py` (bridge, bidirectional OLMo, two passes, `ScratchTrunk`, bidirectional guard), `p4_train.py`, `p4_predict.py`, `p4_features.py`, `cluster/p4_arm.sh`; tests in `tests/test_lmfold*.py` and `tests/test_p4_*.py`.

## Stage 2: fold notes, a verifiable rationale that the fold is conditioned on (design; Amendment 7 is written BEFORE any run of it)

**Why this and not something else (the author, 9 Dec): an extra deep-learning element must follow from the goal, which is an approach to train an LLM to fold by reasoning well.** (An implicit transfer operator was tried as an idea and withdrawn: it adds dynamics, which is not the goal.)
RumiFold's text never influences its fold (the protein is read before and without the question), so its language ability is not used to fold. Here the LLM first WRITES a short structural rationale from the sequence, and the fold is predicted conditioned on that rationale.
**The argument that it can help, and the argument that it may not.** For: (1) a regression head trained with FAPE returns something close to an average over structures the sequence allows, which is blurry exactly where the sequence is ambiguous (which strands pair, in what order, parallel or anti-parallel); a discrete written commitment
picks one mode and the fold that follows is sharp; (2) writing is serial computation, so each decision can use the ones before it; (3) a written rationale can be checked against the structure that follows from it, which gives an unsupervised verifier at test time (sample several rationales, fold each, keep the one whose fold agrees best with its own rationale) and
a handle for editing (change a pairing, see the structure follow). Against: the same trunk holds the information the rationale is made of, so the gain may be nothing; then the result is "writing a rationale does not help folding at this scale", reported as such, together with how faithful the notes are.
**Rationale = "fold notes", computed deterministically from the backbone.** `src/foldrecall/notes.py` (removed; see the as-run tag `as-run-2026-12-10`): DSSP-style secondary structure (H, E, coil) as segments with sequence numbers, strand pairings from the hydrogen-bond ladders with their orientation, element packing from CA contacts, rendered as a few hundred tokens of plain text that parses back exactly.
They are exact (never written by a model), so they are the supervision, and the same extractor applied to a PREDICTED backbone says whether the notes and the fold agree. This is the "rationalisation with a hint" of STaR (the teacher sees the answer), with a programmatic teacher.
**Layout.** [prompt] [protein, bridged ESM-2 slots] ["Fold notes:"] [notes tokens, end]. Pass G (writing): the protein tokens see each other (as in stage 1) but not the notes; the notes see the protein and earlier notes (causal); language-model loss on the notes. Pass F (folding): everything sees everything; the frame head reads the protein
positions; recycling from the protein states of pass G (as in stage 1). During training F is given the true notes, corrupted with some probability (shifted boundaries, dropped or flipped pairings) so that the fold learns to treat the notes as a hint to check against the protein, not as an answer to copy, because at test time the notes are the model's own.
**Warm start** from the trained P4-LLM (stage 1 first, then the rationale, as RumiFold's cumulative stages). **Arms (same extra steps, same data and recipe):** C = continue stage 1 without notes (the compute-matched control); A = notes as an AUXILIARY loss only (written, but the fold does not see them; isolates "learned to write" from "reads its own notes"); R = notes visible to the fold.
**Tests (to register):** N1 R(own notes) minus C; N2 R(own notes) minus A; N3 R(own notes) minus R(notes of another protein of similar length): the fold must use the notes; N4 R best-of-8 by round-trip consistency minus R greedy: does test-time sampling with an unsupervised verifier help. Reported, not tested: R with the TRUE notes (a ceiling that shows how much structure the notes carry), notes quality
(Q3, pairing and packing F1, share parsed) by relatedness stratum, edit experiments (flip one stated pairing and measure whether the contact follows). **Not done:** reinforcement learning or expert iteration on the notes (a later round, with the TM-score as the verifiable reward), a text-pretraining control for stage 2 (a random-initialised stage-2 arm), seeds.

## The engineering layer (already in the repo; part 4 plugs into it)

The repository already has the pieces that serve and check a structure model: `foldtool.py` (engines as adapters, calibrated confidence), `foldserve.py` (the same tool as an MCP server and a FastAPI app), `foldagent.py` (a LangGraph agent whose prose is checked number by number against the tool's output),
`provenance.py`, the registered analysis scripts and CI. Part 4 adds an engine adapter for LMFold (sequence in; backbone, the written fold notes, their round-trip consistency as the confidence signal, and the checkpoint and code hashes out), tested with a fake model on CPU like the other engines. Nothing is rebuilt.

## Interfaces (so that the parts can be built in parallel)

1. **Backbone data** `$E/fold-recall/p3/bb/coords_bb_{train,val,test}.npz` and `coords_bb_afdb.npz`: key = chain_id of the existing `chains_*.csv` / `afdb/chains_afdb.csv`, value float32 (L, 3, 3) = N, CA, C per residue, NaN where an atom or residue is unresolved; the CA slice equals the existing CA coordinates wherever those are finite.
2. **`src/foldrecall/lmfold.py`**: `IDEAL_BACKBONE`, `frames_from_backbone`, `LinearFrameHead`, `fold_loss`, `ca_trace` (specified in the brief of its work package).
3. **Trunk, trainer, predictor** (`src/foldrecall/lmfold_llm.py`, `steps/p4_train.py`, `steps/p4_predict.py`): written by the lead; they call 1 and 2 as specified here.
