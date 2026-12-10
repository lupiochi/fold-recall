# Part 2: teach an open LLM to read a mutation, and test whether it reads or recalls

Status: approved by the author on 9 Dec 2026 (OLMo-2, read versus recall, training on matched pairs, a separate
training environment) and registered in `PROTOCOL.md` ("REGISTERED, NOT RUN: part 2, arm F") **before any training**.
Ran 9 Dec 00:55 to 06:44 (see "RUN STARTED" and "RESULT: part 2, arm F" in `PROTOCOL.md`; `cluster/p2_queue.sh`).
Outcome in one line: training lifts the model from 0.56 to 0.80 and the scrambled-label control does not move, but the
registered masking test is null and a variant-only hydropathy rule scores 0.85, so "it reads the substitution" is not shown.
Two follow-ups were registered after the results and run on 9 Dec (`PROTOCOL.md`, 09:42 and 09:57): scoring residue-shuffled
variants (F1 keeps 0.75 of 0.80; the registered rule says "not decided") and the same masking test on Claude Sonnet 5.5
(null, p 0.80, an effect as large as the whole gap excluded).
`PROTOCOL.md` is the authority for every number and rule; this page gives the reasoning behind it. It replaces the
first draft of the same day, which contained two mistakes that the pool count and a second look exposed (a "restore
elsewhere" control that is empty for single substitutions, and a pool described as larger than it is).

## 1. The question and why it is not a copy of RumiFold

Part 1 (arms M, L, P, R, T, W, O, G) says: given only the variant sequence, frozen LLMs cannot tell a harmful
substitution from a harmless one, and the pairs become easy once the model is told what changed. Part 2 asks the
constructive question: **can an open LLM be trained to read the substitution, and can we show that it reads it
rather than recalls the protein?**

RumiFold (Lu, Bau and Jin, arXiv 2611.29444) trains Qwen3-8B with LoRA, a frozen ESM-C encoder and a staged curriculum
to fold proteins, then proves by interventions (mutate, restore, edit the memory) that the answers use the fold. We
take the method, not the model or the task: train, then prove input use causally, with leakage-stratified evaluation
and a lookup baseline. What differs:

| | RumiFold | here |
|---|---|---|
| base model | Qwen3-8B | **OLMo-2 7B** (open weights *and* open pretraining corpus, already searched in measurement C) |
| task | fold, then function | **one substitution: stable or not**, scored on matched pairs against measured dG |
| training signal | FAPE structure loss, GO terms | measured stability of single substitutions, in pairs matched on the new amino acid |
| proof of input use | mutate catalytic residues and restore the memory | **mask the substituted residue** (the score of a broken variant must rise), against masking residues elsewhere |
| recall question | held-out proteins by identity | pretraining exposure from the corpus, and a training pool that deliberately includes relatives of the test proteins |

Prior art, from a snippet-level search that still needs a full-text check: nothing found combines a general open LLM
fine-tuned on single-substitution stability with a causal test of input use. Close work: ProLLaMA, InstructProtein,
Mol-Instructions (LLMs adapted to protein text, no stability task found), MutaPLM (a protein language model, not a
general LLM), ESMtherm (ESM-2 fine-tuned on the same data, not an LLM), causal patching papers on ESM-2, and, for the
question "do biology models use their input", Fang et al. 2026 (arXiv 2610.00898) and Wu et al. 2025 (EMNLP).

## 2. What can be trained on (measured, `steps/analyze_p2_pool.py`)

The benchmark's 108 wild types (100 test, 8 development) must stay out, together with anything related to them. The
obvious rule, "identity >= 30% over >= 50% of the sequence", **cannot be used**: at 30-70 residues it flags 163 of 172
composition-preserving *shuffles* of the pool sequences, so most of what it removes is chance. The alignment E-value
(the statistic arm G uses to decide what counts as a related sequence) is clean on the same null: at E <= 1e-3 it
flags 0 of 172 shuffles and 98 of 172 real domains (90 of 103 designed domains: designs of the same rounds resemble
each other; 8 of 69 natural ones). A looser cutoff starts to flag shuffles (4/172 at 0.01, 14/172 at 0.1).

Training pairs need a wild type whose dG lies in the measurable range (2 to 4.5 kcal/mol) and a length of 30 to 72, the
benchmark's own eligibility rule, because otherwise "broken" and "tolerated" cannot be told apart reliably.

| pool | domains (natural / designed) | broken / tolerated single substitutions |
|---|---|---|
| eligible, minus the benchmark and its homology units (**P_wide**) | 98 (35 / 63) | 3,128 / 42,870 |
| **P_wide and E > 1e-3 to every benchmark wild type (P_clean, the main pool)** | **38 (30 / 8)** | **1,724 / 17,867** |
| the 60 domains in P_wide only | 60 (5 / 55) | related to 46 of the 100 test domains (38 designed, 8 natural) |

No P_clean domain touches any benchmark domain at E <= 1e-3 (checked: 0). The main pool is mostly natural proteins
(the benchmark is half designs) and small: 38 domains. Limits to state: relatedness that no alignment can see cannot be
excluded, and the pool has far fewer designed domains than the test set.

## 3. Design in brief (the registration has every parameter)

* **Model.** OLMo-2 7B base (arm O's `ol7b`), LoRA, trained in bfloat16 with float32 adapters, **scored in float32
  after merging**, exactly as arm O (half precision reversed 17 of 48 within-domain comparisons).
* **Read-out and loss.** Arm O's read-out, `log p(Yes) - log p(No)` after the same plain-text question, so trained and
  untrained models are scored by the same code. Loss: pairwise logistic on matched pairs from the pool (same domain, same
  new amino acid, one broken and one tolerated variant), so "proline is bad" is not available during training either.
  The input is the variant sequence only, as at test: the model cannot know which residue changed except by reading the
  sequence (ESM-2 does it from the variant alone, 0.91).
* **Arms** (one training run each): **F1** P_clean, true pair labels (main); **F0** P_clean with the pair labels
  permuted (it cannot learn the substitution: what fine-tuning on these sequences does by itself); **F3** P_wide, true
  labels (the model has seen relatives of 46 test domains: if it recalls, F3 should beat F1 on those, and only there).
* **Test.** The registered 200 pairs, scored once after the checkpoint is chosen on validation domains. Reference: the
  untrained `ol7b` rows of arm O.
* **Proof of input use.** Replace the substituted residue by `X` (unknown) in each of the 400 test variants and compare
  with replacing three other residues by `X`: a broken variant should score *higher* when its harmful residue is
  removed, a tolerated one should not move, and removing other residues should do neither. (Restoring the wild type is
  the wild-type item that already exists: because a variant differs from its wild type in one position, "restoring
  elsewhere" changes nothing and is not a control.)

## 4. What it costs, and what could go wrong

* **Compute.** About a GPU day on the author's reservation (job <job-1> ends 10 Dec 17:40; its queue, a text-answer
  stage of arm G, is still running on the same GPU). No API credit.
* **Software.** A separate pinned environment with `peft` (approved); the queue's environment is not touched.
* **Risks.** 38 domains can be overfit (the test has 96 corrected units, so the interval is about +-0.07); shortcuts on
  composition or position, which F0 and the masking control are there to expose; one run per arm, so run-to-run noise is
  unknown and is stated as a limit, not hedged away. The headline may be "it reaches ESM-2 level on natural domains
  and not on designs", which is a result, not a failure.
* **Not promised.** Beating ESM-2 (0.91) or the burial rule (0.94). The claim at stake is "it learns to read the
  substitution, and here is the evidence", not state of the art.
* **Not registered.** The same masking test on Claude: the author approved it conditionally, but the cost estimate
  given then was wrong (2,400 requests at about $0.01 to $0.016 is $25 to $37, against about $4 of credit left); it
  waits for a corrected, smaller proposal. Also not registered: reinforcement learning (GRPO) on the pair labels, other
  model sizes, a within-domain ranking over all substitutions of a test domain.
