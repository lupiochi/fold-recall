# B_model: the trainable folder and its trainer (WP8 design A)

Labels: VERIFIED (run or read) or INFERRED.

## Built
- `fold3_model.StructureHead.forward(h, real_mask, tbins=None, tscal=None)`: template channel, 33-class embedding (32 distance classes + none) plus a linear map of (identity, coverage), added to the pair map before the blocks. Created last in `__init__`, so older weights are unchanged. VERIFIED: with `tbins=None` the output equals the unmodified head to the last digit (golden values from the old code).
- `fold3_llm.py`: `ESM2Encoder` (frozen, cached), `OlmoEncoder` (LoRA from `finetune.LORA`, `read_twice`, `init`), `verify_olmo_tokenizer` (on every load), template plumbing.
- `steps/p3_train.py` (arms, template dropout 0.5, registered recipe, per-epoch checkpoints, resume, `training_summary.json`); `steps/p3_predict.py` (real / off / shuffled, reconstruction pool of 24).
- Training templates read `templates/train_hits_nodate.csv` and `coords_train_unreduced_nodate.npz` (lead, 9 Dec). AFDB hits are concatenated from `train_hits_nodate_afdb.csv` when it exists; AFDB coordinates are not yet specified, so AFDB chains get templates only if their targets resolve.

## Verified
- Tests: 34 new (`test_fold3_llm.py`, `test_p3_train.py`) pass locally on CPU with fakes. Ruff clean.
- `test_fold3_model.py`: 8 of 9 pass. The one failure is `test_labels_hidden_the_head_has_no_input_for_unresolved_residues`, which pins the signature to `(self, h, real_mask)`. Required fix: allow `tbins=None, tscal=None` in that assertion. I did not edit that file (outside my list).
- Smoke (i), S-ESM, 200 chains, 1 epoch, GPU: loss 4.05 to 2.38 over 13 steps. `p3_predict` on 20 val chains: contact precision 0.060, TM 0.22 (poor, as expected).
- Smoke (ii), S-LLM, 48 chains, 3 steps, both variants, GPU: tokenizer one token per residue, BOS 100257. LoRA prediction from the read-twice adapter runs (4 val chains, TM 0.19).
- Budget, from steady-state steps: S-LLM read-once 2,780 residues/s (about 2.8k tokens/s), peak 27 GB. Read-twice 1,240 residues/s (about 2.5k tokens/s), peak 29 GB. S-ESM about 14,000 residues/s on short chains (head is O(L^2) and was measured on 40 to 50 residue chains, so this is optimistic).

| Run | GPU-h per epoch, 6,391 PDB chains (1.05 M residues, mean 164) | GPU-h per epoch, 100k AFDB chains (assumed mean 164: INFERRED) |
|---|---|---|
| S-ESM | about 0.02 (optimistic) | about 0.3 (optimistic) |
| S-LLM read-once | about 0.11 | about 1.6 |
| S-LLM read-twice | about 0.24 | about 3.7 |

Smoke GPU use: about 5 minutes in total, one process at a time.

## Not verified / open
- No real template run: `fold3_tfeat` (work package C) is not in my tree; the template path is tested with a stub only.
- `--init random` not run on GPU (same code path; fingerprint check untested end to end).
- Smoke losses are per batch (batches differ in length), so they are not a monotone curve.
- S0 with template dropout still carries real relatives' structure; use `--template none` for the label-scramble control.
- Shuffled mode keeps the real identity and coverage scalars and changes only the content.
- Budget table ignores the O(L^2) head cost at L of 150 to 256.

## Causal shuffle (added 9 Dec, flag --shuffle-sequence)
Each chain's residues are permuted once (seeded by [seed, chain index], same for every arm), predicted with the template off, reconstructed; the CSV gets tm_full_vs_true, tm_resolved_vs_true and tm_full_vs_own (against pred_<arm>_off_<split>.npz; empty if that file is absent). Tag: shufseq.
