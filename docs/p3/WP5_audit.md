# WP5 audit: part 3 as registered (10:45, 10:54, 10:59) and as coded

Scope: PROTOCOL.md part-3 entries; steps/build_p3_data.py; src/foldrecall/fold3.py, fold3_templates.py, fold3_model.py (draft); steps/p3_esmfold.py; tests/test_fold3*.py. Nothing edited, nothing run on the GPU or cluster.

## What I ran (VERIFIED)
- `pytest tests/test_fold3.py tests/test_fold3_templates.py`: 21 passed.
- Numerical checks (/tmp/wp5/check.py, not in the repo):
  - Kabsch: exact (max error 1e-14).
  - `_energy` gradient vs central finite differences: max abs diff 1.3e-5 at gradient scale 2766 (correct).
  - TM-score vs `tmtools.tm_align` (tm_norm_chain2, identity alignment, sigma 2 A noise):

| chain | tmtools | ours | gap |
|---|---|---|---|
| 1ubq (76) | 0.532 | 0.521 | -0.011 |
| 1pga (56) | 0.465 | 0.432 | -0.033 |
| 2lzm (164) | 0.720 | 0.720 | 0.000 |

  - Missing residues (first 25% removed): resolved-length normalisation 0.413 vs full-length 0.309 on 1ubq (0.349 vs 0.262 on 1pga).
  - Reconstruction from the true binned map: 2lzm TM 0.9999 (gate of 0.95 passes).
  - Contact precision on the true map, top-L: 0.74 on 2lzm (not 1; see minor).
- FoldBench README (github.com/BEAM-Labs/FoldBench, fetched): monomers are scored with LDDT, not TM-score; 330 protein monomers, not 334; the low-homology reference date is 2023-01-13; no normalisation or template-cutoff rule for the monomer scores is stated.

## Blockers (fix before any scoring)

**B1. Train and validation are de-duplicated separately (build_p3_data.py, finalize; registration 10:45 "Training and validation are reduced to one chain per 95%-identity cluster").** A validation chain can be a near-copy of a training chain. Consequences: the checkpoint choice and the router fit (features: identity, E-value) run on in-distribution chains that the test set will not resemble; the validation template channel is inflated. Fix: reduce validation jointly with train. Drop every validation chain whose RCSB 95% cluster contains a training chain, and count what is dropped. Add to finalize:
```python
train_clusters = {c["c95"] for c in chains_train}
chains_val = [c for c in chains_val if c["c95"] not in train_clusters or c["c95"] < 0]
```
(Also freeze `ids_*.csv` with a SHA-256 and the query date; the test window is re-queried on each run.)

**B2. Strata, template pool and "novel" use different pools and a length-confounded rule (10:45 Relatedness; 10:54 (2)).** Strata are against the training pool reduced to 95% reps; the template channel says "training pool, release earlier than query"; nothing says whether validation is in the pool. Also "novel" = no mmseqs hit at E <= 1e-3, and E-values depend on length: a 40-residue chain with 50% identity is "novel", a 200-residue chain with the same identity is not. So "novel" is enriched for short chains. Fix: one pool (train <= 2023 for all test queries, stated), one rule, with a coverage-aware rule such as "no hit with identity >= 30% over >= 50% of the query" and a per-stratum length table before any score is read.

**B3. The unit is a 30% cluster but strata are per chain (10:45 Scoring/Relatedness).** A cluster can mix novel and related chains, so the stratum of a unit is undefined, and the "novel" claim is about a set that the bootstrap does not describe. Fix: a pre-registered cluster-level rule, e.g. "a cluster is novel iff no member has a hit at E <= 1e-3", and report n_units per stratum. With a few hundred test clusters, the novel stratum may have fewer than 100 units; the percentile bootstrap then under-covers (the existing `stats.py` docstring says so). Report n_units beside every interval.

**B4. The FoldBench head-to-head cannot show "above 0.840" as registered (10:54 (5), Reading rules).** Four problems:
1. The metric: the 0.840 is RumiFold's TM-score; FoldBench's own monomer scores are LDDT (README, VERIFIED). Our TM and their TM may not be on one scale.
2. The normalisation: resolved-residue normalisation inflates TM by up to about the share of missing residues (the 25%-missing check gives +0.10 on 1ubq). The published value is almost certainly full-length normalised, so the comparison is biased in our favour.
3. The template cut: "PDB entries released before the benchmark's first release date" is ambiguous. If applied as a pool cutoff, a target that is itself in the PDB before that date is its own template. AF2-style practice is a per-target cutoff (release date of the target), with the target's own entry and its identical-sequence entries removed.
4. The engine on FoldBench is quoted from a figure, not run by us. The claim needs ESMFold run through our pipeline on the same targets, in the same convention, beside the system.
Fix: (a) run ESMFold on the 330 or 334 targets with our own TM-score and full-length normalisation; (b) per-target template cutoff with self-exclusion; (c) pre-register the claim as "system minus our ESMFold, cluster bootstrap CI excludes 0" and drop the comparison with 0.840 unless the convention is shown to match. As written, the "competitive with RumiFold" rule is a one-sample test against a published point estimate with an unknown convention and is not valid evidence.

## Serious

**S1. Our TM-score search is biased low (fold3.py `tm_score`).** Against tmtools on 1pga it is 0.033 low, and the test tolerance (0.03, identity alignment, one chain with sigma 3) does not catch it. Fix: report every TM with tmtools' or the TM-score binary's value (for fixed correspondence, run TM-score itself, not TM-align), keep ours only as a check, and tighten the test to 0.01 across the three fixtures and several sigmas.

**S2. Normalisation convention (see B4).** The registered convention (resolved residues, filter at 90%) is non-standard. Report full-length normalisation as the primary number for any literature comparison and the resolved one as secondary, both in the tables.

**S3. OLMo-2 is causal (fold3_model.py; registration 10:45 "Models").** The residue-i hidden state sees only residues 1..i, so the S-LLM pair map is built from one-sided features. The protocol does not mention this, and it changes what "reads the sequence" means for S-LLM versus S-ESM (ESM-2 is bidirectional). Fix: state it as a limitation now, and if an S-LLM arm is to be claimed, add a bidirectional control (e.g. a second pass over the reversed sequence, concatenated) registered before training.

**S4. The head's mask is a leakage hazard (fold3_model.py `StructureHead.forward`).** The argument is named `resolved_or_real` but must carry only real (non-padding) positions. If the resolved mask ever reaches the head, the model learns the labels' missingness pattern, which at test time is all-real. Fix: rename to `real_mask`, and add a test that passes a mask with unresolved residues inside a real chain and checks the head output is unchanged by the resolved pattern (a labels-hidden test).

**S5. The router and its reading rules (10:54 (3), reading rules).**
- OLS on d is a squared-error fit; the decision is a sign. Fine as registered, but add a decision-level diagnostic (agreement of routed decisions with the sign of d on validation, by stratum) pre-registered as descriptive.
- The novel-stratum clause is vacuous: with no template hit the template-completed model equals the engine model, so d = 0 and the system returns ESMFold. "U1 on novel is not positive" is therefore guaranteed. Fix: state that the recall reading is decided on template-hit chains only, and report the routed share per stratum (the amendment already asks for it).
- The intercept with threshold 0 at d = 0 ties: many chains have d exactly 0. Define the routing for d = 0 (engine) explicitly and count the ties.

**S6. Multiplicity (10:45 and 10:54).** Two Holm families (T1-T3, U1-U3) on the same test chains and strata, plus descriptive rows. Fix: one family of six comparisons per stratum, or a written justification for two.

**S7. Test window and snapshot.** The protocol says "test 2025-01-01 onwards"; the code uses 2025-01-01 to 2026-12-31. The RCSB search is not reproducible after a later date. Fix: one closed window and a frozen id list (B1 note).

**S8. Engine cutoff and chain selection (INFERRED; not checked).** The claim that ESMFold v1 saw PDB only up to 2020 is from the published model description, not checked in this session. The validation and test windows (2024 onward) are after it. The registration's claim is consistent with this and I have no evidence of leakage through ESMFold; it should be cited, not assumed.

## Minor

- **M1.** `altloc`: `residue.find_atom("CA", "*")` takes the first altloc, not altloc A as registered. Use `atom.altloc in ("\0", "A")`. Assert one residue per `label_seq` (microheterogeneity overwrites silently).
- **M2.** `classical_embedding` uses the diagonal of the expected-distance matrix (not zero). Effect in the check was negligible (2.32 vs 2.33 mean error), but zero it: `np.fill_diagonal(e, 0)` before `reconstruct`.
- **M3.** Contact precision ceiling: on the true map, top-L precision is 0.74 on 2lzm. Report the attainable ceiling min(L, number of contacts with |i-j| >= 12) next to every value.
- **M4.** `p3_esmfold.py` auto-detects the pLDDT scale by `max <= 1`. Take the scale from the model's metadata instead.
- **M5.** The RCSB cluster files are downloaded at finalize time (current PDB); cache them with a hash alongside the ids.
- **M6.** Chains with no RCSB cluster id are kept alone (not reduced). Count them in the registration output as already planned.
- **M7.** Residue mapping: modified residues map to parent letters (e.g. MSE to M) and the chain is kept. Acceptable, but say so.
- **M8.** The S0 scramble with a 2-member length group swaps the two chains; with one member the chain keeps its own structure (registered). Report the count of chains that keep their own structure.

## Checked and correct
- Kabsch rotation; `_energy` gradient; distogram and torsion targets (`targets`, `pair_ok` excludes only the diagonal, as registered); loss normalisation; `scramble_structures` (never assigns a chain its own structure when the group has more than one member); `holm` (step-down, monotone, capped); the sign-flip exact enumeration.
- `parse_entry` uses `label_seq` to index the entity sequence, which is the right approach.

## Five changes that most increase trust in the final numbers
1. Joint de-duplication of validation against training, and one closed, hashed id list (B1, S7).
2. One pool, one coverage-aware novelty rule, a cluster-level stratum rule, and a length table per stratum, all written before scoring (B2, B3).
3. Report TM with a standard implementation, full-length normalised as primary, and tighten the tests to catch a 0.03 bias (S1, S2).
4. Replace the FoldBench comparison to a published number with ESMFold run by us in the same pipeline, per-target template cutoffs, and the same metric (B4).
5. One Holm family, reading rules restricted to template-hit chains, routed share by stratum, and the causal-feature limitation stated before any scoring (S3, S5, S6).

## Recommendation and confidence
Fix B1 to B3 and the FoldBench convention in B4 before the ESMFold pass that feeds the router, because they change which chains are validation and which are novel. The head and the TM code can be fixed in parallel. Confidence: high on B1, B2, B4 and S1 (each shown by the data or by a source); moderate on S3 and S5 (interpretation, not bugs).

What would change my mind: if the validation set is already disjoint from training at 95% (I did not check the built data; the build is still running), B1 drops to minor; if the published FoldBench 0.840 is shown to be full-length TM-score on the same 330 targets, B4 item 2 drops, but items 1 and 3 remain.

## Not checked
- The built data (build still running; not touched). The RCSB cluster overlap figures are unverified.
- ESMFold's training cutoff and OLMo-2's data cutoff are cited from documentation, not verified here.
- The RumiFold figure values (0.87, 0.77) were not re-read from the paper.
- The stats module was read, not simulated (no type-I check at the expected n of clusters).
