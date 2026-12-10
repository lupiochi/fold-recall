# E_subst: built, smoke-tested, not run (9 Dec)

**Built.** `src/foldrecall/struct_engines.py` (items, readouts, tests, reading rules), `steps/build_struct_items.py`, `steps/run_struct_engines.py`, `steps/analyze_struct_engines.py`, `tests/test_struct_engines.py`. Ruff clean.

**Verified.**
- 23 GPU-free tests pass (VERIFIED), including end-to-end runs on synthetic engines and the script run from files.
- Cluster build: 3,300 inputs (wt 100, variant 400, mask_site 400, mask_control 1,200, shuffle 1,200); the no-effect null ties on all 200 pairs (VERIFIED).
- ESMFold smoke, about 1 GPU min (VERIFIED): 20 items (4 wt, 4 variant, 6 site mask, 6 control mask) at 0.29–0.38 s each on the shared GPU. Padded batch vs single: max |dCA| 2e-4 Å.
- Tokenizer: "X" is a real token (id 20, not unk 26). `<mask>` is id 22.
- cf-ef2 adapter, one X-containing sequence: 4.5 s with load (VERIFIED).

**Findings that change the design (VERIFIED).**
1. The released ESMFold ESM branch is already fp32 here: `fp16_esm` is false in the loaded config and in `p3/esmfold_test_model.json`. The docstring in `baselines.py` ("ESM-2 in fp16") is wrong. The registered fp32-vs-fp16 floor therefore has no contrast. I use a forced fp16 cast (`fp16_esm`) as the floor setting. It moves a WT by up to 0.54 Å max C-alpha and 0.56 pLDDT; local displacement 0.0005–0.035 Å.
2. ESMFold gives an X residue no atoms, so its pLDDT is 0. This would drag every window containing a mask. Fix: the masked residue is excluded from all local means (`masked_at` in the key). cf-ef2 gives the X a pLDDT (58 here), so the exclusion is needed for both engines.
3. Displacements are rounded to 1e-4 Å. Without this, float noise decides "no response" pairs.

**Deviations to register or reject.**
- AF2 replaced by cf-ef2 (ESMFold2-600M on ESM-C). `cf-af2` did not build (WP1). Not an architecture-independent replication. Its weights licence is unchecked.
- Shuffles have no site or WT, so only whole-chain mean pLDDT is scored on them; "loses more than 0.10" = upper end of the change interval below −0.10 (my choice).
- Second Holm family is two per engine (masking, shuffle accuracy), not four as WP4 section 4 says.
- The "reads" rule can never pass when mean pLDDT is at chance (the shuffle condition). A strong WT response then reads "not decided" (synthetic run confirms). Decide whether this is intended.
- PDB/AFDB relative strata are not built (needs mmseqs). Only provenance is.

**Commands** (`ssh <cluster> '<run-on-node> <node-1> "<cmd>" </dev/null'`, cwd `$CODE/fold_recall_w_E_subst`, `PYTHONPATH=src`, python `$E/fold-recall/venv-train/bin/python`, `S=$E/fold-recall/p3/struct`, `P=$S/pred`):
```
python scripts/02_run_models.py run_struct_engines --engine esmfold --items $S/items_struct_public.csv --out $P/pred_esmfold_default.npz --mask-token X
for c in fp16_esm repeat padded; do python scripts/02_run_models.py run_struct_engines --engine esmfold --config $c --ids $S/floor_ids.txt --items $S/items_struct_public.csv --out $P/pred_esmfold_$c.npz; done
python scripts/02_run_models.py run_struct_engines --engine cfef2 --controls variant,wt --items $S/items_struct_public.csv --out $P/pred_cfef2_default.npz --cf-bin $E/fold-recall/p3/cfcuda/src/cf-ef2 --weights-dir $E/fold-recall/p3/cfcuda/weights --workdir $S/cfef2
python scripts/04_analyze_stability.py analyze_struct_engines --private $S/items_struct_private.csv --pred-dir $P --out-dir results/tables
```
`floor_ids.txt` (20 seeded WT ids) is written. GPU: about 18–21 min ESMFold (3,300 at ~0.3 s), a few min cf-ef2.

**Not verified.** cf-ef2 warm throughput; the full run; cf-ef2 licence; the `<mask>` choice (both implemented, neither run).
