# WP2: structure-engine inventory and leakage map (Part 3)

Date of research: 2026-12-09. Web research only; no cluster use, no paid API, nothing committed. Tags: **V** = seen in a source during this session; **I** = inferred or from memory, not checked; **X** = could not check.

## Sources
- colabfold-cuda page: https://sokrypton.github.io/colabfold-cuda/ ; repo https://github.com/sokrypton/colabfold-cuda (V)
- FoldBench README: https://github.com/BEAM-Labs/FoldBench (V, via fetch); HF copy https://huggingface.co/datasets/timodonnell/helico-data/blob/main/benchmarks/FoldBench/README.md (V)
- ESMFold2 card: https://huggingface.co/biohub/ESMFold2 (V; search snippets for other mirrors)
- OpenFold3 README: https://raw.githubusercontent.com/aqlaboratory/openfold-3/main/README.md (V)
- SimpleFold: https://arxiv.org/html/2509.18480v4 (V, tables read); https://github.com/apple/ml-simplefold (V)
- Boltz: https://github.com/jwohlwend/boltz; Chai-1: https://github.com/chaidiscovery/chai-lab; Protenix: https://github.com/bytedance/Protenix (all V)
- AlphaFold3: https://github.com/google-deepmind/alphafold3 (V); AlphaFold2: https://github.com/google-deepmind/alphafold (V); AF2 Nature paper PMC8371605 (V for 30 Apr 2018 cutoff)
- RumiFold: https://arxiv.org/pdf/2611.29444 (V via search snippet only; cutoff X)

## Table

| Engine | PDB training cutoff | AFDB/distillation | Licence (weights) | Gated? | Single-sequence | Monomer accuracy (benchmark) | In colabfold-cuda | Recall risk |
|---|---|---|---|---|---|---|---|---|
| AlphaFold2 (params 2022-12-06, v2.3 mentioned) | 30 Apr 2018 (V) | self-distillation (I) | CC BY 4.0 params (V); code Apache-2.0 (V) | no download form (V) | no (MSA needed) | CAMEO22 mean TM 0.863 (SimpleFold paper's eval, V) | yes, `cf-af2` (V) | templates: set `max_template_date` (V) |
| AlphaFold3 | not verified (X) | - | Google terms, academic non-commercial (V via colabfold-cuda) | yes, parameters only from Google (V) | not stated | not checked | yes (V) | not checked |
| OpenFold3 / OpenBind-0 (v0.5.0) | June 2025 (V) | not stated | code Apache-2.0 (V); OpenBind-0 weights X (NVIDIA lists NVIDIA Open Model License, V) | no (V) | MSA pipelines provided, MSA not mandatory (not checked) | no numbers in text (V) | yes (V) | **high for 2025 test** (cutoff inside window) |
| Boltz-2 | not stated (X) | not stated | MIT code+weights (V) | no (V) | not stated (X) | none in text (V) | yes (V) | unknown; FoldBench flags it with * (later cutoff than 2023-01-13, V) |
| Chai-1 | not verified (X) | not verified | Apache-2.0 code+weights (V) | no (V) | yes, MSA-free embeddings default (V) | none in text (V) | yes (V) | unknown until cutoff checked |
| Protenix v1 (`base_default_v1.0.0`) | 30 Sep 2021 (V) | not stated | Apache-2.0 (V) | auto download (V) | not stated (X) | none in text (V) | no (V) | low |
| Protenix v1 (`base_20250630`) | 30 Jun 2025 (V) | not stated | Apache-2.0 (V) | - | - | - | no | **high for 2025 test** |
| Protenix-v2 | 30 Sep 2021 (V) | - | proprietary, no redistribution (V) | - | - | - | yes (V) | **exclude** (licence) |
| IntelliFold-2 | not verified (X) | - | Apache-2.0 via secondary repo only (X) | - | not checked | none in text | yes (V) | not checked |
| RoseTTAFold3 | not verified (X) | - | BSD-3 (Microsoft and RosettaCommons pages, V) | - | not checked | none in text | yes (V) | FoldBench flags it with * (V) |
| OpenDDE / OpenDDE-v2 | not verified (X) | - | v2: Aureka Community License (V); v1 X | - | not checked | none | yes (V) | not checked |
| ESMFold v1 | ~May 2020 PDB (V, cited in SimpleFold paper); ESM-2 on UniRef50 2021 (V, secondary) | none | MIT (I) | no | yes (V, LM only) | CAMEO22 TM 0.853 mean (SimpleFold eval, V); CASP14 0.701 (V) | no (run via fair-esm) | low for structure; pLM knows sequences |
| ESMFold2 / 2.1 (Biohub) | Sept 2021 (V) | yes, PDB + AFDB (V) | HF tag MIT plus "other" notice (V); AGPL on an unofficial mirror (V, conflict) | not stated | yes; ESMFold2-Fast single-sequence only (V) | no numbers on card; claims parity with AF3 on FoldBench (V) | yes, `cf-ef2` (V) | **high**: AFDB distillation covers most UniProt |
| SimpleFold (apple, sizes 100M to 3B; README now calls them SimpleFold2) | "PDB plus OpenFold3 monomer distillation"; no date (V) | ~2-9M distilled structures (V) | code MIT (V); model licence file unread (X) | auto download, "Hugging Face listing coming soon" (V) | MSA-free but uses frozen ESM2-3B (V) | CAMEO22 TM 0.837 mean (3B), CASP14 0.720 (3B) vs ESMFold 0.701 (V) | no (V) | **high** via AFDB distillation; not date-stratifiable |
| RumiFold (Qwen3-8B, ESM-C) | not checked (X) | "PDB/AFDB assemblies" (per user brief, V) | not stated (X) | - | yes | FoldBench TM 0.840; CASP16 0.714 (V, arXiv abstract/search) | no | high if AFDB-trained (I) |

## FoldBench (BEAM-Labs)
- Targets are built to have low homology to PDB entries before **2023-01-13** (V). Results are reported on "targets released after 2023-01 (full set)" and "after 2024-01" (V). The release-date range of the monomers is **not stated** in the README (X); the upper bound is unknown.
- Monomer count conflicts: README says **330** protein monomers, 15 RNA, 14 DNA (V); a dataset README says 334 (V). Use 330 until resolved.
- Models with a training cutoff after 2023-01-13 are marked * and "should not be directly compared with strictly valid models" (V). Boltz-2 and RoseTTAFold3 carry *. The protein-monomer leaderboard table was not retrieved (X).
- Publication: Nature Communications, 2025-12-04 per a HF README (secondary, V); bioRxiv 10.1101/2025.05.22.655600 (V).
- Consequence: FoldBench is post-cutoff for every engine whose PDB cutoff is ≤ 2023-01 (ESMFold, AF2, Protenix v1 base, ESMFold2, Chai-1 if ≤2023). Boltz-2 and RF3 are not clean.

## Answers

**1. Safe test window.** For PDB-based recall, a test of PDB releases ≥2025-01-01 is safe for AF2 (2018), ESMFold v1 (2020), ESMFold2 (2021), Protenix v1 base (2021), and probably AF3 and Chai-1 (2021-ish, unverified). It is **not** safe for OpenFold3/OpenBind-0 (June 2025 cutoff, V) or Protenix `base_20250630` (30 Jun 2025, V): those see 2025-01 to 2025-06 entries. Options: exclude those two engines, or restrict their arm to ≥2025-07-01. Boltz-2, RF3 and IntelliFold-2 cutoffs need checking before we accept 2025-01-01 for them. Note that the AFDB and pLM dates are not PDB dates, so the PDB window does not clear distillation risk for ESMFold2, SimpleFold or RumiFold.

**2. Recommended engines (4 plus one optional).**
- ESMFold v1: single-sequence reference, 2020 cutoff, cheap, already on the cluster.
- ESMFold2.1-Fast: modern single-sequence model; runs in colabfold-cuda (`cf-ef2`); AFDB-distilled, so report it with a recall flag.
- AlphaFold2 (v2.3 params): strong MSA reference; 2018 cutoff; CC BY 4.0 weights; runs in colabfold-cuda. Pin `max_template_date` or disable templates.
- Chai-1: Apache-2.0 weights, MSA-free mode, runs in colabfold-cuda; diverse training data; cutoff to be confirmed first.
- Optional: Boltz-2 (MIT) once its cutoff is confirmed, or Protenix v1 base 2021 (Apache, not in colabfold-cuda). SimpleFold is the closest single-sequence class match to RumiFold but has an unread model licence, is not in colabfold-cuda and carries AFDB recall; use only as an appendix arm.
- Do not use Protenix-v2 (proprietary) or AlphaFold3 (gated, academic-only terms) in a headline table.

**3. Recall risks that distort a stratified comparison.**
- AFDB distillation (ESMFold2, SimpleFold, probably RumiFold): trained on predicted structures for UniProt sequences, which include many test proteins. The answer leaks as a prediction. Not stratifiable by PDB date. Biggest risk.
- Templates: AF2 (ColabFold) and Boltz/AF3-style engines can take PDB templates. Set one template date for all engines (e.g. ≤2024-12-31) or run all template-free.
- MSAs from the ColabFold server (`--search`) draw on current sequence databases and so include later-deposited homologs. This is sequence information, not structure, but it favours MSA engines in novel-fold strata; report MSA-on and MSA-off.
- pLMs (ESM-2, ESM-C) were trained on UniRef, so they have seen many test sequences; this is sequence recall, not the answer.
- Engines that carry a 2025 cutoff (OpenBind-0, Protenix 2025) see part of the test window.

**4. FoldBench post-cutoff status.** Post-2023-01 by construction for the full set. Cutoff-clean for ESMFold, AF2, ESMFold2, Protenix v1 base, and probably Chai-1. Not clean for Boltz-2 and RF3 (flagged *), OpenBind-0 (2025 cutoff, not flagged in our fetch, but later than the reference date). Exact target release range: **not found (X)**.

## Could not check
AF3, Boltz-2, Chai-1, RF3, IntelliFold-2 and OpenDDE PDB cutoffs; ESMFold v1 licence; OpenBind-0 weights licence; SimpleFold checkpoint licence; FoldBench protein-monomer table and release dates; FoldBench 330 vs 334 count; ColabFold-CUDA repo licence; whether colabfold-cuda's sm_120 (Blackwell) build works on <node-1> (the page reports benchmarks on RTX PRO 6000 Blackwell, V, but our build is untested).

## Recommendation and confidence
Run ESMFold v1, ESMFold2.1-Fast, AF2 (templates pinned or off) and Chai-1, all through colabfold-cuda where listed, with MSA on and off. Add Boltz-2 only after its cutoff is verified. Report AFDB-distilled engines in a separate recall stratum. Confidence: medium-high on licences and cutoffs that are marked V; low on the unverified cutoffs above.
What would change this: a verified Boltz-2 or Chai-1 cutoff after 2025-01 (drop them from the 2025 window); evidence that colabfold-cuda cannot run on sm_120 (fall back to native code); the FoldBench release-date table showing monomers ending before 2025.
