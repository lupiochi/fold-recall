# WP1_cuda: colabfold-cuda on the <node-1> node (2026-12-09)

## Verdict

colabfold-cuda works on our node today. We built it, and one MSA-free engine (ESMFold2 fast 600M, `cf-ef2`) folded ubiquitin with TM-score 0.968 against the fixture. Warm, a 76-residue fold costs about 0.16 s on the RTX PRO 6000. The AF2 binary did not build (see Install). MSAs are not realistic for 2,700 chains in our time frame; the test set should use MSA-free engines.

## What it is (VERIFIED from the repo and page)

- Repo: https://github.com/sokrypton/colabfold-cuda (commit da97528). Code licence Beerware; third-party exceptions in LICENSE.txt.
- Standalone C++/CUDA, no Python, PyTorch or JAX at run time. Commands `cf-af3`, `cf-af2`, `cf-ef2`, `cf-bioemu2`, `cf-msap`, `cf-mfold`, `cf-rfd4p`. Input: a sequence (`--sequence=`) or an AF3-style job JSON (`--job=`).
- Outputs per fold (`--out=x.pdb`): `x.pdb` (pLDDT in B-factors), `x_confidences.json` (per-atom pLDDT, PAE), `x_summary_confidences.json` (pTM, mean pLDDT). Optional `x.a3m` from search.
- Batch: `--batch=<file>` (one line per fold, `<out> <flags>`) keeps the model loaded. Server mode `--serve` / `--server` exists (warm fold about 0.5 s for a small protein, per the README).
- Page: https://sokrypton.github.io/colabfold-cuda/ (page numbers below are quoted, not measured by us, unless marked).

## Engines usable for monomers (VERIFIED from the READMEs)

| Command / model | MSA | Weights (download) | Notes |
|---|---|---|---|
| `cf-ef2 --model=ef2-fast-600m` (default) | none | 129 MB + 224 MB (ESM-C 600M) | Ran here. Experimental biohub model. |
| `cf-ef2 --model=ef2-fast-300m` | none | 129 MB + 130 MB | Smaller sibling. Not run. |
| `cf-ef2 --model=ef2.1-fast` | none (an `--a3m` is optional) | 698 MB + 5.5 GB (ESM-C 6B) | ESMFold2.1, the model the user named. Not run (6.5 GB download). |
| `cf-af2 --model=model_1_ptm` | none by default | 74 MB | AF2 single sequence. Binary did NOT build on this node (see Install). |
| `cf-af3 --model=boltz2` (also rf3, chai1, ...) | the page benchmarks single sequence | 290–800 MB per model (x2 disk) | Not run. Per-model MSA need is not stated in the README. |
| `cf-bioemu2` | none | about 1 GB | Ensemble, not one structure. |
| `cf-mfold` | none | not checked | Contacts only, not a structure. |

MSA route: `--search` queries the ColabFold MMseqs2 server (`api.colabfold.com`) by default (VERIFIED from the README). Running it on 2,700 chains would send our sequences to a public server at scale, which we should not do without the operator's agreement. A local MMseqs2 search needs the UniRef30 and ColabFold environmental databases. NOT CHECKED: their sizes. Our time frame does not allow building them, so MSA engines are out.

## Measured here (VERIFIED, <node-1>, RTX PRO 6000 Blackwell, driver 580.178, CUDA 13.0 runtime)

- Ubiquitin (76 residues, the brief's sequence), `cf-ef2 --model=ef2-fast-600m`, default settings:
  - Cold run, including weight download (352 MB) and load: 5.9 s wall.
  - Batch of 3 folds in one process: 0.95 s wall in total. Warm per-fold log: trunk 17.6 ms, sampler 133 ms, confidence 1.2 ms, so about 0.15–0.2 s per fold.
  - Mean pLDDT 85.8, pTM 0.884.
- TM-score against `tests/data/ca_1ubq.npy` (76x3, via `foldrecall.fold3.tm_score`, `norm="resolved"`): **0.968** (symmetric, both directions identical).
- This run used the 2.0-series 600M model, NOT ESMFold2.1. Quoted page speed for ESMFold2.1 at 512 tokens: A100 1.62 s folding, GH200 0.63 s (page table; not measured on this card).

## Install recipe (what worked, step by step)

Build runs on <node-1> (build.sh calls nvidia-smi); the frontend has no GPU or nvcc.

1. `git clone --depth 1 https://github.com/sokrypton/colabfold-cuda`, then `git submodule update --init --depth 1` (submodule `cpp` = colabfold-cpp; without it build.sh stops).
2. nvcc: the node has no CUDA toolkit (no `/usr/local/cuda`, no nvcc). Create a venv inside the folder and `pip install "nvidia-cuda-nvcc>=13.5,<14"`. The 13.0 wheel gave PTX 9.5 against a ptxas 9.0 and failed; 13.5.79 built. Also `nvidia-cuda-cccl`: 13.3.5 gave "CUDA compiler and toolkit headers are incompatible" in the omm relax code, so match it to nvcc (13.5.*; NOT TESTED).
3. cuBLAS and CUPTI headers: taken from the torch 2.14 cu130 wheels already in `venv-train` (`nvidia/cu13/include`, `nvidia/cu13/lib`). Create unversioned symlinks `libcublas.so` and `libcublasLt.so` in a folder-local `libs/` (the linker wants them).
4. Build environment on the node: `PATH=<nvcc bin>:<ptxas bin>:$PATH`, `NVCC_APPEND_FLAGS="-I<cccl>/include -I<cu13>/include -L<libs>"`, `CPATH=<cu13>/include`, `LIBRARY_PATH=<libs>:<cu13>/lib`, `LD_LIBRARY_PATH=<cu13>/lib`.
5. `bash build.sh --cuda-home=<cu13> --rpath=<cu13>/lib` (default arch from nvidia-smi is sm_120; Blackwell needs CUDA 12.8+). Result: `cf-ef2` and `cf-af3` built; `cf-af2` failed (CCCL mismatch, above).
6. build.sh writes `/tmp/localfold-cuda-build` and `/tmp/localfold-cuda-build.log` on the node, outside the folder. I deleted both after the build.

Scripts used: `p3/cfcuda/build_wp1.sh` and `p3/cfcuda/smoke_wp1.sh`. Folder total 962 MB (venv-nvcc 360 MB, pip cache 165 MB, src 85 MB, weights 352 MB). Path: `$Q/p3/cfcuda/`.

## Disk and licence (VERIFIED from READMEs unless marked)

- Disk: ef2 fast 600M about 0.35 GB; ef2.1 6.5 GB including ESM-C 6B; AF3-lineage 0.3–0.8 GB each, stored x2; AF2 74 MB each; BioEmu2 about 1 GB.
- Licences: weights keep their authors' terms. AlphaFold 3 is non-commercial (DeepMind terms, accepted at first download); AlphaFold 2 is CC BY 4.0; OpenDDE-v2 is a community licence (service use needs notice); BioEmu2 is MIT. ESMFold2, ESM-C, Boltz-2 and Chai-1 "keep their own release" (NOT checked; check before any use beyond research).
- We redistribute no weights.

## Recommendation for the ~2,700 test chains

Run 3 MSA-free engines, plus one optional:
1. `cf-ef2 --model=ef2.1-fast` (ESMFold2.1 family, no alignment; 6.5 GB download; expect about 0.2–0.5 s per 100–250-residue fold. INFERRED from page numbers and our 0.16 s warm at 76 residues.)
2. `cf-ef2 --model=ef2-fast-600m` (measured, cheapest, about 0.16 s warm).
3. `cf-af2 --model=model_1_ptm` single sequence, only after the CCCL fix (74 MB).
4. `cf-af3 --model=boltz2` single sequence (licence and per-model MSA need to check first).
5. Optional: `cf-bioemu2` for ensembles, not a structure comparison.

Estimate: 2,700 chains x 4 engines at about 0.3 s each is roughly 1 hour of GPU, plus weight loads. That fits the job, but the 15-minute GPU budget is for WP1 only, so the full run needs the user's go-ahead.

## Confidence and what would change my mind

- High (VERIFIED): the build recipe works for cf-ef2; TM 0.968 on ubiquitin; warm fold about 0.16 s at 76 residues.
- Medium: throughput at 100–250 residues (extrapolated); the AF2 fix (not tried).
- Not checked: AF3-family single-sequence accuracy, the per-model MSA need in cf-af3, the ESM-C and ESMFold2.1 licence terms, and the MMseqs2 database sizes.
- Would change my mind: ESMFold2.1 doing worse than the 600M model on our set; the cf-af2 build being needed for a baseline we must include (then fix cccl first); the ESMFold2.1 licence forbidding research publication.

## Not done

- No AF2 monomer run (build failed). No ef2.1 run (6.5 GB, not needed for the smoke test). No AF3-family run. No MSA runs. No Anthropic API use. Nothing left running: the GPU showed 0 MiB and no <user> process on <node-1> or the frontend at the final audit.
