# Independent review of fold-recall (8 Dec 2026)

Scope: correctness of the benchmark and its statistics, engineering practices, and a clean-install test.
The reviewer read the code and re-derived numbers from the frozen files; PROTOCOL.md and README.md were treated
as claims to check, not as truth. No model call was made and the key file was never opened.

Severity: **P0** a number or stated fact in the paper may be wrong, **P1** correctness risk or leak,
**P2** practice gap, **P3** polish.

What was actually run, and where:

* Everything ran on one CPU node of the cluster, in a fresh venv (Python 3.14.6), from a separate copy of the repo.
* Read-only checks against the frozen items (`runs/items_v3`), the raw Tsuboyama table and the result tables in
  `results/tables/`. The check scripts are `cluster/review_data_checks.py` and `cluster/review_strata_check.py`
  (git-ignored, like the rest of `cluster/`).
* The repo was changing during the review (other work on `service.py`, `judge.py`, new `steps/analyze_a*.py`).
  Test counts below name the snapshot they belong to. Line numbers are those of the 15:30 snapshot.

## Short answer

The core of the experiment is sound and unusually well defended: no label can reach a model, the frozen items
rebuild bit-for-bit from the code, the statistics are computed over units as registered, and the reference numbers
recompute. The headline accuracies stand.

One thing is wrong and it matters for the story: **the natural / designed split is decided by the shape of the
domain name, not by where the protein comes from.** Six of the 50 "designed" test domains are constructs of
natural PDB proteins, at least two of the 50 "natural" ones are de novo designs, one protein sits in both strata,
and the repo's own probe table shows models naming the correct PDB entry for "designed" domains. The sentence
"designed ones cannot be recalled by name" is not true as written. The accuracies move very little when this is
corrected (table in P0-1), but the stratum counts, the recognition counts and the wording have to change.

On practices: tests, lint, spending safety and the public/private split are good. Packaging metadata, version
bounds, a license, CI, and runnable reproduce commands are missing.

---

## P0

### P0-1. The stratum label is a name pattern, and it mislabels domains in both directions

Where: `src/foldrecall/data.py:29` (`PDB_ID = ^[0-9][A-Za-z0-9]{3}\.pdb$`) and `data.py:83`
(`stratum = natural` if the name matches, else `designed`).

What the frozen test set really holds (from `runs/items_v3/items_private.csv` joined to the raw table):

| "designed" test domain | cluster in the raw table | what it is |
|---|---|---|
| `v2_2HDZ.pdb` | 199 | construct of PDB 2HDZ |
| `v2_2LC2.pdb` | 16 (same cluster as test domain `3ZGK.pdb`) | construct of PDB 2LC2 |
| `v2_2LXE.pdb` | 112 | construct of PDB 2LXE |
| `v2_2M5A.pdb` | 71 (same cluster as dev domain `2B88.pdb`) | construct of PDB 2M5A |
| `v2R14S\|R16S_2L3X.pdb` | 139 (same cluster as test domain `2RJV.pdb`) | construct of PDB 2L3X |
| `v2R31S\|R32S_2N5D.pdb` | 190 | construct of PDB 2N5D |

Two more are in dev (`v2K43S_2KVV.pdb`, `v2_4UZX.pdb`). In the eligible pool 10 of 117 "designed" domains are of
this kind; 8 of the 10 were selected, because the round-robin over topology labels (`data.py:166-186`) treats
each of their numeric cluster labels as a topology of its own.

In the other direction, `5UYO.pdb` and `5UP5.pdb` are in the "natural" stratum, and they are PDB entries of de
novo designs. `5UYO.pdb` is the same protein as the "designed" test domain `HEEH_rd4_0097.pdb`: its 41 residues
are the first 41 of the other's 43. I did not check the other 48 "natural" names by hand, so "at least two".

The probe table contradicts the claim directly (`results/tables/armP_recognition.csv`): Fable states `2HDZ` for
`v2_2HDZ.pdb`, `2N5D` for `v2R31S|R32S_2N5D.pdb` and `5UYO` for `HEEH_rd4_0097.pdb`; Opus states `5UYO` for
`HEEH_rd4_0097.pdb`. All four are recorded as not recognised, because `steps/analyze_probe.py:36` sets the truth
to `None` for every "designed" domain. The models also name the Rocklin design entries for many designed domains
(Fable: 5UP5 13 times; Opus: 5UP5 12, 5UOI 6, 5UP1 5), so they do recognise the design family.

Statements affected:

* `README.md:23` "50 natural, 50 de novo designed; designed ones cannot be recalled by name".
* `README.md:43-45` the "not simply recall" argument, the per-stratum comparison ("Sonnet is better on designed"),
  and the recognition counts (22 / 9 / 2 of 50 are correct for the name-defined natural stratum, but 3 further
  correct recognitions by Fable and 1 by Opus are in the other stratum and not counted).
* `README.md:122` "13 designed and 7 natural" in the tool arm: 3 of the 13 are natural constructs
  (`v2R31S|R32S_2N5D`, `v2_2LC2`, `v2_2LXE`) and one is `HEEH_rd4_0097`, whose PDB entry Opus named.
* `PROTOCOL.md:36-41` and `PROTOCOL.md:148` ("the separating evidence is the designed stratum (cannot be recalled
  by name)").
* Every per-stratum row in the armM, armL and armT tables.

How much the numbers move (arm M, high effort; unit bootstrap as in the repo; "corrected units" is P1-1):

| model | all, as published | all, corrected units | designed as published (50) | designed without the 6 constructs (44) | the 6 constructs (12 pairs) |
|---|---|---|---|---|---|
| Fable | 0.7125 [0.6525, 0.7676] | 0.7139 [0.6546, 0.7706] | 0.695 | 0.676 [0.591, 0.761] | 0.833 |
| Opus | 0.6275 [0.5750, 0.6800] | 0.6289 [0.5747, 0.6817] | 0.590 | 0.608 [0.534, 0.688] | 0.458 |
| Sonnet | 0.6875 [0.6325, 0.7400] | 0.6817 [0.6276, 0.7345] | 0.755 | 0.733 [0.665, 0.801] | 0.917 |
| ESM-2 pseudo-likelihood | 0.9100 [0.8650, 0.9500] | 0.9072 [0.8608, 0.9485] | 0.910 | 0.920 | 0.833 |

So: headline accuracies are safe (changes of 0.006 at most), the designed-stratum numbers shift by about 0.02,
and no qualitative ordering flips. The problem is the labels and the claim built on them, not the arithmetic.

Fix (the items are frozen and already paid for, so do not rebuild them):

1. Add a provenance column in the analysis, not in the items: `natural` (bare PDB name, not a design entry),
   `natural_construct` (name starts with `v2`), `designed_with_pdb_entry` (5UYO, 5UP5 and any other found by
   checking the 50 names against the PDB), `designed`.
2. Report the per-stratum tables under the registered labels and under the corrected ones, side by side, and log
   it as a deviation in PROTOCOL.md with today's date.
3. In `analyze_probe.py:36` take the truth from the provenance map (the PDB code inside a `v2..._XXXX` name; 5UYO
   for `HEEH_rd4_0097`) and re-run the recognised / not-recognised comparison.
4. Reword the claim to what the data supports, for example: "designed domains have no natural homologues; some
   have PDB entries and models do name them (n of 50)". Drop "cannot be recalled by name".
5. Add a test with real names (`v2_2HDZ.pdb`, `v2R31S|R32S_2N5D.pdb`, `5UYO.pdb`, `HEEH_rd4_0097.pdb`).
   `tests/test_data.py` and `tests/test_baselines.py:25` only use `1ABC.pdb` and `des_1`, which is why this
   passed 90% coverage unnoticed.

---

## P1

### P1-1. Units are not independent in three places

Where: `data.py:85-86`. A numeric homology cluster becomes the unit only when the stratum is "natural"; a
"designed" domain is always its own unit.

Consequences in the frozen set: `v2_2LC2.pdb` and `3ZGK.pdb` (cluster 16) and `v2R14S|R16S_2L3X.pdb` and
`2RJV.pdb` (cluster 139) are counted as four independent test units instead of two; `5UYO.pdb` and
`HEEH_rd4_0097.pdb` (the same protein) are two units; `v2_2M5A.pdb` (test) shares cluster 71 with `2B88.pdb`
(dev), against "dev: further domains from different units" (`PROTOCOL.md:32-33`). Dev was used only for prompt
formatting, so the last one is a wording problem, not a leak into a result.

Effect: 100 units become 97; intervals are essentially unchanged (table above). Point estimates barely move
because every unit holds two pairs.

Fix: `homolog = wt_cluster is numeric` whatever the stratum, plus a merge of wild types above a sequence-identity
threshold. Apply as a re-labelling in the analysis and report both.

Related, not verified: `steps/build_tool_cache.py` excludes benchmark domains and units from the calibration
set using the same `unit` column, so natural homologues of the six constructs (clusters 16, 71, 112, 139, 190,
199) may be in the calibration set of the tool arm. Its `--check` uses the same column and would not see it.
Check by cluster number.

### P1-2. Secondary-structure accuracy is reported on the answers that had the right length, without saying so

Where: `README.md:49-50` ("Q3 0.81-0.87"), `steps/analyze_structure.py:49-52`,
`results/tables/armM_high_structure_wt.csv`.

`q3_n` is 99 (Fable), 95 (Opus) and **63** (Sonnet) of 100 wild types. Sonnet's 0.806 is the mean over the 63
answers whose string had exactly the right length; the other 37 are left out. Those 63 are not a random subset.
The number is correct for what it is, but the README gives no n.

Fix: print n next to every Q3 and add the fraction of valid strings as its own result (it is a finding: Sonnet
cannot count to L one time in three). If one number is wanted, also give the version where an invalid string
scores the random baseline.

### P1-3. The structure analysis uses 2,000 bootstrap resamples; the protocol registers 10,000

Where: `steps/analyze_structure.py:77` and `:90` (`n_boot=2000`) against `PROTOCOL.md:107`.
Also no replicate filter in this script, and `:51` drops an answer with zero valid contacts from precision at L/5
instead of scoring it 0 (this changes one item: Sonnet 0.323 would be about 0.320).

Fix: remove the `n_boot` argument so the default applies, score an empty contact list as 0, re-run, or log the
deviation.

### P1-4. A truncated answer is not treated as missing by the loader

Where: `src/foldrecall/analysis.py:71`. `answered` requires `succeeded`, not refused and non-empty text; it does
not look at `truncated`. `PROTOCOL.md:114` lists truncation as missing. A truncated answer that already contains
a valid `p_fold` line would be scored.

Effect on the paper: none today (0 truncated of 600 in each arm, checked in the failure tables). It is a latent
mismatch between code and protocol.

Fix: `and not row["truncated"]`, plus one test; or change the protocol sentence to "truncated without a parsable
answer".

### P1-5. The spending cap bounds the estimate the caller supplies, not the worst case

Where: `src/foldrecall/llm.py:343-349`, `steps/llm_run.py:210-211`.

With the defaults the check is safe: the output estimate equals `max_tokens` and the input estimate is the longest
prompt at 2.5 characters per token. But `--est-tokens-in` and `--est-tokens-out` can be set lower on the command
line, and then `llm.submit` compares only that number with `--cap-usd`. The true worst case is computed
(`llm.py:349`) and written to the manifest, never enforced. There is also no running total across runs: the 15%
reserve is printed by `steps/spend_report.py:35-36` after the fact, nothing refuses a submit that would cross
it. The real backstop is that the credit is prepaid.

What is good here and should be kept: dry run unless `--yes`, `--cap-usd` required, the key is not read in a dry
run, the manifest is written before sending, a batch create is never retried automatically, and the agent arm
checks the worst-case next call against a per-item and a global cap.

Fix: refuse when `worst > cap_usd` unless an explicit `--allow-estimate-below-worst-case` is given; add an optional
`--ledger` that sums `cost_usd` over the run folders and refuses above credit minus reserve.

### P1-6. p-values at the Monte Carlo floor are printed as if exact

Where: `results/tables/armM_high_accuracy.csv` (`p_vs_chance` = 5.0e-6 for all three models). With 200,000
random sign flips and the +1 correction the smallest possible value is 1/200,001. Report "p <= 5e-6 (Monte Carlo
floor)", not "p = 5.0e-6".

---

## Checked and found correct (Task 1)

These were verified by reading the code and by running checks on the frozen files, not taken from the docs.

**(a) Nothing private reaches a model.**
`steps/llm_run.py` refuses an item file whose columns are not exactly `item_id, seq, length`; the prompt
template receives only the length and the sequence; `items_public.csv` equals the private file on those three
columns, in the same order; item ids are opaque. The agent arm loads items through the same reader and runs with
`own_sequence_only` unless a flag says otherwise. The tool cache schema has no ids or labels.

**(b) Item construction matches the protocol.** On the 648 frozen items:

* Current code with the arguments in `selection.json` (seed 20261208, 8 dev, 50 per stratum) reproduces the frozen
  files exactly.
* Every pair has the same new residue at two different positions; each domain has 4 distinct positions and 2
  distinct new residues; 0 of 432 variant sequences disagree with wild type plus the 1-based mutation; shuffles
  keep the composition; no duplicate sequence; ids unique.
* Broken: largest dG is -0.001, both protease readouts <= 1 for all 216 (64 are censored `<-1`, handled as
  broken). Tolerated: largest |dG - dG_wt| is 0.499, both readouts within 1 of the wild type for all 216.
* By the code's own unit column, 0 units are shared between dev and test (but see P1-1).
* The matched-residue control scores exactly 0.5 with 200 ties.
* FREEZE.json: items, selection, baselines, `prompts.py`, `llm.py`, `stats.py`, protocol sections 1-8 and both
  templates still hash to the frozen values.

**(c) Statistics.** Bootstrap and sign-flip resample units, not pairs; exact enumeration up to 16 units, Monte
Carlo with +1 above; Holm is correct; paired differences are aligned by pair id and the code raises on a
mismatch. Missing answers score 0.5 and stay in the denominator. Reference accuracies recompute to the published
values (ESM-2 pseudo-likelihood 0.9100 [0.8650, 0.9500], ESMFold pLDDT 0.9150 [0.8700, 0.9550]).

**(e) Parser.** Strict, no coercion: a malformed answer gives a missing `p_fold`, never a guessed one. Sonnet's 2
answers without `p_fold` are counted as such.

**(f) Files read by the analysis scripts** match what the docs say for `analyze_arm`, `compare_arms`,
`analyze_probe`, `analyze_retest`, `analyze_tool_arm`, `analyze_structure` and `make_figures`. Exceptions are the
stale defaults in P3-1.

Small mismatches inside this area:

* `analysis.py:44`: the `ties` column counts every pair scoring 0.5, so it mixes true ties with missing pairs.
  Name it `score_half` or subtract `n_missing`.
* `steps/analyze_explore.py:62-73`: the comparison with ESM-2 is at pair level. It is labelled exploratory;
  keep it out of any sentence with a p-value.

---

## P2. Practice gaps

### P2-1. Packaging (`pyproject.toml`)

* No version bounds at all. The tests need the `mcp` 2.x API (`MCPServer`, `mcp.Client`), `langgraph` 1.x,
  `pydantic` 2 and `anthropic` 2.x. Add at least `anthropic>=2`, `mcp>=2`, `langgraph>=1`, `pydantic>=2`,
  `pandas>=2`, `numpy>=1.26`.
* `pydantic` is imported directly (`tools.py:39`, `service.py:53`, `judge.py:38`, `mcp_server.py:27`) and is not
  declared. `tools.py` is a core module, so `pip install foldrecall` without the agent extra cannot import it.
  Declare `pydantic` as a core dependency.
* `starlette` is imported directly (`service.py:54-55`) and only arrives through fastapi. Declare it in `agent`.
* The tests use `httpx2`, which arrives only through `anthropic` 2.x; with an older anthropic those tests skip
  silently (`pytest.importorskip` at `tests/test_llm.py:689`, `test_agent.py:686`, `test_judge.py:139`). Add
  `httpx2` to `dev`.
* `matplotlib` is needed by `make_figures.py`, `make_schematic.py`, `make_architecture.py` and
  `plot_exploratory.py` and is in no extra. Add a `figures` extra.
* `requires-python = ">=3.10"` was never tested below 3.14 (see the install test). Either test it in CI or raise
  the floor to what was tested.
* Missing metadata: `readme`, `license`, `authors`, `urls`, classifiers.

### P2-2. No license, no CITATION, no CI, nothing committed

* There is no LICENSE file. **The author has to choose one** (code and the released result tables may want
  different ones; the Tsuboyama data has its own terms). This review did not add any.
* No `CITATION.cff`.
* No CI existed. `.github/workflows/ci.yml` is added by this review (status below).
* `git status` shows every file untracked. Before the first commit run `git add -n .` and read the list; the
  ignore file already covers `cluster/`, `data/`, `.env`, `results/**/raw/`.

### P2-3. The numbers of the paper are produced by scripts that have no tests

`src/foldrecall` is 92% covered, but `analysis.py` is 47 statements; the pair tables, strata, probe scoring and
structure scores are built in `steps/analyze_*.py`, which run at import (no `main()`, no `__name__` guard in 25
of the scripts) and so cannot be imported by a test. Both P0-1 (`analyze_probe.py:36`) and P1-3 live there.
Fix: move the table-building functions into `foldrecall/analysis.py` and leave the scripts as thin wrappers;
add one end-to-end test on the synthetic items in `tests/`.

### P2-4. Reproduce commands are not runnable as written

`README.md:102-110` has `...` in four of its commands, and `README.md:113` says each script's docstring gives
its arguments. `freeze.py`, `report_baselines.py` and `audit_labels.py` do not; 26 scripts do not use `argparse`
and so have no `--help`. Fix: write the real command lines (they exist in the git-ignored `cluster/` runners), give every
script `argparse`, and ship a `Makefile` or `reproduce.sh` that runs the analysis from the released tables.

### P2-5. The freeze does not cover everything that defines the experiment

`steps/freeze.py:24-33` hashes `prompts.py`, `llm.py`, `stats.py`, the items and the baselines, but not
`data.py` (which builds the items) or `analysis.py` (which scores them). FREEZE.json, `selection.json` and
`baselines_meta.json` live in the runs folder outside the repo. Fix: commit them (or their hashes) under
`results/frozen/`, and add `data.py` and `analysis.py` to the list for the next freeze.

### P2-6. Reproducibility of the environment

Until this review there was no lock file and no clean install had been tried (the runners use `PYTHONPATH` and a
shared venv). `requirements-lock.txt` now pins the CPU test environment. The GPU reference environment (torch
2.14.1+cu130, transformers 4.48.1, python 3.11.17) is recorded in `baselines_meta.json` but pinned nowhere in
the repo.

### P2-7. Type checks

`mypy --ignore-missing-imports src/foldrecall` (not strict) on the first snapshot: 11 errors in 4 files.
`llm.py:216, 290, 291, 795` call `.strip()` on `str | None` (guarded by logic, not by types); `data.py:180`;
`structure.py:115, 140` (star-expansion into a dataclass, probably false positives); `agent.py:663`
(`add_node` overload). None looks like a live bug. Reported for information, not fixed, and not added to CI.

### P2-8. Secrets hygiene

Good: a search of every file that would be tracked found no user name, no cluster path, no e-mail and no real key
(only `sk-ant-FAKE-...` test constants); a test asserts that the demo files contain none of these; the key file
gets a permission check and its value is redacted from errors. Gap: no automated secret scan before commit or in
CI (for example gitleaks as a pre-commit hook).

---

## P3. Polish

1. Stale defaults that point at superseded item folders: `steps/run_baselines.py:5, 28, 126` (`items_v2`,
   `baselines_v2`, "the official list"), `steps/make_subset.py:16` (`items_v2`), `steps/audit_labels.py:17`
   (`items`). The frozen folder is `items_v3`.
2. Dead conditionals: `steps/compare_arms.py:29` (`... if False else ...`), `steps/make_figures.py:51`
   (`"o" if ... else "o"`) and `:119` (`... if False else ax.transData`).
3. A stray `np.seterr(all="warn")` as the last line of `steps/compare_arms.py:37`, `analyze_retest.py:90` and
   `report_baselines.py:42`: it runs after everything else and does nothing.
4. `README.md:91` says 324 tests; the 15:30 snapshot collects 372.
5. `README.md:70` says `/judge` is a stub (501) while `judge.py` is being implemented. Update when it lands.
6. Figure labels hard-code "56 retested domains" and "40 pairs (20 domains)" in `steps/make_figures.py`; take
   them from the data.
7. `ruff check` fails on the 15:30 snapshot with one finding in a file added during the review:
   `steps/plot_exploratory.py:130` (B007, unused loop variable `lab`). The first snapshot was clean.
8. `mcp_server.main()` starts the server without an allow-list; the agent enforces own-sequence itself. Say so in
   the docstring or pass the list.
9. The item-id salt is `fr<seed>` and the seed is published, so ids can be recomputed from a domain name. Ids are
   not in the prompt, so this is harmless; do not describe the ids as secret.
10. The protocol says tolerated variants are "within 1 kcal/mol of the wild type" on both proteases; the code
    checks only the lower side (`>= wt - 1`). 0 of 216 are more than 1 above, so no item changes.

---

## Install test (Task 3)

Fresh venv on the cluster node, Linux x86_64, system Python 3.14.6, direct access to PyPI.

| step | result |
|---|---|
| `pip install -e ".[agent,dev]"` | exit 0 |
| torch, transformers, matplotlib | absent, as intended |
| `ruff check src tests scripts` | first snapshot: all checks passed. 15:30 snapshot: 1 finding (P3-7) |
| `pytest -q` | first snapshot: 328 passed, 2 skipped. 15:30 snapshot: 370 passed, 2 skipped, 16 s |
| the 2 skips | `tests/test_baselines.py` (two tests that need torch), clean `importorskip`, no error |
| network, key, GPU | none used; the run had `HOME` pointed at an empty folder and all `ANTHROPIC_*` and `FOLDRECALL_*` variables unset |
| `.[gpu]` | not tried (large download, not needed for the tests) |

Coverage on the 15:30 snapshot (pytest-cov, review tool only): total 92%.
agent 96, analysis 96, baselines 72, data 90, judge 93, llm 95, mcp_server 81, prompts 97, replay 92, service 99,
stats 93, structure 86, tools 85. `scripts/` is not measured and is mostly untested (P2-3).

Files added by this review:

* `requirements-lock.txt`: `pip freeze` of that venv minus the local package and minus the review-only tools.
  It is a pin for Python 3.14; several of its versions do not exist for Python 3.10.
* `.github/workflows/ci.yml`: matrix 3.10 / 3.11 / 3.12 / 3.14, `pip install -e ".[agent,dev]"`, an import check
  so that missing optional packages fail instead of skipping, `ruff check src tests scripts`, `pytest -q -rs`.
  No secrets, no model provider, no GPU.

**The workflow has NOT been run on GitHub** (true when this review was written; it first ran, and passed after two fixes, on 10 December 2026). Only its commands were run by hand on the cluster, and only under
Python 3.14.6. Python 3.10, 3.11 and 3.12 are untested: without lower bounds in `pyproject.toml` (P2-1) pip may
resolve older `mcp` or `anthropic` versions there and tests may fail or skip. Expect to fix bounds on the first
real run. As it stands the lint step fails because of P3-7.

---

## What I did not check

* The 50 "natural" names one by one against the PDB (only the design entries the models happened to name).
* Whether the tool-arm calibration set contains homologues of the six constructs (P1-1, last paragraph).
* The GPU reference code path (`baselines.py` is 72% covered; the torch tests were skipped here). The stored
  reference scores were recomputed into accuracies, not regenerated.
* `service.py`, `judge.py` and their tests in depth: they were being edited during the review.
* Python versions other than 3.14.
