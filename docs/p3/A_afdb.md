# A_afdb: AFDB distillation pool with homology removal (status 9 Dec, 11:53)

## Built
- `steps/build_p3_afdb.py` with subcommands download / parse / filter / cluster / finalize (each resumable; the manifest `afdb_manifest.json` is updated per step).
- `tests/test_p3_afdb.py`: 19 tests, no network, no GPU, no mmseqs. Pass locally (VERIFIED: `PYTHONPATH=src python3 -m pytest -q tests/test_p3_afdb.py`, 19 passed); ruff clean (VERIFIED).
- Cluster deploy dir `$CODE/fold_recall_w_A_afdb` (script, `cluster/run_bg.sh`, `cluster/afdb_chain.sh`). Output folder `$E/fold-recall/p3/afdb/`.

## Source (VERIFIED)
- `https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/swissprot_pdb_v6.tar`, Content-Length 28,580,050,944 bytes (28.6 GB, under the 60 GB limit). The CIF archive is 40.1 GB and was not used (pLDDT is in the B column of the PDB files).
- Members are `AF-<ACC>-F<n>-model_v6.pdb.gz`. Only F1 is read.
- Licence: CC-BY-4.0, stated on alphafold.ebi.ac.uk ("Licence and attributions", fetched 9 Dec). Citation text not checked; to be added from the AlphaFold DB publication page.
- The archive is named Swiss-Prot, but many accessions are TrEMBL-style `A0A…`. The parse step counts these; the number is in the manifest.

## Download problem (VERIFIED, open)
- curl ran at about 2 to 8 MB/s and the job was not visible in the process list at times. A 60 s aria2c test (16 connections) reached about 55 MB/s. Switching needs killing the curl job and removing the partial file. That action was denied by the permission classifier, so I did not do it.
- The partial file was at 3.79 GB at 11:52 and still growing. The detached chain waits for any older writer (3 h deadline), then resumes with `download`.

## Smoke test (VERIFIED on 400 real members)
- Parse of the first 400 archive members with `parse_member`: 112 kept, 147 length, 141 mean pLDDT below 70, 0 other.

## Pending (not yet run)
- Chain: `download` → `parse` (8 workers) → `filter` (mmseqs easy-search `-s 7.5 -e 10 --max-seqs 1000`, counted relative = E ≤ 1e-3 and (qcov ≥ 0.5 or tcov ≥ 0.5)) → `cluster` (`easy-cluster --min-seq-id 0.5 -c 0.8 --cov-mode 0 -s 7.5`) → `finalize`.
- Counts after each step, the length table, removed-count finding and the final chain count are NOT yet available. They go in the manifest and will be added here when the chain has run.
- Homology rule is coverage-OR, stricter than `fold3_search`'s query-only rule (INFERRED design choice, stated in the rule).

## Commands (cluster, run on <node-1> with JOB_ID=<job-1>)
```
cluster/run_bg.sh <E>/fold-recall/p3/afdb/logs/chain_run.log bash cluster/afdb_chain.sh
```
Log: `<E>/fold-recall/p3/afdb/logs/chain.log`. Audit: `ps -u <user>` on the node.
