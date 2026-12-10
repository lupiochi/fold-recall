# Provenance

This is a snapshot of a private repository: its history and its as-run tag `as-run-2026-12-10` stay private. Strings that name machines, accounts and unrelated projects were replaced by neutral placeholders (`<user>`, `<node-1>`, `<job-1>`, `$E`, `$CODE`), and a few purely operational files were left out: `docs/STORAGE.md`, `scripts/viz/run_export.sh`, `scripts/packaging/content_long.txt`.

## Hash-pinned or checksummed files whose bytes differ from the tag `as-run-2026-12-10`

| Path now | Path under the tag | sha256 as run | sha256 in this snapshot | Changed lines | What changed |
|---|---|---|---|---|---|
| `results/tables/p4_final/SHA256SUMS.txt` | `results/tables/p4_final/SHA256SUMS.txt` | `85c3c96e1f276de9d80bfcb7d6fc8cb7f7baf54f21e8c1de475f3a80e926973c` | `99b8695251f04123132c44d69e1cd0bcdab533477222d69424a54f514c51fc47` | 1 | checksum of p4_epochs.csv updated |
| `results/tables/p4_final/p4_epochs.csv` | `results/tables/p4_final/p4_epochs.csv` | `f736e5d404c0aa84137dc585688b6bc220740df8038f4bc594b4e4cbf69696ea` | `0b06ab762b93a662779a980ed8767b28ec2e413190d3916a569932240243d519` | 5 | storage path of the cluster |
| `steps/p4_predict.py` | `scripts/p4_predict.py` | `0ae3a3276801fd9d3f8666fa08a27a20674bae5129b77c6b0e2235a393e4f952` | `57f6f76e0842fac46a832d543d3f268bebee6e677e3eb61cc0386b382d38c397` | 1 | login in a default path |
| `steps/p4_train.py` | `scripts/p4_train.py` | `72d118c8960e36c3121786e3261baeabde82442e5dcf46c70c8b3890eec5533b` | `27903e87fd9e7fb3fd5cfed7b9f63b14ed13b9afcae3288f2596b934877359cd` | 1 | login in a default path |

All other hash-pinned or checksummed files (18) are byte-identical to the tag.
