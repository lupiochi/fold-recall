"""Part 4: compute the frozen ESM-2 vectors of every chain the arms will read, once, into the shared cache.

    python scripts/p4_features.py --data-dir $E/fold-recall/p3 --cache $E/fold-recall/p4/feats [--device cuda]
        [--afdb-dir afdb_big]

Chains: the PDB training pool, the AFDB pool (--afdb-dir, default afdb), validation, test. Files are keyed by
chain id and sequence hash; <cache>/DONE.json (DONE_<afdb-dir>.json for another --afdb-dir) marks completion.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from foldrecall import fold3_llm as fl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p4_train import prepare_features  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--esm-id", default=fl.ESM_ID)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--afdb-dir", default="afdb", help="AFDB pool folder inside --data-dir (default afdb; e.g. afdb_big)"
    )
    args = p.parse_args(argv)
    data = Path(args.data_dir)
    chains = (
        fl.load_chains(data, "train")
        + fl.load_afdb(data, args.afdb_dir)
        + fl.load_chains(data, "val")
        + fl.load_chains(data, "test")
    )
    cache = Path(args.cache) / "esm2_t33_650M"
    source = prepare_features(chains, args.esm_id, cache, args.device)
    missing = [c["chain_id"] for c in chains if not source.paths[c["chain_id"]].exists()]
    if missing:
        raise SystemExit(f"{len(missing)} feature files are missing, e.g. {missing[:3]}")
    marker = "DONE.json" if args.afdb_dir == "afdb" else f"DONE_{args.afdb_dir}.json"
    (Path(args.cache) / marker).write_text(
        json.dumps({"n_chains": len(chains), "esm_id": args.esm_id}), encoding="utf-8"
    )
    print(f"done: {len(chains)} chains", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
