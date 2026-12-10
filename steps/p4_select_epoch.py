"""Part 4 (Amendment 6b): choose the epoch of an LMFold arm on the validation chains that have NO relative above 30% identity.

    python scripts/p4_select_epoch.py --run-dir RUN --data-dir P3 --out-dir EVAL --feature-cache FE

The trainer picks `best_epoch` on the mean full-length TM of ALL 310 validation chains, and 152 of them have a training relative
at 90% identity or more, so that choice rewards the epoch that recalls near-duplicates best. The rule of Amendment 6b selects on the
82 validation chains whose 30% cluster has no relative above 30% (`unit_stratum` in {novel, <30%}), the subset that matches the
headline. Every complete epoch checkpoint of the run is scored on the validation split (the test split is never read here); the epoch
with the highest mean TM-full on that subset wins, ties go to the earlier epoch. Writes epoch_selection_<run>.csv (one row per epoch:
TM-full on the subset and on all chains, n) and selected_epoch_<run>.json (the epoch, the rule, the numbers). Use that epoch as
`p4_predict.py --epoch N` for every test number.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from foldrecall import fold3
from foldrecall import fold3_llm as fl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p4_predict import load_trained  # noqa: E402
from p4_train import predict_ca, prepare_features  # noqa: E402

SUBSET_STRATA = ("novel", "<30%")


def subset_ids(strata_rows: list[dict]) -> set[str]:
    return {r["chain_id"] for r in strata_rows if r["unit_stratum"] in SUBSET_STRATA}


def choose_epoch(table: list[dict], key: str = "tm_full_le30") -> int:
    """The epoch with the highest `key`; ties go to the earlier epoch."""
    best = max(table, key=lambda r: (round(float(r[key]), 6), -int(r["epoch"])))
    return int(best["epoch"])


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--feature-cache", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-chains", type=int, default=0, help="smoke tests only")
    p.add_argument("--partial", action="store_true",
                   help="monitoring of a run that is still training: score the epochs finished so far, write the table as "
                        "epoch_selection_<run>_partial.csv and choose nothing (no selected_epoch file)")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    run_dir, out, data = Path(args.run_dir), Path(args.out_dir), Path(args.data_dir)
    summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "done" and not args.partial:
        raise SystemExit("the training run is not finished (use --partial to monitor one that is still training)")
    arm = summary["arm"]
    out.mkdir(parents=True, exist_ok=True)
    chains = fl.load_chains(data, "val")
    if args.max_chains:
        chains = chains[: args.max_chains]
    with open(data / "strata_val.csv", newline="", encoding="utf-8") as handle:
        keep = subset_ids(list(csv.DictReader(handle)))
    source = prepare_features(chains, summary["esm_id"], Path(args.feature_cache) / "esm2_t33_650M", args.device)
    epochs = sorted(int(p.name.split("_")[1]) for p in run_dir.glob("epoch_*") if (p / "DONE").exists())
    table = []
    for epoch in epochs:
        trunk = load_trained(summary, run_dir / f"epoch_{epoch:02d}", args.device)
        pred = predict_ca(trunk, source, chains, args.device, args.batch)
        tm = {c["chain_id"]: fold3.tm_score(pred[c["chain_id"]][:, 1], c["coords"], norm="full") for c in chains}
        sub = [v for k, v in tm.items() if k in keep]
        table.append({"epoch": epoch, "tm_full_le30": float(np.mean(sub)) if sub else float("nan"), "n_le30": len(sub),
                      "tm_full_all": float(np.mean(list(tm.values()))), "n_all": len(tm)})
        print(json.dumps(table[-1]), flush=True)
        del trunk
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    suffix = "_partial" if args.partial else ""
    with open(out / f"epoch_selection_{run_dir.name}{suffix}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    if args.partial:
        print(json.dumps({"partial": True, "epochs_scored": [r["epoch"] for r in table]}), flush=True)
        return 0
    chosen = choose_epoch(table)
    payload = {"arm": arm, "run_dir": str(run_dir), "selected_epoch": chosen, "rule": "highest mean TM-full on validation chains "
               "with unit_stratum in {novel, <30%}; ties to the earlier epoch", "trainer_best_epoch_all_val": summary["best_epoch"],
               "table": table}
    (out / f"selected_epoch_{run_dir.name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"selected_epoch": chosen, "trainer_best_epoch_all_val": summary["best_epoch"]}), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(parse(argv))


if __name__ == "__main__":
    raise SystemExit(main())
