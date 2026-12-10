"""Pick the chains shown in the structure videos by a fixed rule (rendering only; no score enters any table).

    python select_chains.py --root <fold-recall root> --out selection.json

Chains with `unit_stratum` "novel" or "<30%" and length 60..150, ranked by the TM-full of
pred_P4-LLM_real_<split>.csv (ties: chain id), nearest rank. VAL takes q25, q50, q75; TEST takes q75.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

LE30_STRATA = ("novel", "<30%")
LEN_MIN, LEN_MAX = 60, 150


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def ranked(root: Path, split: str) -> list[dict]:
    p3, pred = root / "p3" / "results", root / "p4" / "pred" / "P4-LLM"
    unit = {r["chain_id"]: r for r in _rows(p3 / f"per_chain_{split}.csv")}
    out = []
    for r in _rows(pred / f"pred_P4-LLM_real_{split}.csv"):
        u = unit[r["chain_id"]]
        length = int(r["length"])
        if u["unit_stratum"] in LE30_STRATA and LEN_MIN <= length <= LEN_MAX:
            out.append(
                {
                    "chain_id": r["chain_id"],
                    "length": length,
                    "tm_full": float(r["tm_full"]),
                    "unit_stratum": u["unit_stratum"],
                }
            )
    out.sort(key=lambda d: (d["tm_full"], d["chain_id"]))
    return out


def n_all_le30(root: Path, split: str) -> int:
    p3 = root / "p3" / "results"
    return sum(r["unit_stratum"] in LE30_STRATA for r in _rows(p3 / f"per_chain_{split}.csv"))


def nearest_rank(n: int, p: float) -> int:
    return int(round(p * (n - 1)))


def select(root: Path) -> dict:
    val, test = ranked(root, "val"), ranked(root, "test")
    sel = {
        "rule": {
            "le30": "unit_stratum in (novel, <30%)",
            "length": [LEN_MIN, LEN_MAX],
            "sort": "P4-LLM epoch-6 TM-full ascending",
            "rank": "nearest, index round(p*(n-1))",
        },
        "n_val_le30_all_lengths": n_all_le30(root, "val"),
        "n_test_le30_all_lengths": n_all_le30(root, "test"),
        "n_val": len(val),
        "n_test": len(test),
        "val": {},
        "test": {},
    }
    for name, p in (("q25", 0.25), ("q50", 0.50), ("q75", 0.75)):
        k = nearest_rank(len(val), p)
        sel["val"][name] = {**val[k], "rank": k, "n": len(val), "split": "val"}
    k = nearest_rank(len(test), 0.75)
    sel["test"]["t75"] = {**test[k], "rank": k, "n": len(test), "split": "test"}
    sel["val_sorted"] = val  # kept so that a pick that cannot be rendered can move UP in rank
    sel["test_sorted"] = test
    return sel


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the fold-recall data root (contains p3/ and p4/)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = select(Path(a.root))
    Path(a.out).write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if not k.endswith("_sorted")}))
