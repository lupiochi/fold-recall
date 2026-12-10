"""Part 3: the registered tests R1-R7, U1-U2 and the registered readings for the trained folder arms.

    python scripts/p3_analyze_arms.py --pred-root <p3>/pred --tables <p3>/results --out <folder> [--pool pdb]

Reads the per-chain CSVs of p3_predict.py and per_chain_test.csv of p3_score.py. Full-length TM-score is primary;
unit = 30% cluster; bootstrap 10,000 seed 0; sign-flip 200,000; one Holm family per subset.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foldrecall import stats  # noqa: E402

RUNS = (
    "S-ESM-T",
    "S0-ESM",
    "S-LLM-T-x2",
    "S-LLM-T-x1",
    "S-LLM-T-x2-random",
    "S-ESM-D",
    "S-LLME-T-x2",
    "S-LLME-T-x2-random",
)
MODES = ("real", "off", "shuffled", "shufseq")
SHUFFLE_MARGIN = 0.10
NONINFERIORITY = (
    0.02  # Amendment 5: "no worse than the pLM head" = lower bound of the CI of B2 above -0.02 TM
)
ROBUST_GAIN = 0.10  # Amendment 5: "learns to distrust wrong content" = lower bound of D1 at or above 0.10 TM
ROBUST_COST = 0.03  # Amendment 5: "robustness costs no recall" = lower bound of D2 above -0.03 TM


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_runs(root: Path, pool: str) -> dict[str, dict[str, dict]]:
    """{'<run>|<mode>': {chain_id: row}} for every prediction folder that exists (the PDB+AFDB runs carry the pool suffix)."""
    out: dict[str, dict[str, dict]] = {}
    for run in RUNS:
        for mode in MODES:
            folder = root / f"{run}_{pool}_{mode}"
            files = sorted(folder.glob("pred_*_test.csv")) if folder.exists() else []
            if files:
                out[f"{run}|{mode}"] = {r["chain_id"]: r for r in read_rows(files[0])}
    return out


def values(preds: dict[str, dict], key: str, ids: list[str], column: str = "tm_full") -> np.ndarray | None:
    if key not in preds or any(i not in preds[key] or preds[key][i].get(column, "") == "" for i in ids):
        return None
    return np.array([float(preds[key][i][column]) for i in ids])


def paired(a: np.ndarray, b: np.ndarray, ids: list[str], units: list[str]) -> stats.PairedDifference:
    return stats.paired_difference(a, b, units, ids_a=ids, ids_b=ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred-root", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", default="pdb")
    ap.add_argument(
        "--afdb-pool", default="pdb+afdb", help="suffix of the PDB+AFDB runs (R6); absent runs are skipped"
    )
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    preds = load_runs(Path(args.pred_root), args.pool)
    afdb = load_runs(Path(args.pred_root), args.afdb_pool)
    preds.update({f"{k}@{args.afdb_pool}": v for k, v in afdb.items()})
    base = {r["chain_id"]: r for r in read_rows(Path(args.tables) / "per_chain_test.csv")}
    ids_all = sorted(base)
    c30 = {i: base[i]["c30"] for i in ids_all}
    has_hit = {i: base[i]["has_hit"] == "1" for i in ids_all}
    subsets = {
        "all": ids_all,
        "with_hit": [i for i in ids_all if has_hit[i]],
        "no_hit": [i for i in ids_all if not has_hit[i]],
    }

    def col(name: str, ids: list[str]) -> np.ndarray:
        return np.array([float(base[i][name]) for i in ids])

    # (label, subsets where it applies, function(ids) -> (a, b) or None)
    def pair_of(key_a: str, key_b: str):
        return lambda ids: (values(preds, key_a, ids), values(preds, key_b, ids))

    def delta(key_hi: str, key_lo: str):
        """The per-chain difference of two runs/modes (None when one is missing)."""

        def fn(ids):
            hi, lo = values(preds, key_hi, ids), values(preds, key_lo, ids)
            return None if hi is None or lo is None else hi - lo

        return fn

    def pair_of_deltas(a: tuple[str, str], b: tuple[str, str]):
        return lambda ids: (delta(*a)(ids), delta(*b)(ids))

    tests = [
        ("R1 recall gain: S-ESM-T real - off", ("with_hit",), pair_of("S-ESM-T|real", "S-ESM-T|off")),
        (
            "R2 right template: S-ESM-T real - shuffled",
            ("with_hit",),
            pair_of("S-ESM-T|real", "S-ESM-T|shuffled"),
        ),
        ("R3 reading: S-ESM-T off - S0-ESM", ("all", "no_hit"), pair_of("S-ESM-T|off", "S0-ESM|off")),
        (
            "R4 LLM adds to an encoder: S-LLM-T-x2 off - S-ESM-T off",
            ("all", "no_hit"),
            pair_of("S-LLM-T-x2|off", "S-ESM-T|off"),
        ),
        (
            "R5 reading twice: S-LLM-T-x2 off - x1 off",
            ("all", "no_hit"),
            pair_of("S-LLM-T-x2|off", "S-LLM-T-x1|off"),
        ),
        (
            "R6 distillation: S-ESM-T PDB+AFDB off - PDB off",
            ("all", "no_hit"),
            pair_of(f"S-ESM-T|off@{args.afdb_pool}", "S-ESM-T|off"),
        ),
        (
            "R7 pretraining: S-LLM-T-x2 off - random-initialised off",
            ("all", "no_hit"),
            pair_of("S-LLM-T-x2|off", "S-LLM-T-x2-random|off"),
        ),
        (
            "U1 system - ESMFold",
            ("all", "with_hit"),
            lambda ids: (col("tm_full_system", ids), col("tm_full_engine", ids)),
        ),
        (
            "U2 system - template-only",
            ("all", "with_hit"),
            lambda ids: (col("tm_full_system", ids), col("tm_full_template", ids)),
        ),
        # family B (the bridge): its own Holm family, computed beside the R and U family, never merged with it
        (
            "B1 pLM vectors help the LLM: S-LLME-T-x2 off - S-LLM-T-x2 off",
            ("all", "no_hit"),
            pair_of("S-LLME-T-x2|off", "S-LLM-T-x2|off"),
        ),
        (
            "B2 LLM in the loop vs the pLM head: S-LLME-T-x2 off - S-ESM-T off",
            ("all", "no_hit"),
            pair_of("S-LLME-T-x2|off", "S-ESM-T|off"),
        ),
        (
            "B3 language pretraining: S-LLME-T-x2 off - random-initialised off",
            ("all", "no_hit"),
            pair_of("S-LLME-T-x2|off", "S-LLME-T-x2-random|off"),
        ),
        (
            "B4 recall gain: S-LLME-T-x2 real - off",
            ("with_hit",),
            pair_of("S-LLME-T-x2|real", "S-LLME-T-x2|off"),
        ),
        (
            "B5 right template: S-LLME-T-x2 real - shuffled",
            ("with_hit",),
            pair_of("S-LLME-T-x2|real", "S-LLME-T-x2|shuffled"),
        ),
        (
            "B6 recall gain, bridged LLM minus pLM head",
            ("with_hit",),
            pair_of_deltas(("S-LLME-T-x2|real", "S-LLME-T-x2|off"), ("S-ESM-T|real", "S-ESM-T|off")),
        ),
        # family D (distractor training): its own Holm family
        (
            "D1 distrusts wrong content: S-ESM-D shuffled - S-ESM-T shuffled",
            ("with_hit",),
            pair_of("S-ESM-D|shuffled", "S-ESM-T|shuffled"),
        ),
        (
            "D2 cost on real templates: S-ESM-D real - S-ESM-T real",
            ("with_hit",),
            pair_of("S-ESM-D|real", "S-ESM-T|real"),
        ),
        ("D3 reading: S-ESM-D off - S-ESM-T off", ("all", "no_hit"), pair_of("S-ESM-D|off", "S-ESM-T|off")),
        ("D4 recall gain: S-ESM-D real - off", ("with_hit",), pair_of("S-ESM-D|real", "S-ESM-D|off")),
    ]
    rows = []
    for sub, ids in subsets.items():
        units = [c30[i] for i in ids]
        families: dict[str, list] = {}
        for label, where, fn in tests:
            if sub not in where or len(ids) < 4:
                continue
            a, b = fn(ids)
            if a is None or b is None:
                continue
            families.setdefault(label[0] if label[0] in "BD" else "R", []).append(
                (label, paired(a, b, ids, units))
            )
        for family, fam in families.items():  # one Holm family per subset and family (R+U, B, D)
            adj = stats.holm([r.p for _, r in fam])
            for (label, r), p_adj in zip(fam, adj, strict=True):
                rows.append(
                    {
                        "subset": sub,
                        "family": family,
                        "test": label,
                        "n_chains": r.n_pairs,
                        "n_units": r.n_units,
                        "mean_a": r.mean_a,
                        "mean_b": r.mean_b,
                        "diff": r.diff,
                        "ci_low": r.ci_low,
                        "ci_high": r.ci_high,
                        "p": r.p,
                        "p_holm": float(p_adj),
                    }
                )
    write(out / "arms_tests.csv", rows)

    # descriptive: every run and mode, by subset and stratum, with n and spread
    desc = []
    chain_stratum = {i: base[i]["stratum"] for i in ids_all}
    sets = {
        **subsets,
        **{
            f"stratum {s}": [i for i in ids_all if chain_stratum[i] == s]
            for s in sorted(set(chain_stratum.values()))
        },
    }
    models = {"ESMFold": "tm_full_engine", "template-only": "tm_full_template", "system": "tm_full_system"}
    for sub, ids in sets.items():
        if len(ids) < 2:
            continue
        units = [c30[i] for i in ids]
        for name, column in models.items():
            desc.append(
                {
                    "subset": sub,
                    "model": name,
                    "metric": "tm_full",
                    **stats.summary_row(col(column, ids), units),
                    "n_chains": len(ids),
                }
            )
        for key in preds:
            for metric in ("tm_full", "tm_resolved", "lddt", "contact_precision"):
                v = values(preds, key, ids, metric)
                if v is not None:
                    desc.append(
                        {
                            "subset": sub,
                            "model": key,
                            "metric": metric,
                            **stats.summary_row(v, units),
                            "n_chains": len(ids),
                        }
                    )
    write(out / "arms_summary.csv", desc)

    # the residue-shuffle (causal) test: loss of TM when the prediction comes from a shuffled sequence
    shuf = []
    for run in RUNS:
        for pool_tag in ("", f"@{args.afdb_pool}"):
            off, sh = f"{run}|off{pool_tag}", f"{run}|shufseq{pool_tag}"
            ids = subsets["all"]
            a, b = values(preds, off, ids), values(preds, sh, ids, "tm_full_vs_true")
            if a is None or b is None:
                continue
            r = paired(a, b, ids, [c30[i] for i in ids])
            shuf.append(
                {
                    "run": run + pool_tag,
                    "tm_original": r.mean_a,
                    "tm_shuffled_sequence": r.mean_b,
                    "loss": r.diff,
                    "ci_low": r.ci_low,
                    "ci_high": r.ci_high,
                    "loses_at_least_0.10": bool(r.ci_low >= SHUFFLE_MARGIN),
                }
            )
    write(out / "arms_shuffle.csv", shuf)

    # readings, exactly as registered
    def get(label: str, sub: str):
        return next((r for r in rows if r["test"].startswith(label) and r["subset"] == sub), None)

    def yes(r) -> bool:
        return r is not None and r["diff"] > 0 and r["ci_low"] > 0 and r["p_holm"] < 0.05

    r1, r2, r3 = get("R1", "with_hit"), get("R2", "with_hit"), get("R3", "no_hit")
    shuf_ok = any(s["run"] == "S-ESM-T" and s["loses_at_least_0.10"] for s in shuf)
    readings = [
        (
            "A trained folder recalls (R1 > 0 and R2 > 0, Holm p < 0.05, chains with a hit)",
            yes(r1) and yes(r2) if r1 and r2 else "not computed",
        ),
        (
            "It reads (R3 > 0 on no-hit chains, Holm p < 0.05, and the residue shuffle loses >= 0.10 TM)",
            (yes(r3) and shuf_ok) if r3 else "not computed",
        ),
        (
            "The LLM adds to an encoder (R4 > 0, Holm p < 0.05, all chains)",
            yes(get("R4", "all")) if get("R4", "all") else "not computed",
        ),
        (
            "Reading twice helps (R5 > 0, Holm p < 0.05, all chains)",
            yes(get("R5", "all")) if get("R5", "all") else "not computed",
        ),
        (
            "Distillation helps (R6 > 0, Holm p < 0.05, all chains)",
            yes(get("R6", "all")) if get("R6", "all") else "not computed",
        ),
        (
            "The system improves on its engine (U1 > 0, Holm p < 0.05, all chains)",
            yes(get("U1", "all")) if get("U1", "all") else "not computed",
        ),
        (
            "pLM vectors help the LLM (B1 > 0, Holm p < 0.05, all chains)",
            yes(get("B1", "all")) if get("B1", "all") else "not computed",
        ),
        (
            "The bridged LLM adds to the pLM head (B2 > 0, Holm p < 0.05, all chains)",
            yes(get("B2", "all")) if get("B2", "all") else "not computed",
        ),
        (
            f"The bridged LLM is no worse than the pLM head (B2 lower CI bound > -{NONINFERIORITY}, all chains)",
            (get("B2", "all")["ci_low"] > -NONINFERIORITY) if get("B2", "all") else "not computed",
        ),
        (
            "Language pretraining matters once the pLM supplies the sequence (B3 > 0, Holm p < 0.05, all chains)",
            yes(get("B3", "all")) if get("B3", "all") else "not computed",
        ),
        (
            f"The folder learns to distrust wrong content (D1 lower CI bound >= {ROBUST_GAIN} and D4 > 0 with Holm p < 0.05, chains with a hit)",
            ((get("D1", "with_hit")["ci_low"] >= ROBUST_GAIN) and yes(get("D4", "with_hit")))
            if get("D1", "with_hit") and get("D4", "with_hit")
            else "not computed",
        ),
        (
            f"Robustness costs no recall (D2 lower CI bound > -{ROBUST_COST}, chains with a hit)",
            (get("D2", "with_hit")["ci_low"] > -ROBUST_COST) if get("D2", "with_hit") else "not computed",
        ),
    ]
    write(out / "arms_readings.csv", [{"reading": a, "holds": b} for a, b in readings])
    for a, b in readings:
        print(f"{b!s:14s} {a}")
    return 0


def write(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0])
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    raise SystemExit(main())
