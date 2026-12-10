"""Part 3: the analysis of the trained arms on synthetic prediction tables."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("p3_analyze_arms", ROOT / "steps" / "p3_analyze_arms.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build(tmp: Path, n: int = 80, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    base, pred = [], {}
    for i in range(n):
        cid = f"test{i:05d}"
        hit = i % 4 != 0
        eng = float(np.clip(rng.normal(0.8, 0.08), 0, 1))
        base.append(
            {
                "chain_id": cid,
                "c30": i // 2,
                "has_hit": int(hit),
                "stratum": ">=90%" if hit else "novel",
                "unit_stratum": ">=90%" if hit else "novel",
                "tm_full_engine": eng,
                "tm_full_template": 0.5 if hit else 0.0,
                "tm_full_system": eng + (0.03 if hit else 0.0),
            }
        )
        read = float(np.clip(rng.normal(0.5, 0.05), 0, 1))
        pred[cid] = {
            "S-ESM-T|off": read,
            "S-ESM-T|real": read + (0.2 if hit else 0.0),
            "S-ESM-T|shuffled": read - 0.01,
            "S0-ESM|off": read - 0.1,
            "S-ESM-T|shufseq": read - 0.2,
        }
    write(tmp / "tables" / "per_chain_test.csv", base)
    for key, _ in next(iter(pred.values())).items():
        run, mode = key.split("|")
        write(
            tmp / "pred" / f"{run}_pdb_{mode}" / f"pred_X_{mode}_test.csv",
            [
                {
                    "chain_id": c,
                    "length": 100,
                    "tm_full": v[key],
                    "tm_resolved": v[key],
                    "lddt": 0.5,
                    "contact_precision": 0.4,
                    "stratum": "",
                    "c30": "",
                    "tm_full_vs_true": v[key],
                }
                for c, v in pred.items()
            ],
        )


def test_analysis_runs_and_readings_follow_the_data(tmp_path, capsys):
    build(tmp_path)
    mod = load()
    assert (
        mod.main(
            [
                "--pred-root",
                str(tmp_path / "pred"),
                "--tables",
                str(tmp_path / "tables"),
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )
    with open(tmp_path / "out" / "arms_tests.csv", newline="") as h:
        tests = {(r["subset"], r["test"].split(" ")[0]): r for r in csv.DictReader(h)}
    assert (
        float(tests[("with_hit", "R1")]["diff"]) > 0.15 and float(tests[("with_hit", "R1")]["p_holm"]) < 0.05
    )
    assert abs(float(tests[("with_hit", "R2")]["diff"]) - 0.21) < 0.03  # real minus shuffled
    assert float(tests[("all", "R3")]["diff"]) > 0.08 and ("no_hit", "R3") in tests
    assert ("all", "R4") not in tests and ("all", "R7") not in tests  # runs that do not exist are skipped
    assert ("all", "U1") in tests and ("no_hit", "U1") not in tests
    with open(tmp_path / "out" / "arms_readings.csv", newline="") as h:
        readings = {r["reading"]: r["holds"] for r in csv.DictReader(h)}
    pick = lambda start: next(v for k, v in readings.items() if k.startswith(start))  # noqa: E731
    assert pick("A trained folder recalls") == "True"
    assert pick("It reads") == "True"  # R3 holds and the shuffle loses 0.2
    assert pick("The LLM adds") == "not computed"
    with open(tmp_path / "out" / "arms_shuffle.csv", newline="") as h:
        shuf = list(csv.DictReader(h))
    assert shuf and shuf[0]["loses_at_least_0.10"] == "True"


def test_bridge_and_distractor_families_have_their_own_holm_family_and_readings(tmp_path):
    build(tmp_path)
    rng = np.random.default_rng(1)
    with open(tmp_path / "tables" / "per_chain_test.csv", newline="") as h:
        base = {r["chain_id"]: r for r in csv.DictReader(h)}
    off = {c: float(np.clip(rng.normal(0.5, 0.05), 0, 1)) for c in base}
    hit = {c: base[c]["has_hit"] == "1" for c in base}
    synth = {  # (run, mode): per-chain TM
        ("S-LLME-T-x2", "off"): {c: off[c] + 0.01 for c in base},
        ("S-LLME-T-x2", "real"): {c: off[c] + 0.01 + (0.2 if hit[c] else 0.0) for c in base},
        ("S-LLME-T-x2", "shuffled"): {c: off[c] - 0.02 for c in base},
        ("S-LLME-T-x2-random", "off"): {c: off[c] - 0.15 for c in base},
        ("S-ESM-D", "off"): {c: off[c] for c in base},
        ("S-ESM-D", "real"): {c: off[c] + (0.19 if hit[c] else 0.0) for c in base},
        ("S-ESM-D", "shuffled"): {c: off[c] + 0.0 for c in base},
    }
    for (run, mode), tm in synth.items():
        write(
            tmp_path / "pred" / f"{run}_pdb_{mode}" / f"pred_X_{mode}_test.csv",
            [
                {
                    "chain_id": c,
                    "length": 100,
                    "tm_full": v,
                    "tm_resolved": v,
                    "lddt": 0.5,
                    "contact_precision": 0.4,
                    "stratum": "",
                    "c30": "",
                    "tm_full_vs_true": v,
                }
                for c, v in tm.items()
            ],
        )
    # the existing S-ESM-T shuffled run sits at (read - 0.01), so S-ESM-D shuffled (about read) beats it by ~0.01 only:
    # D1 must NOT meet the 0.10 margin here, and the reading must say so
    mod = load()
    assert (
        mod.main(
            [
                "--pred-root",
                str(tmp_path / "pred"),
                "--tables",
                str(tmp_path / "tables"),
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )
    with open(tmp_path / "out" / "arms_tests.csv", newline="") as h:
        rows = list(csv.DictReader(h))
    fam = {(r["subset"], r["test"].split(" ")[0]): r["family"] for r in rows}
    assert (
        fam[("with_hit", "B4")] == "B" and fam[("with_hit", "D4")] == "D" and fam[("with_hit", "R1")] == "R"
    )
    assert (
        ("all", "B1") not in fam and ("all", "B2") in fam and ("all", "B3") in fam
    )  # B1 needs S-LLM-T-x2, which is absent
    b3 = next(r for r in rows if r["subset"] == "all" and r["test"].startswith("B3"))
    assert float(b3["diff"]) > 0.1 and float(b3["p_holm"]) < 0.05
    with open(tmp_path / "out" / "arms_readings.csv", newline="") as h:
        readings = {r["reading"]: r["holds"] for r in csv.DictReader(h)}
    assert (
        readings[
            "Language pretraining matters once the pLM supplies the sequence (B3 > 0, Holm p < 0.05, all chains)"
        ]
        == "True"
    )
    distrust = next(
        v for k, v in readings.items() if k.startswith("The folder learns to distrust wrong content")
    )
    assert distrust == "False"
