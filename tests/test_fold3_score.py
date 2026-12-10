"""Part 3: the scoring script end to end on a synthetic data folder (no GPU, no mmseqs)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location("p3_score", ROOT / "steps" / "p3_score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_folder(tmp: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    fixtures = [np.load(DATA / f"ca_{n}.npy").astype(float) for n in ("1ubq", "1pga", "2lzm")]
    train = {f"train{i:05d}": f.astype(np.float32) for i, f in enumerate(fixtures)}
    np.savez(tmp / "coords_train.npz", **train)
    with open(tmp / "chains_train.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["chain_id", "seq", "length"])
        for k, f in train.items():
            w.writerow([k, "A" * len(f), len(f)])
    for split, n in (("val", 45), ("test", 60)):
        coords, engine = {}, {}
        chains, hits, strata = [], [], []
        for i in range(n):
            base = fixtures[i % 3]
            cid = f"{split}{i:05d}"
            true = base + rng.normal(0, 0.3, base.shape)
            e_noise = rng.choice([1.0, 3.0, 6.0])  # engine quality varies
            ca = true + rng.normal(0, e_noise, base.shape)
            has_hit = i % 4 != 0
            coords[cid] = true.astype(np.float32)
            engine[f"ca_{cid}"] = ca.astype(np.float32)
            engine[f"plddt_{cid}"] = np.full(len(base), 95.0 - 10 * e_noise, dtype=np.float32)
            length = len(base)
            chains.append(
                {"chain_id": cid, "seq": "A" * length, "length": length, "resolved": length, "c30": i // 2}
            )
            aln = "A" * length
            identity = 0.35 + 0.6 * ((i % 5) / 4)
            hits.append(
                {
                    "chain_id": cid,
                    "stratum": "50-90%" if has_hit else "novel",
                    "target": f"train{i % 3:05d}" if has_hit else "",
                    "fident": f"{identity:.3f}" if has_hit else "",
                    "qcov": "0.95" if has_hit else "",
                    "evalue": "1e-20" if has_hit else "",
                    "bits": "100" if has_hit else "",
                    "qstart": 1 if has_hit else "",
                    "tstart": 1 if has_hit else "",
                    "qaln": aln if has_hit else "",
                    "taln": aln if has_hit else "",
                }
            )
            strata.append(
                {
                    "chain_id": cid,
                    "c30": i // 2,
                    "stratum": "50-90%" if has_hit else "novel",
                    "unit_stratum": "50-90%" if has_hit else "novel",
                    "length": length,
                }
            )
        np.savez(tmp / f"coords_{split}.npz", **coords)
        np.savez(tmp / f"esmfold_{split}.npz", **engine)
        for name, rows in (("chains", chains), ("hits", hits), ("strata", strata)):
            with open(tmp / f"{name}_{split}.csv", "w", newline="") as h:
                w = csv.DictWriter(h, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)


def test_score_end_to_end(tmp_path):
    data, out = tmp_path / "p3", tmp_path / "out"
    data.mkdir()
    build_folder(data)
    mod = load_script()
    assert mod.main(["--data", str(data), "--out", str(out)]) == 0
    for name in (
        "router.json",
        "calibration.json",
        "summary.csv",
        "tests.csv",
        "routing.csv",
        "per_chain_test.csv",
    ):
        assert (out / name).exists(), name
    router = json.loads((out / "router.json").read_text())
    assert router["n_fit_chains"] == 33  # val chains with a hit: 45 minus every 4th
    with open(out / "per_chain_test.csv", newline="") as h:
        rows = list(csv.DictReader(h))
    assert len(rows) == 60
    for r in rows:
        if r["has_hit"] == "0":  # no hit: the system IS the engine, by construction
            assert float(r["tm_full_system"]) == float(r["tm_full_engine"]) and r["routed"] == "0"
        assert float(r["tm_full_oracle"]) >= float(r["tm_full_system"]) - 1e-6
        assert (
            float(r["tm_full_engine"]) <= float(r["tm_res_engine"]) + 1e-6
        )  # full normalisation never exceeds resolved here
    with open(out / "tests.csv", newline="") as h:
        tests = list(csv.DictReader(h))
    assert {t["test"] for t in tests} == {"U1 system - engine", "U2 system - template-only"}
    assert all(0.0 <= float(t["p_holm"]) <= 1.0 for t in tests)
    cal = json.loads((out / "calibration.json").read_text())
    assert cal["spearman_test"] > 0.5  # pLDDT was built to track engine quality


def test_ece_is_zero_for_perfect_calibration():
    mod = load_script()
    x = np.linspace(0, 1, 100)
    assert mod.ece(x, x) == 0.0
    assert mod.ece(x, x + 0.1) > 0.09
