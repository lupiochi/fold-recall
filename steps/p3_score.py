"""Part 3: score ESMFold, the template channel and the routed system on the validation and test chains.

    python scripts/p3_score.py --data <p3 folder> --out <folder for tables>

Reads chains_*.csv, coords_*.npz, esmfold_*.npz, hits_*.csv and strata_*.csv. The router and the pLDDT
calibration are fitted on the VALIDATION chains only. Primary score: TM normalised by the full chain length.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scipy.stats import spearmanr  # noqa: E402

from foldrecall import fold3_search as fs  # noqa: E402
from foldrecall import fold3_system as sysm  # noqa: E402
from foldrecall import fold3_templates as ft  # noqa: E402
from foldrecall import stats  # noqa: E402

MODELS = ("engine", "template", "completed", "system", "oracle")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def per_chain(data: Path, split: str, train_coords) -> list[dict]:
    chains = read_csv(data / f"chains_{split}.csv")
    hits = {r["chain_id"]: r for r in read_csv(data / f"hits_{split}.csv")}
    strata = {r["chain_id"]: r for r in read_csv(data / f"strata_{split}.csv")}
    coords, engine = np.load(data / f"coords_{split}.npz"), np.load(data / f"esmfold_{split}.npz")
    rows = []
    for c in chains:
        cid = c["chain_id"]
        if f"ca_{cid}" not in engine:
            raise SystemExit(f"{cid}: no ESMFold model in esmfold_{split}.npz (the run is not finished)")
        true, ca, plddt = (
            coords[cid].astype(float),
            engine[f"ca_{cid}"].astype(float),
            float(engine[f"plddt_{cid}"].mean()),
        )
        h = hits[cid]
        hit = None
        if h["target"]:
            hit = {
                "qstart": int(h["qstart"]),
                "tstart": int(h["tstart"]),
                "qaln": h["qaln"],
                "taln": h["taln"],
                "fident": float(h["fident"]),
                "qcov": float(h["qcov"]),
                "evalue": float(h["evalue"]),
            }
        models = sysm.chain_models(ca, hit, train_coords[h["target"]].astype(float) if hit else None)
        row = {
            "chain_id": cid,
            "split": split,
            "c30": c["c30"],
            "stratum": strata[cid]["stratum"],
            "unit_stratum": strata[cid]["unit_stratum"],
            "length": int(c["length"]),
            "resolved": int(c["resolved"]),
            "mean_plddt": plddt,
            "has_hit": int(hit is not None),
            "placed_share": models["placed_share"],
        }
        row.update(sysm.score_models(models, true))
        row.update({"identity": float("nan"), "qcov": float("nan"), "evalue": float("nan")})
        if hit:
            row.update(
                {
                    "identity": hit["fident"],
                    "qcov": hit["qcov"],
                    "evalue": hit["evalue"],
                    "x": sysm.router_features(plddt, hit, int(c["length"]), models["placed_share"]).tolist(),
                }
            )
        rows.append(row)
    return rows


def finish_rows(rows: list[dict], router: ft.Router) -> None:
    for r in rows:
        r["d"] = r["tm_full_completed"] - r["tm_full_engine"]
        if r["has_hit"]:
            r["router_pred"] = float(router.predict(np.array(r["x"])[None])[0])
            r["routed"] = int(r["router_pred"] > 0.0)
        else:
            r["router_pred"], r["routed"] = 0.0, 0
        for metric in ("tm_full", "tm_res", "lddt"):
            r[f"{metric}_system"] = r[f"{metric}_completed"] if r["routed"] else r[f"{metric}_engine"]
            r[f"{metric}_oracle"] = max(r[f"{metric}_completed"], r[f"{metric}_engine"])


def ece(pred: np.ndarray, obs: np.ndarray, bins: int = 10) -> float:
    order = np.argsort(pred)
    parts = np.array_split(order, bins)
    return float(sum(len(p) * abs(pred[p].mean() - obs[p].mean()) for p in parts if len(p)) / len(pred))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_coords = np.load(data / "coords_train.npz")
    val, test = per_chain(data, "val", train_coords), per_chain(data, "test", train_coords)

    # fit on validation only: router on the chains with a hit, calibration on all chains
    fit = [r for r in val if r["has_hit"]]
    x = np.array([r["x"] for r in fit])
    d = np.array([r["tm_full_completed"] - r["tm_full_engine"] for r in fit])
    router = ft.Router.fit(x, d)
    plddt_v = np.array([r["mean_plddt"] for r in val])
    tm_v = np.array([r["tm_full_engine"] for r in val])
    knots, values = ft.isotonic_fit(plddt_v, tm_v)
    for rows in (val, test):
        finish_rows(rows, router)
    ids_hash = hashlib.sha256(",".join(r["chain_id"] for r in val).encode()).hexdigest()[:16]
    (out / "router.json").write_text(
        json.dumps(
            {
                "features": list(ft.FEATURES),
                "coef": router.coef.tolist(),
                "intercept": router.intercept,
                "dropped": list(router.dropped),
                "n_fit_chains": len(fit),
                "validation_list_sha256_16": ids_hash,
                "ties_on_test": int(sum(1 for r in test if r["has_hit"] and r["router_pred"] == 0.0)),
            },
            indent=1,
        )
        + "\n"
    )
    cal_test = ft.isotonic_predict(knots, values, [r["mean_plddt"] for r in test])
    obs_test = np.array([r["tm_full_engine"] for r in test])
    rho = spearmanr([r["mean_plddt"] for r in test], obs_test)
    (out / "calibration.json").write_text(
        json.dumps(
            {
                "knots": knots.tolist(),
                "values": values.tolist(),
                "n_validation": len(val),
                "n_test": len(test),
                "spearman_test": float(rho.statistic),
                "ece_test_calibrated": ece(cal_test, obs_test),
                "ece_test_raw_plddt_over_100": ece(
                    np.array([r["mean_plddt"] for r in test]) / 100.0, obs_test
                ),
            },
            indent=1,
        )
        + "\n"
    )

    keys = [k for k in test[0] if k != "x"]
    for name, rows in (("val", val), ("test", test)):
        with open(out / f"per_chain_{name}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(keys)
            for r in rows:
                writer.writerow([f"{r[k]:.5g}" if isinstance(r[k], float) else r[k] for k in keys])

    # summaries by stratum (unit = 30% cluster; the stratum of a unit is that of its most related member)
    def subset(rows, name):
        if name == "all":
            return rows
        if name == "with_hit":
            return [r for r in rows if r["has_hit"]]
        return [r for r in rows if r["unit_stratum"] == name]

    summary = []
    for split, rows in (("val", val), ("test", test)):
        for name in ("all", "with_hit", *fs.STRATA):
            sub = subset(rows, name)
            if len(sub) < 2:
                continue
            units = [r["c30"] for r in sub]
            for model in MODELS:
                for metric in ("tm_full", "tm_res", "lddt"):
                    s = stats.summary_row([r[f"{metric}_{model}"] for r in sub], units)
                    summary.append(
                        {
                            "split": split,
                            "subset": name,
                            "model": model,
                            "metric": metric,
                            "n_chains": len(sub),
                            **s,
                        }
                    )
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(
            {k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in row.items()} for row in summary
        )

    # registered tests on the test chains: U1 system - engine, U2 system - template-only (one Holm family per subset)
    tests = []
    for name in ("all", "with_hit"):
        sub = subset(test, name)
        units = [r["c30"] for r in sub]
        ids = [r["chain_id"] for r in sub]
        rowset = []
        for label, a, b in (
            ("U1 system - engine", "system", "engine"),
            ("U2 system - template-only", "system", "template"),
        ):
            res = stats.paired_difference(
                [r[f"tm_full_{a}"] for r in sub],
                [r[f"tm_full_{b}"] for r in sub],
                units,
                ids_a=ids,
                ids_b=ids,
            )
            rowset.append((label, res))
        adj = stats.holm([res.p for _, res in rowset])
        for (label, res), p_adj in zip(rowset, adj, strict=True):
            tests.append(
                {
                    "subset": name,
                    "test": label,
                    "n_chains": res.n_pairs,
                    "n_units": res.n_units,
                    "mean_a": res.mean_a,
                    "mean_b": res.mean_b,
                    "diff": res.diff,
                    "ci_low": res.ci_low,
                    "ci_high": res.ci_high,
                    "p": res.p,
                    "p_holm": float(p_adj),
                    "p_method": res.p_method,
                }
            )
    with open(out / "tests.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tests[0]))
        writer.writeheader()
        writer.writerows(
            {k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in row.items()} for row in tests
        )

    # routing by stratum and agreement with the sign of the true d (descriptive)
    with open(out / "routing.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "split",
                "stratum",
                "n_chains",
                "n_with_hit",
                "routed_share_of_hits",
                "agree_with_sign_of_d",
                "mean_gain_if_routed",
            ]
        )
        for split, rows in (("val", val), ("test", test)):
            for name in fs.STRATA:
                sub = [r for r in rows if r["stratum"] == name]
                hit_rows = [r for r in sub if r["has_hit"]]
                if hit_rows:
                    routed = np.mean([r["routed"] for r in hit_rows])
                    agree = np.mean([(r["router_pred"] > 0) == (r["d"] > 0) for r in hit_rows])
                    gain = np.mean([r["tm_full_system"] - r["tm_full_engine"] for r in hit_rows])
                    writer.writerow(
                        [split, name, len(sub), len(hit_rows), f"{routed:.4f}", f"{agree:.4f}", f"{gain:.5f}"]
                    )
                else:
                    writer.writerow([split, name, len(sub), 0, "", "", ""])
    print(
        f"validation {len(val)} chains ({len(fit)} with a hit, router fitted on those), test {len(test)} chains; tables in {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
