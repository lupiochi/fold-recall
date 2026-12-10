"""Build, or check, the precomputed cache behind the protein-evidence tools (src/foldrecall/tools.py).

    build_tool_cache.py [--out NAME] [--device cuda] [--limit N]    build on one GPU
    build_tool_cache.py --check [--out NAME] [--limit N]            check a built cache (CPU, separate run)

Reads items_public.csv (seq only) and, from items_private.csv, only domain and unit columns to keep the benchmark
out of the calibration set (no label is read). Writes $FOLDRECALL_RUNS/<out>/tool_cache.json; --limit is for smoke tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from foldrecall import baselines as bl
from foldrecall import data, tools

OUT_DEFAULT = "tools_cache"
ITEMS = "items_v3"
BASELINES = "baselines_v3"
TABLE = "Tsuboyama2023_Dataset2_Dataset3_20230416.csv"
N_REPEAT = 5  # sequences recomputed to check that a value is a function of the sequence only


def log(*parts: object) -> None:
    """Flushed prints: the build is followed from its log file."""
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def spread(n: int, k: int = N_REPEAT) -> list[int]:
    """Evenly spread indices, fixed by n alone."""
    return sorted({int(i) for i in np.linspace(0, n - 1, min(k, n))}) if n else []


def benchmark_sequences(runs: pathlib.Path, limit: int) -> list[str]:
    """Distinct sequences of the public item file, in file order; only the seq column is used."""
    pub = pd.read_csv(runs / ITEMS / "items_public.csv", usecols=["seq"], dtype=str)
    seqs = [tools.validate_sequence(s) for s in dict.fromkeys(pub["seq"])]
    return seqs[:limit] if limit else seqs


def private_domains_units(runs: pathlib.Path) -> tuple[set[str], set[str]]:
    """Benchmark domains and units (dev and test): the two columns the exclusion needs, nothing else."""
    priv = pd.read_csv(runs / ITEMS / "items_private.csv", usecols=["domain", "unit"], dtype=str)
    return set(priv["domain"]), set(priv["unit"])


def calibration_domains(data_dir: pathlib.Path, runs: pathlib.Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Eligible wild types outside the benchmark by domain and by unit, with counts for the record."""
    dom = data.domain_table(data.read_table(str(data_dir / TABLE)))
    ex_dom, ex_unit = private_domains_units(runs)
    cal = tools.select_calibration_domains(dom, ex_dom, ex_unit)
    elig = dom[dom["eligible"]]
    counts = {
        "eligible_wild_types": int(len(elig)),
        "benchmark_domains": len(ex_dom),
        "benchmark_units": len(ex_unit),
        "excluded_as_benchmark_domain": int(elig["domain"].isin(ex_dom).sum()),
        "excluded_by_unit_only": int((~elig["domain"].isin(ex_dom) & elig["unit"].isin(ex_unit)).sum()),
        "calibration_domains": int(len(cal)),
        "by_stratum": {k: int(v) for k, v in cal["stratum"].value_counts().sort_index().items()},
    }
    return cal, counts


def run_esm2(seqs: list[str], device: str) -> tuple[dict[str, tuple[float, list[float]]], dict[str, Any]]:
    import torch

    model, vocab, meta = bl.load_esm2(device)
    log(
        "ESM-2 loaded",
        meta["commit"],
        meta["dtype"],
        "missing",
        meta["missing_keys"],
        "unexpected",
        meta["unexpected_keys"],
    )
    t0 = time.time()
    out = {s: tools.esm2_values(model, vocab, s, device) for s in seqs}
    log(f"ESM-2 {len(out)} sequences in {time.time() - t0:.1f}s")
    diffs = []
    for i in spread(len(seqs)):
        mean, per = tools.esm2_values(model, vocab, seqs[i], device)
        diffs.append(max(abs(mean - out[seqs[i]][0]), *np.abs(np.subtract(per, out[seqs[i]][1]))))
    meta["determinism"] = {"n": len(diffs), "max_abs_diff": float(max(diffs)) if diffs else None}
    del model
    torch.cuda.empty_cache()
    return out, meta


def run_esmfold(
    seqs: list[str], device: str, cache_dir: str
) -> tuple[dict[str, tuple[float, list[float], float]], dict[str, Any]]:
    import torch

    model, tok, meta = bl.load_esmfold(device, cache_dir)
    log(
        "ESMFold loaded",
        meta["commit"],
        meta["dtypes"],
        "missing",
        meta["missing_keys"],
        "unexpected",
        meta["unexpected_keys"],
    )
    t0 = time.time()
    out = {}
    for n, s in enumerate(seqs):
        out[s] = tools.esmfold_values(model, tok, s, device)
        if n % 100 == 0:
            log(f"ESMFold {n}/{len(seqs)} sequences, {time.time() - t0:.0f}s")
    log(f"ESMFold {len(out)} sequences in {time.time() - t0:.1f}s")
    diffs = []
    for i in spread(len(seqs)):
        mean, per, _ = tools.esmfold_values(model, tok, seqs[i], device)
        diffs.append(max(abs(mean - out[seqs[i]][0]), *np.abs(np.subtract(per, out[seqs[i]][1]))))
    meta["determinism_raw_scale"] = {"n": len(diffs), "max_abs_diff": float(max(diffs)) if diffs else None}
    del model
    torch.cuda.empty_cache()
    return out, meta


def build(args: argparse.Namespace, runs: pathlib.Path, out_dir: pathlib.Path) -> None:
    import torch
    import transformers

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False  # as run_baselines.py: fp32 means fp32
    torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("no GPU visible")
    t0 = time.time()
    data_dir = pathlib.Path(os.environ["FOLDRECALL_DATA"])

    bench = benchmark_sequences(runs, args.limit)
    cal, counts = calibration_domains(data_dir, runs)
    if args.limit:
        cal = cal.iloc[: args.limit]
    wt_seqs = list(cal["seq"])
    shuffles = tools.calibration_shuffles(wt_seqs, tools.CALIBRATION_SEED)
    cal_keys = {
        "folded_domains": [tools.cache_key(s) for s in wt_seqs],
        "shuffled": [tools.cache_key(s) for s in shuffles],
    }
    overlap = set(map(tools.cache_key, bench)) & (set(cal_keys["folded_domains"]) | set(cal_keys["shuffled"]))
    if overlap:
        raise SystemExit(f"{len(overlap)} calibration sequences are also benchmark sequences")
    seqs = list(dict.fromkeys([*bench, *wt_seqs, *shuffles]))
    log(
        f"{len(bench)} benchmark sequences, {len(wt_seqs)} calibration domains (+ as many shuffles), "
        f"{len(seqs)} distinct sequences; lengths {min(map(len, seqs))}-{max(map(len, seqs))}"
    )
    log("calibration selection:", json.dumps(counts))

    esm2, esm2_meta = run_esm2(seqs, args.device)
    fold, fold_meta = run_esmfold(seqs, args.device, os.environ["FOLDRECALL_ESMFOLD_CACHE"])
    raw_max = max(v[2] for v in fold.values())
    factor = bl.plddt_factor(raw_max)
    entries = {tools.cache_key(s): tools.make_entry(s, esm2[s], fold[s], factor) for s in seqs}
    info = {
        "esm2": {"name": bl.ESM2_NAME, "commit": esm2_meta["commit"], "dtype": esm2_meta["dtype"]},
        "esmfold": {"name": bl.ESMFOLD_NAME, "commit": fold_meta["commit"]},
        "plddt_factor": factor,
        "plddt_scale": "0-100",
        "logprobs": "natural log, softmax over the full vocabulary, one masked position per forward "
        "(baselines.masked_logprobs); value of the residue present",
        "plddt": "per residue: mean over the residue's existing atoms (atom37); mean_plddt: mean over all "
        "existing atoms (baselines.mean_plddt)",
    }
    doc = tools.make_cache_document(entries, cal_keys, info)  # checked by the loader before writing

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "tool_cache.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False))
    os.replace(tmp, path)
    cal_out = doc["calibration"]
    log("calibration:", json.dumps(cal_out))

    src = pathlib.Path(tools.__file__).parent
    meta = {
        "created": time.strftime("%F %T %z"),
        "host": platform.node(),
        "argv": sys.argv[1:],
        "cache_file": path.name,
        "cache_sha256": sha256_file(path),
        "cache_bytes": path.stat().st_size,
        "n_entries": len(entries),
        "n_benchmark_sequences": len(bench),
        "n_calibration": {g: len(k) for g, k in cal_keys.items()},
        "calibration": cal_out,
        "calibration_seed": tools.CALIBRATION_SEED,
        "calibration_selection": counts,
        "calibration_domains": list(cal["domain"]),
        "limit": args.limit,
        "inputs": {
            "items_public": {
                "file": f"{ITEMS}/items_public.csv",
                "columns_read": ["seq"],
                "sha256": sha256_file(runs / ITEMS / "items_public.csv"),
            },
            "items_private": {
                "file": f"{ITEMS}/items_private.csv",
                "columns_read": ["domain", "unit"],
                "use": "exclusion from the calibration set only",
                "sha256": sha256_file(runs / ITEMS / "items_private.csv"),
            },
            "table": {"file": TABLE, "sha256": sha256_file(data_dir / TABLE)},
        },
        "models": {"esm2": esm2_meta, "esmfold": fold_meta},
        "plddt_raw_scale": {"largest_per_atom_value": raw_max, "multiplied_by": factor},
        "precision": {"allow_tf32": False, "autocast": False},
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "code_sha256": {f: sha256_file(src / f) for f in ("tools.py", "baselines.py", "data.py")}
        | {"build_tool_cache.py": sha256_file(pathlib.Path(__file__))},
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "tool_cache_meta.json").write_text(json.dumps(meta, indent=1))
    log("wrote", path, f"({meta['cache_bytes']} bytes, sha256 {meta['cache_sha256'][:16]}...)")


def check(args: argparse.Namespace, runs: pathlib.Path, out_dir: pathlib.Path) -> None:
    """Independent read of a built cache: integrity, coverage, agreement with baselines.csv, and that no
    benchmark domain or unit reached the calibration set. Exits non-zero on any failure."""
    failures: list[str] = []

    def verdict(name: str, ok: bool, detail: str) -> None:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
        if not ok:
            failures.append(name)

    path = out_dir / "tool_cache.json"
    meta = json.loads((out_dir / "tool_cache_meta.json").read_text())
    digest = sha256_file(path)
    verdict("sha256", digest == meta["cache_sha256"], digest)
    cache = tools.ToolCache.load(path)  # structure, keys, lengths, calibration recomputed from its keys
    verdict(
        "loader",
        True,
        f"{len(cache.entries)} entries, calibration sizes "
        f"{ {g: len(k) for g, k in cache.calibration_set.items()} }",
    )

    bench = benchmark_sequences(runs, args.limit)
    bench_keys = {tools.cache_key(s) for s in bench}
    missing = bench_keys - set(cache.entries)
    verdict("coverage", not missing, f"{len(bench) - len(missing)}/{len(bench)} benchmark sequences cached")

    # agreement with the reference scores, item by item, for every cached public-file sequence
    pub = pd.read_csv(runs / ITEMS / "items_public.csv", usecols=["item_id", "seq"], dtype=str)
    ref = pd.read_csv(runs / BASELINES / "baselines.csv", usecols=["item_id", "esm2_pll", "esmfold_plddt"])
    both = pub.merge(ref, on="item_id", validate="one_to_one")
    both = both[both["seq"].map(tools.cache_key).isin(cache.entries)]
    ent = [cache.entries[tools.cache_key(s)] for s in both["seq"]]
    d_pll = np.abs(np.array([e["mean_pll"] for e in ent]) - both["esm2_pll"].to_numpy())
    d_per = np.abs(np.array([np.mean(e["logprobs"]) for e in ent]) - both["esm2_pll"].to_numpy())
    d_fold = np.abs(np.array([e["mean_plddt"] for e in ent]) - both["esmfold_plddt"].to_numpy())
    verdict(
        "mean_pll vs baselines.esm2_pll",
        len(ent) > 0 and d_pll.max() <= 1e-6,
        f"n={len(ent)} max|diff|={d_pll.max():.3g} exactly equal {int((d_pll == 0).sum())}",
    )
    verdict(
        "mean of per-residue logprobs vs baselines.esm2_pll",
        len(ent) > 0 and d_per.max() <= 1e-6,
        f"max|diff|={d_per.max():.3g}",
    )
    verdict(
        "mean_plddt vs baselines.esmfold_plddt",
        len(ent) > 0 and d_fold.max() <= 1e-3,
        f"n={len(ent)} max|diff|={d_fold.max():.3g} exactly equal {int((d_fold == 0).sum())}",
    )

    # no benchmark domain or unit in the calibration set, recomputed from the table, not taken from meta
    data_dir = pathlib.Path(os.environ["FOLDRECALL_DATA"])
    dom = data.domain_table(data.read_table(str(data_dir / TABLE))).set_index("domain")
    ex_dom, ex_unit = private_domains_units(runs)
    names = meta["calibration_domains"]
    known = [d for d in names if d in dom.index]
    verdict(
        "calibration domains exist and are eligible",
        len(known) == len(names) and bool(dom.loc[known, "eligible"].all()),
        f"{len(known)}/{len(names)}",
    )
    verdict(
        "no benchmark domain in calibration",
        not set(names) & ex_dom,
        f"{len(set(names) & ex_dom)} of {len(names)} (benchmark has {len(ex_dom)} domains)",
    )
    units = set(dom.loc[known, "unit"])
    verdict(
        "no benchmark unit in calibration",
        not units & ex_unit,
        f"{len(units & ex_unit)} shared units (calibration {len(units)}, benchmark {len(ex_unit)})",
    )
    wt_keys = [tools.cache_key(dom.loc[d, "seq"]) for d in known]
    verdict(
        "calibration wild types are those domains",
        wt_keys == cache.calibration_set["folded_domains"],
        f"{len(wt_keys)} keys",
    )
    shuffles = tools.calibration_shuffles([dom.loc[d, "seq"] for d in known], meta["calibration_seed"])
    verdict(
        "calibration shuffles reproduce from the seed",
        [tools.cache_key(s) for s in shuffles] == cache.calibration_set["shuffled"],
        f"{len(shuffles)}",
    )
    cal_keys = set(cache.calibration_set["folded_domains"]) | set(cache.calibration_set["shuffled"])
    verdict(
        "calibration and benchmark sequences disjoint",
        not cal_keys & bench_keys,
        f"{len(cal_keys & bench_keys)} shared",
    )
    bench_seqs = set(bench)
    verdict(
        "no calibration domain sequence in the benchmark",
        not set(dom.loc[known, "seq"]) & bench_seqs,
        "checked on the sequence text",
    )

    print("calibration:", json.dumps(cache.calibration), flush=True)
    tools.configure(path)
    one = bench[0]
    p, f = tools.plm_profile(one), tools.fold_confidence(one)
    verdict(
        "tools answer from this cache",
        p == tools.plm_profile(one) and f == tools.fold_confidence(one),
        json.dumps({"plm_profile": p, "fold_confidence": f}),
    )
    if failures:
        raise SystemExit(f"{len(failures)} check(s) failed: {failures}")
    print("all checks passed", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT, help="folder under $FOLDRECALL_RUNS")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N sequences and domains")
    ap.add_argument("--check", action="store_true", help="check an existing cache instead of building")
    args = ap.parse_args()
    if args.limit and args.out == OUT_DEFAULT:
        raise SystemExit("a --limit run must not write into the real output folder: pass --out")
    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    out_dir = runs / args.out
    if args.check:
        check(args, runs, out_dir)
    else:
        build(args, runs, out_dir)


if __name__ == "__main__":
    main()
