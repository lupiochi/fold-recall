"""Compute every non-LLM reference score for every item, then run the pairing sanity checks.

Usage: run_baselines.py [--items NAME] [--out NAME] [--limit N] [--device cuda] [--no-esmfold]
Reads $FOLDRECALL_RUNS/<items>/items_private.csv (default items_v3), writes <out>/baselines.csv
(wild-type-informed methods are NaN on wt and shuffled rows), baselines_meta.json and baselines_sanity.csv.
--limit is for smoke tests only: give it a different --out.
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

OUT_DEFAULT = "baselines_v3"
N_REPEAT = 10  # items scored twice to check that a score is a function of the sequence only


def log(*parts: object) -> None:
    """Flushed prints: the run is read from a log file while it is still going."""
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repeat_rows(n: int) -> list[int]:
    """Evenly spread row numbers, fixed by the table size alone."""
    return sorted({int(i) for i in np.linspace(0, n - 1, min(N_REPEAT, n))})


def run_esm2(items: pd.DataFrame, wt_of: dict[str, str], device: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """esm2_pll for every row and esm2_llr_wt for mutated rows, from one set of masked passes."""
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
    cache: dict[str, np.ndarray] = {}
    t0 = time.time()
    for seq in dict.fromkeys(items["seq"]):
        cache[seq] = bl.masked_logprobs(model, vocab, seq, device)
    log(f"ESM-2 masked passes for {len(cache)} sequences in {time.time() - t0:.1f}s")
    out = pd.DataFrame({"item_id": items["item_id"].to_numpy()})
    out["esm2_pll"] = [bl.pll(cache[s], vocab, s) for s in items["seq"]]
    out["esm2_llr_wt"] = [
        bl.llr(cache[wt_of[d]], vocab, wt_of[d], bl.parse_mutation(m)) if k in bl.PAIR_KINDS else np.nan
        for d, k, m in zip(items["domain"], items["kind"], items["mutation"], strict=True)
    ]

    # Determinism: a fresh forward pass on the same sequence must give the same numbers.
    diffs_pll, diffs_llr = [], []
    for i in repeat_rows(len(items)):
        r = items.iloc[i]
        again = bl.masked_logprobs(model, vocab, r["seq"], device)
        diffs_pll.append(abs(bl.pll(again, vocab, r["seq"]) - out["esm2_pll"].iloc[i]))
        if r["kind"] in bl.PAIR_KINDS:
            wt = wt_of[r["domain"]]
            again_wt = bl.masked_logprobs(model, vocab, wt, device)
            value = bl.llr(again_wt, vocab, wt, bl.parse_mutation(r["mutation"]))
            diffs_llr.append(abs(value - out["esm2_llr_wt"].iloc[i]))
    meta["determinism"] = {
        "esm2_pll": {"n": len(diffs_pll), "max_abs_diff": float(max(diffs_pll))},
        "esm2_llr_wt": {"n": len(diffs_llr), "max_abs_diff": float(max(diffs_llr)) if diffs_llr else None},
    }
    del model
    torch.cuda.empty_cache()
    return out, meta


def run_esmfold(items: pd.DataFrame, device: str, cache_dir: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """esmfold_plddt for every row, on 0-100 whatever scale the implementation returns."""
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
    cache: dict[str, tuple[float, float]] = {}
    t0 = time.time()
    for n, seq in enumerate(dict.fromkeys(items["seq"])):
        cache[seq] = bl.esmfold_plddt_raw(model, tok, seq, device)
        if n % 50 == 0:
            log(f"ESMFold {n} sequences, {time.time() - t0:.0f}s")
    log(f"ESMFold {len(cache)} sequences in {time.time() - t0:.1f}s")
    raw_max = max(v[1] for v in cache.values())
    factor = bl.plddt_factor(raw_max)
    out = pd.DataFrame({"item_id": items["item_id"].to_numpy()})
    out["esmfold_plddt"] = [cache[s][0] * factor for s in items["seq"]]
    diffs = []
    for i in repeat_rows(len(items)):
        again = bl.esmfold_plddt_raw(model, tok, items["seq"].iloc[i], device)[0] * factor
        diffs.append(abs(again - out["esmfold_plddt"].iloc[i]))
    meta["raw_scale"] = {
        "largest_per_atom_value": raw_max,
        "returned_scale": "0-1" if factor == 100.0 else "0-100",
        "multiplied_by": factor,
        "reported_scale": "0-100",
    }
    meta["determinism"] = {"esmfold_plddt": {"n": len(diffs), "max_abs_diff": float(max(diffs))}}
    del model
    torch.cuda.empty_cache()
    return out, meta


def controls(items: pd.DataFrame, scores: pd.DataFrame, method: str) -> dict[str, float]:
    """Wild type against its own shuffle, per domain: the shuffle should look worse to a working model."""
    s = items[["item_id", "domain", "kind"]].merge(scores[["item_id", method]], on="item_id")
    wide = s[s["kind"].isin(["wt", "shuffled"])].pivot(index="domain", columns="kind", values=method)
    return {
        "n_domains": int(len(wide)),
        "mean_wt": float(wide["wt"].mean()),
        "mean_shuffled": float(wide["shuffled"].mean()),
        "frac_wt_higher": float((wide["wt"] > wide["shuffled"]).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="keep the first N domains (smoke test)")
    ap.add_argument("--items", default="items_v3", help="folder under $FOLDRECALL_RUNS with the item list")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-esmfold", action="store_true")
    args = ap.parse_args()
    if args.limit and args.out == OUT_DEFAULT:
        raise SystemExit("a --limit run must not write into the real output folder: pass --out")

    import torch
    import transformers

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False  # fp32 means fp32
    torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("no GPU visible")

    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    src = runs / args.items / "items_private.csv"
    out = runs / args.out
    out.mkdir(parents=True, exist_ok=True)
    items = pd.read_csv(src, keep_default_na=False, na_values=[""], dtype={"mutation": str})
    items["mutation"] = items["mutation"].fillna("")
    if args.limit:
        items = items[items["domain"].isin(list(dict.fromkeys(items["domain"]))[: args.limit])]
    items = items.reset_index(drop=True)
    bl.check_items(items)
    wt_of = bl.wild_types(items)
    log(f"{len(items)} items, {len(wt_of)} domains", items["kind"].value_counts().to_dict())

    t0 = time.time()
    scores = bl.cheap_scores(items)
    again = bl.cheap_scores(items.iloc[repeat_rows(len(items))])
    same = scores.set_index("item_id").loc[again["item_id"]].reset_index()
    cheap_identical = bool(same.equals(again))
    esm2, esm2_meta = run_esm2(items, wt_of, args.device)
    scores = scores.merge(esm2, on="item_id", validate="one_to_one")
    fold_meta: dict[str, Any] = {"skipped": True}
    if args.no_esmfold:
        scores["esmfold_plddt"] = np.nan
    else:
        fold, fold_meta = run_esmfold(items, args.device, os.environ["FOLDRECALL_ESMFOLD_CACHE"])
        scores = scores.merge(fold, on="item_id", validate="one_to_one")
    scores = scores[["item_id", *bl.METHODS]]
    if list(scores["item_id"]) != list(items["item_id"]):
        raise RuntimeError("row order changed")
    paired = items["kind"].isin(bl.PAIR_KINDS).to_numpy()
    for m in bl.WT_INFORMED:  # the table's contract, checked rather than assumed
        if scores.loc[~paired, m].notna().any() or scores.loc[paired, m].isna().any():
            raise RuntimeError(f"{m}: NaN pattern is wrong")
    scores.to_csv(out / "baselines.csv", index=False)

    # Sanity checks (pipeline checks, not results).
    methods_ok = [m for m in bl.METHODS if not scores[m].isna().all()]
    table = bl.sanity_table(items, scores, methods_ok)
    table.to_csv(out / "baselines_sanity.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    ident = bl.pair_outcomes(items, scores.set_index("item_id")["mut_identity"])["outcome"]
    ident_ok = bool((ident == 0.5).all())
    ctrl = {
        m: controls(items, scores, m)
        for m in ("esm2_pll", "esmfold_plddt", "hydrophobic_moment")
        if m in methods_ok
    }
    log("mut_identity ties on every pair:", ident_ok)
    log("wild type vs shuffle:", json.dumps(ctrl))
    log(
        "determinism:",
        json.dumps(
            {
                "cheap_identical": cheap_identical,
                **esm2_meta["determinism"],
                **fold_meta.get("determinism", {}),
            }
        ),
    )
    test_all = table[(table["split"] == "test") & (table["stratum"] == "all")].set_index("method")["accuracy"]
    for m in ("esm2_llr_wt", "wt_hydrophobic"):
        if m in test_all.index and not test_all[m] > 0.5:
            log(
                f"WARNING WARNING: {m} is NOT above chance on test ({test_all[m]:.3f}): "
                "the pairing or the labels may be broken"
            )

    meta = {
        "created": time.strftime("%F %T %z"),
        "host": platform.node(),
        "argv": sys.argv[1:],
        "items_file": str(src),
        "items_sha256": sha256(src),
        "n_items": int(len(items)),
        "n_domains": len(wt_of),
        "limit_domains": args.limit,
        "groups": {"variant_only": list(bl.VARIANT_ONLY), "wt_informed": list(bl.WT_INFORMED)},
        "orientation": "higher = more likely folded / tolerated",
        "label_use": "none: nothing is fitted or tuned on dg; dg is not read by any method",
        "hydrophobic_moment": {
            "scale": "Eisenberg 1984 consensus",
            "window": bl.MOMENT_WINDOW,
            "angles_deg": list(bl.MOMENT_ANGLES),
            "definition": "per angle: mean over sliding windows of "
            "|sum H e^{i n angle}| / window; score = larger of the two",
        },
        "blosum62": "Bio.Align.substitution_matrices.load('BLOSUM62')[wt, new]",
        "kd_delta": "Kyte-Doolittle(new) - Kyte-Doolittle(wt)",
        "wt_hydrophobic": "-Kyte-Doolittle(wt)",
        "mut_identity": "index of the new residue in 'ACDEFGHIKLMNPQRSTVWY'",
        "esm2": {
            **esm2_meta,
            "pll": "mean over residues of log p(true | that residue masked), one mask "
            "per forward, all L masked copies in one batch",
            "llr": "wild-type sequence with the mutated position masked: log p(new) - log p(wt)",
        },
        "esmfold": fold_meta,
        "cheap_scores_identical_on_repeat": cheap_identical,
        "mut_identity_ties_on_every_pair": ident_ok,
        "controls_wt_vs_shuffled": ctrl,
        "precision": {
            "esm2": esm2_meta["dtype"],
            "esmfold_by_module": fold_meta.get("dtypes"),
            "allow_tf32": False,
            "autocast": False,
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "biopython": __import__("Bio").__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "code_sha256": {
            "baselines.py": sha256(pathlib.Path(bl.__file__)),
            "run_baselines.py": sha256(pathlib.Path(__file__)),
        },
        "seconds": round(time.time() - t0, 1),
    }
    with open(out / "baselines_meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    log("wrote", out)
    if not ident_ok:
        raise SystemExit("mut_identity does not tie on every pair: the pairing is broken")


if __name__ == "__main__":
    main()
