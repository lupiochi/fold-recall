"""A4 (exploratory, not registered): how small a protein language model already beats the Claude models?

  analyze_a4_esm2_sizes.py score --items items_v3 --baselines baselines_v3 --out <csv> [--models a,b,...]
      (GPU; one row per (item, model) in <csv>, plus <csv>.meta.json)
  analyze_a4_esm2_sizes.py report <scores.csv> <a1_pair_scores.csv> --items items_v3 --out-prefix <prefix>
      (CPU; writes <prefix>_accuracy.csv)

Score = variant-only pseudo-log-likelihood of ESM-2 (1 if PLL(tolerated) > PLL(broken), 0.5 on a tie); the
650M score must reproduce baselines.csv or the run stops. `report`: paired differences to two Claude
references, unit-bootstrap 95% intervals (10,000, seed 0), sign-flip p, Holm over all 10 tests."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np
import pandas as pd

SIZES = {  # repository -> nominal parameter count (the name used in the ESM-2 paper)
    "facebook/esm2_t6_8M_UR50D": 8e6,
    "facebook/esm2_t12_35M_UR50D": 35e6,
    "facebook/esm2_t30_150M_UR50D": 150e6,
    "facebook/esm2_t33_650M_UR50D": 650e6,
    "facebook/esm2_t36_3B_UR50D": 3e9,
}
REFERENCE_650M = "facebook/esm2_t33_650M_UR50D"
REPRO_TOL = 1e-5  # largest allowed |PLL difference| to baselines.csv for the 650M re-run


def label(repo: str) -> str:
    """ "facebook/esm2_t6_8M_UR50D" -> "8M"."""
    return repo.split("_")[2]


def test_pair_items(items: pd.DataFrame) -> pd.DataFrame:
    """The 400 variant items of the 200 test pairs (broken and tolerated, split test)."""
    return items[(items["split"] == "test") & items["kind"].isin(["broken", "tolerated"])].reset_index(
        drop=True
    )


def check_reproduction(new: pd.Series, reference: pd.Series, tol: float = REPRO_TOL) -> float:
    """Largest absolute difference between a re-run and the registered scores on the same item ids; raises if a
    score is missing or the difference exceeds tol (the code path would not be the registered one)."""
    ref = reference.reindex(new.index)
    if ref.isna().any() or new.isna().any():
        raise ValueError("re-run and reference do not cover the same items")
    worst = float((new - ref).abs().max())
    if worst > tol:
        raise ValueError(f"650M re-run differs from baselines.csv by {worst:.2e} > {tol:.0e}")
    return worst


def load_named(repo: str, device: str):
    """`foldrecall.baselines.load_esm2` with the checkpoint name as an argument (same dtype, eval mode, checks)."""
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM

    from foldrecall import baselines as bl

    tok = AutoTokenizer.from_pretrained(repo)
    model, info = EsmForMaskedLM.from_pretrained(repo, torch_dtype=torch.float32, output_loading_info=True)
    model = model.eval().to(device)
    vocab = bl.Vocab(dict(tok.get_vocab()), tok.cls_token_id, tok.eos_token_id, tok.mask_token_id)
    if tok(bl.AA)["input_ids"] != vocab.encode(bl.AA).tolist():
        raise RuntimeError("manual encoding disagrees with the checkpoint tokenizer")
    meta = {
        "name": repo,
        "commit": getattr(model.config, "_commit_hash", None),
        "dtype": str(next(model.parameters()).dtype),
        "training_mode": model.training,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "missing_keys": sorted(info["missing_keys"]),
        "unexpected_keys": sorted(info["unexpected_keys"]),
    }
    return model, vocab, meta


def score(args) -> None:
    import torch

    from foldrecall import baselines as bl

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False  # as run_baselines.py: fp32 means fp32
    torch.backends.cudnn.allow_tf32 = False
    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    items = pd.read_csv(
        runs / args.items / "items_private.csv",
        keep_default_na=False,
        na_values=[""],
        dtype={"mutation": str},
    )
    sub = test_pair_items(items)
    base = pd.read_csv(runs / args.baselines / "baselines.csv").set_index("item_id")["esm2_pll"]
    models = args.models.split(",") if args.models else list(SIZES)
    if REFERENCE_650M not in models:
        raise SystemExit("the 650M reference must be part of every run (it validates the code path)")
    models = [REFERENCE_650M] + [m for m in models if m != REFERENCE_650M]
    rows, metas = [], []
    for repo in models:
        t0 = time.time()
        model, vocab, meta = load_named(repo, args.device)
        print(
            time.strftime("%H:%M:%S"),
            repo,
            meta["commit"],
            meta["dtype"],
            meta["n_parameters"],
            "missing",
            meta["missing_keys"],
            flush=True,
        )
        cache = {
            s: bl.pll(bl.masked_logprobs(model, vocab, s, args.device), vocab, s)
            for s in dict.fromkeys(sub["seq"])
        }
        again = [
            abs(bl.pll(bl.masked_logprobs(model, vocab, s, args.device), vocab, s) - cache[s])
            for s in list(cache)[:: max(1, len(cache) // 5)]
        ]
        meta.update(
            {
                "seconds": round(time.time() - t0, 1),
                "n_sequences": len(cache),
                "repeat_max_abs_diff": float(max(again)),
                "repeat_n": len(again),
            }
        )
        pll = pd.Series([cache[s] for s in sub["seq"]], index=sub["item_id"])
        if repo == REFERENCE_650M:
            meta["reproduces_baselines_max_abs_diff"] = check_reproduction(pll, base)
        print(
            time.strftime("%H:%M:%S"),
            json.dumps({k: meta[k] for k in ("seconds", "repeat_max_abs_diff")}),
            flush=True,
        )
        rows.append(
            pd.DataFrame(
                {
                    "item_id": pll.index,
                    "model": repo,
                    "size": label(repo),
                    "n_params_nominal": SIZES.get(repo, np.nan),
                    "pll": pll.to_numpy(),
                }
            )
        )
        metas.append(meta)
        del model
        torch.cuda.empty_cache()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(out, index=False)
    import transformers

    json.dump(
        {
            "created": time.strftime("%F %T %z"),
            "items": args.items,
            "n_items": len(sub),
            "models": metas,
            "settings": {
                "dtype": "float32",
                "allow_tf32": False,
                "autocast": False,
                "batch_size": 128,
                "torch_threads": 4,
            },
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            },
        },
        open(f"{out}.meta.json", "w"),
        indent=1,
    )
    print("wrote", out, flush=True)


def report(args) -> None:
    from foldrecall import analysis, stats

    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    items = pd.read_csv(runs / args.items / "items_private.csv")
    pairs = analysis.pair_table(items[items["split"] == "test"]).reset_index(drop=True)
    sc = pd.read_csv(args.scores)
    a1 = pd.read_csv(args.a1_pair_scores)
    if list(a1["pair_id"]) != list(pairs["pair_id"]):
        raise SystemExit("A1 pair scores are not on the same pairs in the same order")
    units = pairs["unit"].to_numpy()
    configs = [c[len("score_") :] for c in a1.columns if c.startswith("score_")]
    mean_of = {c: stats.unit_means(a1[f"score_{c}"], units)[1] for c in configs}
    singles = [c for c in configs if c.endswith("_M") or c.endswith("_L")]
    singles = [c for c in singles if not c.startswith("all")]
    refs = {"best_single": max(singles, key=mean_of.get), "best_overall": max(configs, key=mean_of.get)}
    rows = []
    for repo, g in sc.groupby("model", sort=False):
        s = analysis.score_pairs(pairs, g.set_index("item_id")["pll"])
        base_row = analysis.accuracy_row(pairs, s)
        base_row.update({"model": repo, "size": label(repo), "n_params_nominal": SIZES.get(repo, np.nan)})
        for kind, ref in refs.items():
            d = stats.paired_difference(
                s, a1[f"score_{ref}"].to_numpy(), units, ids_a=pairs["pair_id"], ids_b=pairs["pair_id"]
            )
            rows.append(
                {
                    **base_row,
                    "reference": kind,
                    "reference_llm": ref,
                    "reference_acc": d.mean_b,
                    "diff_vs_reference": d.diff,
                    "diff_ci_low": d.ci_low,
                    "diff_ci_high": d.ci_high,
                    "diff_p": d.p,
                }
            )
    acc = pd.DataFrame(rows).sort_values(["reference", "n_params_nominal"]).reset_index(drop=True)
    acc["diff_p_holm"] = stats.holm(acc["diff_p"].to_numpy())
    cols = [
        "size",
        "n_params_nominal",
        "n_pairs",
        "n_units",
        "mean",
        "ci_low",
        "ci_high",
        "ties",
        "p_vs_chance",
        "reference",
        "reference_llm",
        "reference_acc",
        "diff_vs_reference",
        "diff_ci_low",
        "diff_ci_high",
        "diff_p",
        "diff_p_holm",
    ]
    pd.set_option("display.width", 250)
    print("A4 (EXPLORATORY): ESM-2 pseudo-likelihood pair accuracy by model size, 200 test pairs")
    print(acc[cols].round(4).to_string(index=False))
    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    acc[cols + ["unit_q1", "unit_median", "unit_q3"]].to_csv(f"{out}_accuracy.csv", index=False)
    print("wrote", f"{out}_accuracy.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="mode", required=True)
    s = sp.add_parser("score")
    s.add_argument("--items", default="items_v3")
    s.add_argument("--baselines", default="baselines_v3")
    s.add_argument("--models", default="")
    s.add_argument("--device", default="cuda")
    s.add_argument("--out", required=True)
    r = sp.add_parser("report")
    r.add_argument("scores")
    r.add_argument("a1_pair_scores")
    r.add_argument("--items", default="items_v3")
    r.add_argument("--out-prefix", required=True)
    args = ap.parse_args()
    if args.mode == "score":
        score(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
