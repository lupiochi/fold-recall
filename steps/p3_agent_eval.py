"""Part 3, agent arm D_agent: does an LLM choose ENGINE or TEMPLATE_COMPLETED better than the fitted router?

    python scripts/p3_agent_eval.py run   --data <p3 folder> --tables <p3_score output> --split test \\
        --backend local --model <local model folder> --variant REASON --out <folder>
    python scripts/p3_agent_eval.py score --data <p3 folder> --tables <p3_score output> --split test \\
        --out <folder>

`run` asks foldagent.FoldAgent about every chain with a counted template hit (the rest are ENGINE) and writes
decisions.csv; `score` compares it with the router, always-engine, always-template and the oracle, paired by
30% cluster. The router is fitted on validation only; `fit-validation` output is for smoke runs, never a
result. """

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from foldrecall import fold3_templates as ft  # noqa: E402
from foldrecall import foldagent as fa  # noqa: E402
from foldrecall import foldtool as ftool  # noqa: E402
from foldrecall import stats  # noqa: E402
from foldrecall.fold3_search import STRATA  # noqa: E402
from foldrecall.foldcached import PrecomputedEngine, PrecomputedTemplates, read_chains  # noqa: E402

ROUTER_PATH, CALIBRATION_PATH = "router.json", "calibration.json"


def load_p3_score():
    spec = importlib.util.spec_from_file_location("p3_score", ROOT / "steps" / "p3_score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_tool(data: Path, tables: Path, split: str) -> ftool.FoldTool:
    val_ids = [row["chain_id"] for row in read_chains(data / "chains_val.csv")]
    router, _ = ftool.load_router(tables / ROUTER_PATH, val_ids)
    calibrator = ftool.load_calibrator(tables / CALIBRATION_PATH)
    engine = PrecomputedEngine(data / f"chains_{split}.csv", data / f"esmfold_{split}.npz")
    templates = PrecomputedTemplates(
        data / f"chains_{split}.csv", data / f"hits_{split}.csv", data / "coords_train.npz"
    )
    return ftool.FoldTool(engine, templates, router, calibrator, pool_hash="precomputed-train-pool")


def fit_validation(data: Path, tables: Path) -> None:
    """The validation-only fit of p3_score.py (same rules), for smoke runs before the test tables exist."""
    mod = load_p3_score()
    train_coords = np.load(data / "coords_train.npz")
    val = mod.per_chain(data, "val", train_coords)
    fit = [r for r in val if r["has_hit"]]
    router = ft.Router.fit(
        np.array([r["x"] for r in fit]), np.array([r["tm_full_completed"] - r["tm_full_engine"] for r in fit])
    )
    knots, values = ft.isotonic_fit(
        np.array([r["mean_plddt"] for r in val]), np.array([r["tm_full_engine"] for r in val])
    )
    tables.mkdir(parents=True, exist_ok=True)
    ids_hash = hashlib.sha256(",".join(r["chain_id"] for r in val).encode()).hexdigest()[:16]
    (tables / ROUTER_PATH).write_text(
        json.dumps(
            {
                "features": list(ft.FEATURES),
                "coef": router.coef.tolist(),
                "intercept": router.intercept,
                "dropped": list(router.dropped),
                "n_fit_chains": len(fit),
                "validation_list_sha256_16": ids_hash,
                "SMOKE_VALIDATION_ONLY": "fitted by p3_agent_eval.py fit-validation; not the p3_score.py output",
            },
            indent=1,
        )
        + "\n"
    )
    (tables / CALIBRATION_PATH).write_text(
        json.dumps(
            {"knots": knots.tolist(), "values": values.tolist(), "SMOKE_VALIDATION_ONLY": True}, indent=1
        )
        + "\n"
    )
    print(f"validation-only artefacts written to {tables} ({len(fit)} chains with a hit fitted)")


def fake_rule(prompt: str, max_new_tokens: int) -> str:
    """Dry-run stand-in: template when the identity is at least 0.5; explanations with no numbers."""
    if "ENGINE: the structure" in prompt:
        identity = float(re.search(r"identity of the best template[^:]*: ([0-9.]+)", prompt).group(1))
        choice = fa.TEMPLATE if identity >= 0.5 else fa.ENGINE
        return f"Reasoning in a few words.\n{choice}" if "at most 120 words" in prompt else choice
    return "The structure is the chosen model; the values are given above."


def build_llm(args: argparse.Namespace) -> fa.TextModel:
    if args.backend == "fake":
        return fa.FakeText(fake_rule)
    if args.backend == "openai":
        return fa.OpenAIText(args.base_url, args.model, timeout_s=args.timeout_s)
    if args.backend == "local":
        return fa.LocalText(args.model, device=args.device)
    raise SystemExit(f"unknown backend {args.backend}")


def run(args: argparse.Namespace) -> Path:
    data, tables, out = Path(args.data), Path(args.tables), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tool = build_tool(data, tables, args.split)
    hits = {r["chain_id"]: r for r in read_chains(data / f"hits_{args.split}.csv") if r["target"]}
    items = [r for r in read_chains(data / f"chains_{args.split}.csv") if r["chain_id"] in hits]
    if args.limit:
        items = items[: args.limit]
    seqs = [r["seq"].strip().upper() for r in items]
    # chains with one sequence are one query (foldcached.sequence_to_chain): one decision per distinct sequence
    unique = list(dict.fromkeys(seqs))
    llm = build_llm(args)
    batcher = fa.Batcher(llm, batch_size=args.batch, wait_s=args.wait_s)
    agent = fa.FoldAgent(tool, batcher, args.variant)
    began = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            by_seq = dict(zip(unique, pool.map(agent.run, unique), strict=True))
        results = [by_seq[q] for q in seqs]
    finally:
        batcher.close()
    wall = time.monotonic() - began
    fields = [
        "split",
        "chain_id",
        "variant",
        "model",
        "prompts_sha256_16",
        "decision",
        "parse_ok",
        "decide_called",
        "refused",
        "has_template",
        "decide_tokens",
        "explain_status",
        "explain_failures",
        "explain_tokens",
        "numbers_shown",
        "decide_raw",
        "explain_text",
        "tool_source",
        "error",
    ]
    with open(out / "decisions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, res in zip(items, results, strict=True):
            writer.writerow(
                {
                    "split": args.split,
                    "chain_id": row["chain_id"],
                    "variant": args.variant,
                    "model": llm.name,
                    "prompts_sha256_16": fa.PROMPTS_SHA256_16,
                    "decision": res["decision"] or "",
                    "parse_ok": int(bool(res["parse_ok"])),
                    "decide_called": int(res["decide_called"]),
                    "refused": res["refused"] or "",
                    "has_template": int(res["has_template"]),
                    "decide_tokens": "" if res["decide_tokens"] is None else res["decide_tokens"],
                    "explain_status": res["explain_status"],
                    "explain_failures": res["explain_failures"],
                    "explain_tokens": "" if res["explain_tokens"] is None else res["explain_tokens"],
                    "numbers_shown": json.dumps(res["shown"], sort_keys=True),
                    "decide_raw": res["decide_raw"],
                    "explain_text": res["explain_text"],
                    "tool_source": res["tool_source"] or "",
                    "error": json.dumps(res["error"], sort_keys=True) if res["error"] else "",
                }
            )
    decided = [by_seq[q] for q in unique if by_seq[q]["decide_called"]]
    manifest = {
        "split": args.split,
        "variant": args.variant,
        "backend": args.backend,
        "model": llm.name,
        "n_chains": len(items),
        "n_distinct_sequences": len(unique),
        "n_decided_by_llm": len(decided),
        "wall_s": round(wall, 1),
        "s_per_decision_wall": round(wall / max(1, len(decided)), 3),
        "batches": len(batcher.batches),
        "batch_size_counts": dict(Counter(batcher.batches)),
        "prompts_sha256": fa.PROMPTS_SHA256,
        "decide_tokens_budget": fa.DECIDE_TOKENS[args.variant],
        "explain_tokens_budget": fa.EXPLAIN_TOKENS,
        "engine": tool.engine.id,
        "pool": tool.pool_hash,
        "calibration": tool.calibration,
        "decoding": "greedy" if args.backend != "openai" else "temperature 0 (server)",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(items)} chains, {len(decided)} LLM decisions in {wall:.1f} s; {out / 'decisions.csv'}")
    return out / "decisions.csv"


def _f(row: dict, key: str) -> float:
    return float(row[key])


def score(args: argparse.Namespace) -> int:
    tables, out = Path(args.tables), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(tables / f"per_chain_{args.split}.csv", newline="", encoding="utf-8") as handle:
        per = list(csv.DictReader(handle))
    with open(Path(args.decisions or out / "decisions.csv"), newline="", encoding="utf-8") as handle:
        dec = {r["chain_id"]: r for r in csv.DictReader(handle)}
    ids, units, rows = [], [], []
    tm_agent, tm_router, tm_engine, tm_tpl, tm_oracle = [], [], [], [], []
    agent_tpl, routed, sign, faithful, first_ok, parse_fail, decided, mismatch = [], [], [], [], [], [], [], 0
    for r in per:
        cid = r["chain_id"]
        hit = int(r["has_hit"]) == 1
        d = _f(r, "tm_full_completed") - _f(r, "tm_full_engine")
        if hit:
            if cid not in dec:
                raise SystemExit(f"{cid} has a hit but no row in decisions.csv: the run is incomplete")
            res = dec[cid]
            choice = res["decision"] or fa.ENGINE  # refused or unparsed: ENGINE
            use_tpl = int(choice == fa.TEMPLATE)
            if (res["tool_source"] == "template_completed") != bool(int(r["routed"])):
                mismatch += 1  # the tool and the table disagree on the router
            faithful.append(int(res["explain_status"] in ("ok", "retried_ok")))
            first_ok.append(int(res["explain_status"] == "ok"))
            if res["decide_called"] == "1":
                decided.append(1)
                parse_fail.append(int(res["parse_ok"] != "1"))
            agent_tpl.append(use_tpl)
            routed.append(int(r["routed"]))
            sign.append(int(d > 0))
        else:
            use_tpl = 0
        ids.append(cid)
        units.append(r["c30"])
        tm_agent.append(_f(r, "tm_full_completed") if use_tpl else _f(r, "tm_full_engine"))
        tm_router.append(_f(r, "tm_full_system"))
        tm_engine.append(_f(r, "tm_full_engine"))
        tm_tpl.append(_f(r, "tm_full_completed"))
        tm_oracle.append(_f(r, "tm_full_oracle"))
        rows.append(
            {
                "chain_id": cid,
                "unit_stratum": r["unit_stratum"],
                "has_hit": int(hit),
                "agent_tpl": use_tpl,
                "routed": int(r["routed"]) if hit else 0,
                "true_gain_pos": int(d > 0) if hit else 0,
                "tm_agent": tm_agent[-1],
                "tm_router": tm_router[-1],
                "tm_engine": tm_engine[-1],
            }
        )
    tests = []
    diffs = {}
    for label, other in (("agent - router", tm_router), ("agent - engine", tm_engine)):
        res = stats.paired_difference(tm_agent, other, units, ids_a=ids, ids_b=ids)
        diffs[label] = res
    adj = stats.holm([diffs[k].p for k in diffs])
    for (label, res), p_adj in zip(diffs.items(), adj, strict=True):
        tests.append(
            {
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
            }
        )
    means = {
        "agent": float(np.mean(tm_agent)),
        "router_ols": float(np.mean(tm_router)),
        "always_engine": float(np.mean(tm_engine)),
        "always_template_completed": float(np.mean(tm_tpl)),
        "oracle": float(np.mean(tm_oracle)),
    }
    agree_router = float(np.mean(np.array(agent_tpl) == np.array(routed))) if agent_tpl else float("nan")
    agree_sign = float(np.mean(np.array(agent_tpl) == np.array(sign))) if agent_tpl else float("nan")
    router_sign = float(np.mean(np.array(routed) == np.array(sign))) if agent_tpl else float("nan")
    summary = {
        "split": args.split,
        "n_chains": len(per),
        "n_hit_chains": len(agent_tpl),
        "n_units": len(set(units)),
        "means_tm_full": means,
        "tests": tests,
        "agent_template_share_on_hits": float(np.mean(agent_tpl)) if agent_tpl else None,
        "router_template_share_on_hits": float(np.mean(routed)) if routed else None,
        "agreement_agent_router": agree_router,
        "agreement_agent_sign_of_gain": agree_sign,
        "agreement_router_sign_of_gain": router_sign,
        "parse_failure_rate": float(np.mean(parse_fail)) if parse_fail else None,
        "n_llm_decisions": len(decided),
        "explain_faithful_rate": float(np.mean(faithful)) if faithful else None,
        "explain_first_try_rate": float(np.mean(first_ok)) if first_ok else None,
        "router_tool_table_mismatches": mismatch,
        "decisions_file": str(args.decisions or out / "decisions.csv"),
    }
    (out / f"agent_summary_{args.split}.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")

    # by stratum: descriptive, with the number of units beside every row (a stratum below 30 units is descriptive only)
    strata_rows = []
    for name in STRATA:
        sel = [i for i, r in enumerate(rows) if r["unit_stratum"] == name]
        if not sel:
            continue
        hit_sel = [i for i in sel if rows[i]["has_hit"]]
        a = [tm_agent[i] for i in sel]
        b = [tm_router[i] for i in sel]
        e = [tm_engine[i] for i in sel]
        strata_rows.append(
            {
                "stratum": name,
                "n_chains": len(sel),
                "n_hit_chains": len(hit_sel),
                "n_units": len({units[i] for i in sel}),
                "mean_agent": float(np.mean(a)),
                "mean_router": float(np.mean(b)),
                "mean_engine": float(np.mean(e)),
                "mean_diff_agent_minus_router": float(np.mean(np.array(a) - np.array(b))),
                "agent_template_share_on_hits": float(np.mean([rows[i]["agent_tpl"] for i in hit_sel]))
                if hit_sel
                else "",
            }
        )
    with open(out / f"agent_by_stratum_{args.split}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(strata_rows[0]))
        writer.writeheader()
        writer.writerows(strata_rows)
    with open(out / f"agent_chains_{args.split}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "n_hit_chains",
                    "means_tm_full",
                    "agreement_agent_router",
                    "parse_failure_rate",
                    "explain_faithful_rate",
                    "router_tool_table_mismatches",
                )
            },
            indent=1,
            default=float,
        )
    )
    for t in tests:
        print(
            f"{t['test']}: diff {t['diff']:+.5f} [{t['ci_low']:+.5f}, {t['ci_high']:+.5f}] p {t['p']:.4g} holm {t['p_holm']:.4g} "
            f"(n_units {t['n_units']})"
        )
    return 1 if mismatch else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "score", "fit-validation"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True)
        p.add_argument("--tables", required=True)
        p.add_argument("--split", default="test", choices=("val", "test"))
        p.add_argument("--out", required=True)
        if name == "run":
            p.add_argument("--backend", choices=("fake", "openai", "local"), required=True)
            p.add_argument("--model", default="")
            p.add_argument("--base-url", default="")
            p.add_argument("--device", default="cuda")
            p.add_argument("--variant", choices=fa.VARIANTS, required=True)
            p.add_argument("--batch", type=int, default=32)
            p.add_argument("--threads", type=int, default=32)
            p.add_argument("--wait-s", type=float, default=0.05)
            p.add_argument("--timeout-s", type=float, default=300.0)
            p.add_argument("--limit", type=int, default=0, help="the first N chains with a hit (smoke runs)")
        if name == "score":
            p.add_argument("--decisions", default="")
    args = ap.parse_args(argv)
    if args.cmd == "fit-validation":
        fit_validation(Path(args.data), Path(args.tables))
        return 0
    if args.cmd == "run":
        run(args)
        return 0
    return score(args)


if __name__ == "__main__":
    raise SystemExit(main())
