"""Secondary analysis of arm T (the agent with two protein tools), as fixed in PROTOCOL.md.

Usage: analyze_tool_arm.py <arm_t.jsonl> <items_folder> <baselines_folder> <armM_pair_scores.csv> <out_prefix>

Per model, on the pairs whose two variants the agent answered: pair accuracy by stratum, the paired difference to
arm M and to ESM-2, and agent behaviour (tool calls, episode ends, cost). A missing answer scores 0.5 and is counted.
"""

import collections
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from foldrecall import agent, analysis, stats

arm_path, items_dir, base_dir, armm_path, out_prefix = sys.argv[1:6]
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
items = pd.read_csv(R / items_dir / "items_private.csv")
pub = pd.read_csv(R / items_dir / "items_public.csv")
base = pd.read_csv(R / base_dir / "baselines.csv").set_index("item_id")
resp = agent.load_agent_responses(arm_path, dict(zip(pub["item_id"], pub["length"], strict=True)))
resp = resp[resp["replicate"] == 1]
armm = pd.read_csv(armm_path).set_index("pair_id")
pairs = analysis.pair_table(items[items["split"] == "test"]).reset_index(drop=True)
answered = set(resp["item_id"])
pairs = pairs[pairs["id_tol"].isin(answered) | pairs["id_brk"].isin(answered)].reset_index(drop=True)
models = sorted(resp["model"].unique())
pd.set_option("display.width", 250)
print(
    f"arm T pairs: {len(pairs)} in {pairs['unit'].nunique()} units "
    f"({int((pairs['stratum'] == 'natural').sum())} natural, {int((pairs['stratum'] == 'designed').sum())} designed)"
)

# behaviour, from the raw records (the trace holds what the table does not)
rec = [json.loads(line) for line in open(arm_path, encoding="utf-8") if line.strip()]
beh = collections.defaultdict(list)
for r in rec:
    key = agent.parse_agent_custom_id(r["custom_id"])
    t = r["trace"]
    beh[key.model].append(
        {
            "tools": t["n_tool_calls"],
            "stop": t["stop"],
            "cost": r["cost_usd"] or 0.0,
            "p_ok": bool((t.get("final_parse") or {}).get("p_ok")),
            "item_id": key.item_id,
            "refused_other": sum(c["status"] == "other_sequence" for c in t["tool_calls"]),
            "calls": t["turns"],
            "out_tokens": (r.get("usage") or {}).get("output_tokens") or 0,
        }
    )
brow = []
for m in models:
    b = pd.DataFrame(beh[m])
    brow.append(
        {
            "model": m,
            "episodes": len(b),
            "used_a_tool": float((b["tools"] > 0).mean()),
            "tool_calls_mean": float(b["tools"].mean()),
            "model_calls_mean": float(b["calls"].mean()),
            "asked_other_sequence": int((b["refused_other"] > 0).sum()),
            "usable_p_fold": float(b["p_ok"].mean()),
            "stopped_final": int((b["stop"] == "final").sum()),
            "stopped_other": int((b["stop"] != "final").sum()),
            "cost_total_usd": float(b["cost"].sum()),
            "cost_per_episode_usd": float(b["cost"].mean()),
        }
    )
beh_df = pd.DataFrame(brow)
print("\nBEHAVIOUR")
print(beh_df.round(3).to_string(index=False))

# accuracy, by stratum and against arm M and ESM-2 on the same pairs
rows, drows, pair_scores = [], [], pairs.copy()
for m in models:
    p = resp[resp["model"] == m].set_index("item_id")["p_fold"]
    sc = analysis.score_pairs(pairs, p)
    pair_scores[f"score_{m}"] = sc
    for label, mask in (
        ("all", np.ones(len(pairs), bool)),
        ("natural", (pairs["stratum"] == "natural").to_numpy()),
        ("designed", (pairs["stratum"] == "designed").to_numpy()),
    ):
        sub = pairs[mask].reset_index(drop=True)
        row = analysis.accuracy_row(sub, sc[mask])
        row.update({"model": m, "subset": label, "n_missing": analysis.n_missing(sub, p)})
        rows.append(row)
    ids = pairs["pair_id"]
    m_scores = armm.loc[ids, f"score_{m}"].to_numpy()
    esm_scores = armm.loc[ids, "score_esm2_pll"].to_numpy()
    for ref_label, ref in (("arm_M_same_model", m_scores), ("esm2_pll", esm_scores)):
        d = stats.paired_difference(sc, ref, pairs["unit"].to_numpy(), ids_a=ids, ids_b=ids)
        drows.append(
            {
                "model": m,
                "reference": ref_label,
                "acc_agent": d.mean_a,
                "acc_reference": d.mean_b,
                "diff": d.diff,
                "ci_low": d.ci_low,
                "ci_high": d.ci_high,
                "p": d.p,
                "n_units": d.n_units,
            }
        )
acc = pd.DataFrame(rows)
allm = acc["subset"] == "all"
acc.loc[allm, "p_holm"] = stats.holm(acc.loc[allm, "p_vs_chance"].to_numpy())
diff = pd.DataFrame(drows)
for ref in diff["reference"].unique():
    sel = diff["reference"] == ref
    diff.loc[sel, "p_holm"] = stats.holm(diff.loc[sel, "p"].to_numpy())
cols = [
    "model",
    "subset",
    "n_pairs",
    "n_units",
    "mean",
    "ci_low",
    "ci_high",
    "ties",
    "n_missing",
    "p_vs_chance",
    "p_holm",
]
print("\nPAIR ACCURACY, agent with tools (chance 0.5)")
print(acc[cols].round(3).to_string(index=False))
print("\nPAIRED DIFFERENCES (agent minus reference, same pairs)")
print(diff.round(4).to_string(index=False))

# exploratory: accuracy by whether the agent used a tool
ex = []
for m in models:
    b = pd.DataFrame(beh[m]).set_index("item_id")
    used = b["tools"] > 0
    for flag in (True, False):
        pid = pairs[pairs["id_tol"].map(used).fillna(False).astype(bool) == flag]
        if len(pid):
            sc = pair_scores.loc[pid.index, f"score_{m}"]
            ex.append(
                {
                    "model": m,
                    "tolerated_variant_used_tool": flag,
                    "n_pairs": len(pid),
                    "accuracy": float(sc.mean()),
                }
            )
ex = pd.DataFrame(ex)
print("\nEXPLORATORY: accuracy by whether the agent used a tool on the tolerated variant of the pair")
print(ex.round(3).to_string(index=False) if len(ex) else "(none)")

out = pathlib.Path(out_prefix)
out.parent.mkdir(parents=True, exist_ok=True)
acc.to_csv(f"{out}_accuracy.csv", index=False)
diff.to_csv(f"{out}_differences.csv", index=False)
beh_df.to_csv(f"{out}_behaviour.csv", index=False)
ex.to_csv(f"{out}_by_tool_use.csv", index=False)
pair_scores.to_csv(f"{out}_pair_scores.csv", index=False)
print("\nwrote", f"{out}_*.csv")
