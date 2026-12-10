"""Format, truncation and cost report for a pilot run; deliberately reports no accuracy.

Usage: pilot_report.py <responses.jsonl> <items_public.csv>
A pilot may only be used to fix formatting problems and to set max_tokens and the number of replicates.
"""

import sys

import numpy as np
import pandas as pd

from foldrecall import analysis

resp_path, items_path = sys.argv[1], sys.argv[2]
pub = pd.read_csv(items_path)
lengths = dict(zip(pub["item_id"], pub["length"], strict=True))
df = analysis.load_responses(resp_path, lengths)
pd.set_option("display.width", 250)
rows = []
for model, g in df.groupby("model"):
    out = g["output_tokens"].dropna().astype(float)
    rows.append(
        {
            "model": model,
            "n": len(g),
            "succeeded": int((g["result_type"] == "succeeded").sum()),
            "refused": int(g["refused"].sum()),
            "truncated": int(g["truncated"].sum()),
            "answered": int(g["answered"].sum()),
            "ok_all": int(g.get("ok", pd.Series(dtype=bool)).sum()) if "ok" in g else None,
            "p_ok": int(g["p_ok"].sum()) if "p_ok" in g else None,
            "ss_ok": int(g["ss_ok"].sum()) if "ss_ok" in g else None,
            "contacts_ok": int(g["contacts_ok"].sum()) if "contacts_ok" in g else None,
            "out_q50": float(np.median(out)) if len(out) else None,
            "out_q90": float(np.quantile(out, 0.9)) if len(out) else None,
            "out_max": float(out.max()) if len(out) else None,
            "think_share": float(g["thinking_tokens"].sum() / max(1, g["output_tokens"].sum())),
            "cost_total": float(g["cost_usd"].sum()),
            "cost_per_call": float(g["cost_usd"].mean()),
        }
    )
print(pd.DataFrame(rows).round(3).to_string(index=False))
bad = df[(~df.get("ok", pd.Series(True, index=df.index))) & df["answered"]] if "ok" in df else df.iloc[0:0]
if len(bad):
    print("\nanswers with format problems:")
    for _, r in bad.head(12).iterrows():
        print(" ", r["model"], r["item_id"], "|", r["problems"][:200])
    print("\nlast 200 characters of the first such answer:\n", bad.iloc[0]["text"][-200:])
