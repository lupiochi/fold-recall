"""Export the raw p_fold of both variants of every pair (for figures and sanity reads).

Usage: export_pfold.py <responses.jsonl> <items_folder> <out_csv> <effort_label>
"""

import os
import pathlib
import sys

import pandas as pd

from foldrecall import analysis

resp_path, items_dir, out, label = sys.argv[1:5]
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
items = pd.read_csv(R / items_dir / "items_private.csv")
pub = pd.read_csv(R / items_dir / "items_public.csv")
resp = analysis.load_responses(resp_path, dict(zip(pub["item_id"], pub["length"], strict=True)))
resp = resp[(resp["kind"] == "main") & (resp["replicate"] == 1)]
pairs = analysis.pair_table(items[items["split"] == "test"])
rows = []
for model, g in resp.groupby("model"):
    p = g.set_index("item_id")["p_fold"]
    t = pairs["id_tol"].map(p).to_numpy()
    b = pairs["id_brk"].map(p).to_numpy()
    rows.append(
        pd.DataFrame(
            {
                "pair_id": pairs["pair_id"],
                "unit": pairs["unit"],
                "stratum": pairs["stratum"],
                "model": model,
                "effort": label,
                "p_tol": t,
                "p_brk": b,
                "output_tokens_tol": pairs["id_tol"].map(g.set_index("item_id")["output_tokens"]),
                "output_tokens_brk": pairs["id_brk"].map(g.set_index("item_id")["output_tokens"]),
            }
        )
    )
pd.concat(rows).to_csv(out, index=False)
print("wrote", out, sum(len(r) for r in rows), "rows")
