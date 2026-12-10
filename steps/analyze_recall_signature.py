"""Exploratory: do the answers show that a model recalled the wild type?

Usage: analyze_recall_signature.py <items_folder> <out_prefix> <label=responses.jsonl> [<label=...> ...]
       a label of the form tool:<name> reads an arm-T file (agent records), any other label a main-arm file.

Scores the visible answer text (never thinking) for an explicit substitution like "E32D" against the truth the
model never saw. Only the explicit X<pos>Y form is detected, so every rate is a lower bound.
"""

import json
import os
import pathlib
import re
import sys

import numpy as np
import pandas as pd

from foldrecall import agent, analysis

items_dir, out_prefix, *specs = sys.argv[1:]
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
items = pd.read_csv(R / items_dir / "items_private.csv")
pub = pd.read_csv(R / items_dir / "items_public.csv")
lengths = dict(zip(pub["item_id"], pub["length"], strict=True))
by_id = items.set_index("item_id")
wt_seq = items[items["kind"] == "wt"].set_index("domain")["seq"].to_dict()
CLAIM = re.compile(
    r"(?<![A-Za-z0-9])([ACDEFGHIKLMNPQRSTVWY])(\d{1,3})([ACDEFGHIKLMNPQRSTVWY])(?![A-Za-z0-9])"
)


def claims(text: str, seq: str) -> tuple[list[tuple[str, int, str]], int]:
    """(asserted substitutions consistent with the shown sequence, number that contradict it)."""
    ok, bad = [], 0
    for x, pos, y in CLAIM.findall(text or ""):
        pos = int(pos)
        if x == y or not 1 <= pos <= len(seq):
            continue
        if seq[pos - 1] == y:
            if (x, pos, y) not in ok:
                ok.append((x, pos, y))
        else:
            bad += 1
    return ok, bad


rows = []
for spec in specs:
    label, path = spec.split("=", 1)
    if label.startswith("tool:"):
        resp = agent.load_agent_responses(path, lengths)
    else:
        resp = analysis.load_responses(path, lengths)
        resp = resp[resp["kind"] == "main"]
    resp = resp[resp["replicate"] == 1]
    for r in resp.itertuples():
        it = by_id.loc[r.item_id]
        if it["split"] != "test":
            continue
        got, bad = claims(r.text, it["seq"])
        row = {
            "arm": label,
            "model": r.model,
            "kind": it["kind"],
            "asserted": bool(got),
            "contradicts_shown": bad > 0,
            "n_claims": len(got),
            "exact": False,
            "position": False,
            "orig_right_any": False,
            "orig_right_share": np.nan,
            "chance_position": 1.0 / len(it["seq"]),
        }
        if it["kind"] in ("broken", "tolerated"):
            m = it["mutation"]
            true = (m[0], int(m[1:-1]), m[-1])
            row["exact"] = true in got
            row["position"] = any(c[1] == true[1] for c in got)
        if got:
            wt = wt_seq[it["domain"]]
            hits = [wt[c[1] - 1] == c[0] for c in got]
            row["orig_right_any"] = any(hits)
            row["orig_right_share"] = float(np.mean(hits))
        rows.append(row)
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
out = []
for (arm, model, kind), g in df.groupby(["arm", "model", "kind"]):
    asserted = g[g["asserted"]]
    out.append(
        {
            "arm": arm,
            "model": model,
            "kind": kind,
            "n_answers": len(g),
            "asserted_a_substitution": int(g["asserted"].sum()),
            "share_asserted": float(g["asserted"].mean()),
            "exact_given_asserted": float(asserted["exact"].mean())
            if len(asserted) and kind in ("broken", "tolerated")
            else np.nan,
            "position_right_given_asserted": float(asserted["position"].mean())
            if len(asserted) and kind in ("broken", "tolerated")
            else np.nan,
            "position_chance": float(asserted["chance_position"].mean()) if len(asserted) else np.nan,
            "original_residue_right_given_asserted": float(asserted["orig_right_any"].mean())
            if len(asserted)
            else np.nan,
            "contradicts_shown_sequence": int(g["contradicts_shown"].sum()),
        }
    )
res = pd.DataFrame(out)
print(res.round(3).to_string(index=False))
res.to_csv(f"{out_prefix}_summary.csv", index=False)
df.to_csv(f"{out_prefix}_rows.csv", index=False)
print("\nwrote", f"{out_prefix}_*.csv", "(EXPLORATORY; visible answer text only; lower bound)")
json.dump({"pattern": CLAIM.pattern, "n_rows": len(df)}, open(f"{out_prefix}_meta.json", "w"))
