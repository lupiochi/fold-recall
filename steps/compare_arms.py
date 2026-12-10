"""Registered secondary comparison of two arms on the same pairs (e.g. effort high vs low), per model.

    python scripts/compare_arms.py <prefix_a> <prefix_b> <label_a> <label_b>

Reads <prefix>_pair_scores.csv written by analyze_arm.py and writes <prefix_a>_vs_<label_b>.csv. Paired per
pair, unit-level interval, exact randomisation test, Holm over the models.
"""

import sys

import numpy as np
import pandas as pd

from foldrecall import stats

pa, pb, la, lb = sys.argv[1:5]
a = pd.read_csv(f"{pa}_pair_scores.csv")
b = pd.read_csv(f"{pb}_pair_scores.csv")
assert list(a["pair_id"]) == list(b["pair_id"]), "arms must cover the same pairs in the same order"
models = [c[len("score_") :] for c in a.columns if c.startswith("score_claude")]
rows = []
for m in models:
    d = stats.paired_difference(
        a[f"score_{m}"], b[f"score_{m}"], a["unit"].to_numpy(), ids_a=a["pair_id"], ids_b=b["pair_id"]
    )
    row = {
        "model": m,
        f"acc_{la}": d.mean_a,
        f"acc_{lb}": d.mean_b,
        "diff": d.diff,
        "ci_low": d.ci_low,
        "ci_high": d.ci_high,
        "p": d.p,
        "n_units": d.n_units,
    }
    for stratum in ("natural", "designed"):
        mask = (a["stratum"] == stratum).to_numpy()
        ds = stats.paired_difference(
            a.loc[mask, f"score_{m}"],
            b.loc[mask, f"score_{m}"],
            a.loc[mask, "unit"].to_numpy(),
            ids_a=a.loc[mask, "pair_id"],
            ids_b=a.loc[mask, "pair_id"] if False else b.loc[mask, "pair_id"],
        )
        row[f"diff_{stratum}"] = ds.diff
    rows.append(row)
out = pd.DataFrame(rows)
out["p_holm"] = stats.holm(out["p"].to_numpy())
pd.set_option("display.width", 250)
print(f"{la} minus {lb}, paired on the same pairs")
print(out.round(4).to_string(index=False))
np.seterr(all="warn")
out.to_csv(f"{pa}_vs_{lb}.csv", index=False)
