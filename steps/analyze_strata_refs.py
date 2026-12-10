"""Reference methods by registered and by provenance stratum, on the same 200 test pairs as the Claude rows.

Usage: analyze_strata_refs.py <items_folder> <baselines_folder> <out_csv>
For every method in baseline_accuracy.json and every subset of strata_accuracy.csv: unit-weighted accuracy,
unit bootstrap (10,000 resamples, seed 0), unit quartiles, ties and the sign-flip p against chance. Units and
provenance come from foldrecall.provenance; stops if the registered rows differ from baseline_accuracy.json.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from foldrecall import analysis, provenance

items_dir, base_dir, out_csv = sys.argv[1:4]
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
D = pathlib.Path(os.environ["FOLDRECALL_DATA"])
items = pd.read_csv(R / items_dir / "items_private.csv")
base = pd.read_csv(R / base_dir / "baselines.csv").set_index("item_id")
ref_json = json.load(open(R / base_dir / "baseline_accuracy.json"))
methods = list(dict.fromkeys(r["method"] for r in ref_json))
src = pd.read_csv(D / "Single_DMS_list.csv", usecols=["name", "WT_cluster"]).set_index("name")["WT_cluster"]
pd.set_option("display.width", 250)

wt = items[items["kind"] == "wt"][["domain"]].reset_index(drop=True)
wt["wt_cluster"] = wt["domain"].map(src).astype(str)
cross = list(provenance.SAME_PROTEIN_CROSS_STRATA)
unit_r97 = provenance.merged_units(wt["domain"], wt["wt_cluster"], same_protein=cross)
unit_cor = provenance.merged_units(wt["domain"], wt["wt_cluster"])

pairs = analysis.pair_table(items[items["split"] == "test"]).reset_index(drop=True)
pairs["provenance"] = pairs["domain"].map(provenance.provenance)
pairs["unit_r97"] = pairs["domain"].map(unit_r97)
pairs["unit_corrected"] = pairs["domain"].map(unit_cor)
assert len(pairs) == 200 and pairs[["unit_r97", "unit_corrected"]].notna().all().all()

ALL = np.ones(len(pairs), bool)
V2 = pairs["domain"].map(lambda d: bool(provenance.V2_CONSTRUCT.match(d))).to_numpy()
ROWS = (  # same labels as strata_accuracy.csv
    ("all", "all, registered units", "unit", ALL),
    ("all", "all, cluster units + cross-strata same protein (review)", "unit_r97", ALL),
    ("all", "all, corrected units", "unit_corrected", ALL),
    ("registered", "natural", "unit", (pairs["stratum"] == "natural").to_numpy()),
    ("registered", "designed", "unit", (pairs["stratum"] == "designed").to_numpy()),
    ("corrected", "natural", "unit_corrected", (pairs["provenance"] == "natural").to_numpy()),
    ("corrected", "design", "unit_corrected", (pairs["provenance"] == "design").to_numpy()),
    (
        "corrected",
        "natural_construct",
        "unit_corrected",
        (pairs["provenance"] == "natural_construct").to_numpy(),
    ),
    ("corrected", "natural_construct, v2 names only", "unit_corrected", V2),
    ("corrected", "design_pdb", "unit_corrected", (pairs["provenance"] == "design_pdb").to_numpy()),
    (
        "corrected",
        "natural_construct + design_pdb",
        "unit_corrected",
        pairs["provenance"].isin(["natural_construct", "design_pdb"]).to_numpy(),
    ),
)
TESTED = {
    ("registered", "natural"),
    ("registered", "designed"),
    ("corrected", "natural"),
    ("corrected", "design"),
}

rows = []
for m in methods:
    sc = analysis.score_pairs(pairs, base[m])
    for labelling, subset, ucol, mask in ROWS:
        sub = pairs[mask].reset_index(drop=True).assign(unit=lambda x, c=ucol: x[c])
        row = analysis.accuracy_row(sub, sc[mask])
        tested = labelling == "all" or ((labelling, subset) in TESTED and row["n_units"] >= 10)
        if not tested:
            row["p_vs_chance"], row["p_method"] = float("nan"), ""
        rows.append(
            {
                "arm": "reference",
                "which": "-",
                "scorer": m,
                "labelling": labelling,
                "subset": subset,
                "units": ucol,
                "n_domains": int(sub["domain"].nunique()),
                **row,
                "p_text": analysis.p_text(row["p_vs_chance"], row["p_method"])
                if tested
                else "not tested (descriptive)",
                "tested": tested,
                "note": {"all": "all pairs", "registered": "registered strata"}.get(
                    labelling, "post hoc provenance strata (deviation 2026-12-08)"
                ),
            }
        )
cols = [
    "arm",
    "which",
    "scorer",
    "labelling",
    "subset",
    "units",
    "n_domains",
    "n_pairs",
    "n_units",
    "mean",
    "ci_low",
    "ci_high",
    "unit_q1",
    "unit_median",
    "unit_q3",
    "ties",
    "p_vs_chance",
    "p_method",
    "p_text",
    "tested",
    "note",
]
acc = pd.DataFrame(rows)[cols]

# the registered rows must reproduce baseline_accuracy.json
sub_map = {
    "all": ("all", "all, registered units"),
    "natural": ("registered", "natural"),
    "designed": ("registered", "designed"),
}
worst, n_checked = 0.0, 0
for r in ref_json:
    lab, sub = sub_map[r["subset"]]
    new = acc[(acc["scorer"] == r["method"]) & (acc["labelling"] == lab) & (acc["subset"] == sub)]
    assert len(new) == 1, r
    n = new.iloc[0]
    assert (int(n["n_pairs"]), int(n["n_units"]), int(n["ties"])) == (
        r["n_pairs"],
        r["n_units"],
        r["ties"],
    ), r
    for f in ("mean", "ci_low", "ci_high", "unit_q1", "unit_median", "unit_q3", "p_vs_chance"):
        worst = max(worst, abs(float(n[f]) - float(r[f])))
    n_checked += 1
assert worst < 1e-8, f"registered rows differ from baseline_accuracy.json by {worst}"
print(
    f"CHECK: {n_checked} registered rows ({len(methods)} methods x all/natural/designed) reproduce "
    f"baseline_accuracy.json; n_pairs, n_units and ties equal, max abs difference over mean, ci_low, ci_high, "
    f"quartiles and p_vs_chance {worst:.1e}"
)

print(
    acc[
        [
            "scorer",
            "labelling",
            "subset",
            "n_domains",
            "n_pairs",
            "n_units",
            "mean",
            "ci_low",
            "ci_high",
            "ties",
            "p_text",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
pathlib.Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
acc.to_csv(out_csv, index=False)
print("wrote", out_csv)
