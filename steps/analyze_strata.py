"""Re-aggregate the registered pair scores by provenance stratum.

Usage: analyze_strata.py <results_dir> <items_folder> <responses_M.jsonl> <responses_R.jsonl> <out_prefix>
                         [--responses-l L.jsonl] [--responses-p P.jsonl]
Reads the armM_high/armL_low/armT pair-score CSVs from <results_dir> (arm R is rebuilt from the responses)
and re-scores nothing; writes <prefix>_*.csv. Statistics as registered; the small provenance classes are
descriptive only, and "designed minus natural" is deliberately not tested.
"""

from __future__ import annotations

import argparse
import os
import pathlib

import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

from foldrecall import analysis, provenance

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("items")
ap.add_argument("responses_m")
ap.add_argument("responses_r")
ap.add_argument("out_prefix")
ap.add_argument("--responses-l")
ap.add_argument("--responses-p")
args = ap.parse_args()

R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
D = pathlib.Path(os.environ["FOLDRECALL_DATA"])
RES = pathlib.Path(args.results)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)
pd.set_option("display.max_colwidth", 80)

items = pd.read_csv(R / args.items / "items_private.csv")
pub = pd.read_csv(R / args.items / "items_public.csv")
lengths = dict(zip(pub["item_id"], pub["length"], strict=True))
src = pd.read_csv(D / "Single_DMS_list.csv", usecols=["name", "WT_cluster"]).set_index("name")["WT_cluster"]

# provenance of the 108 dev + test domains
wt = items[items["kind"] == "wt"][["domain", "unit", "stratum", "split", "seq"]].reset_index(drop=True)
wt["wt_cluster"] = wt["domain"].map(src).astype(str)
assert wt["wt_cluster"].ne("nan").all(), "a benchmark domain has no source-table cluster"
wt["provenance"] = wt["domain"].map(provenance.provenance)
wt["pdb_entry"] = wt["domain"].map(provenance.pdb_entry)
wt["design_family"] = wt["domain"].map(provenance.design_family)
ev = wt["domain"].map(provenance.evidence)
wt["evidence"] = [e[0] for e in ev]
wt["verified_pdb"] = np.where([e[1] for e in ev], "yes", "no")
cross = list(provenance.SAME_PROTEIN_CROSS_STRATA)
wt["unit_cluster"] = wt["domain"].map(
    provenance.merged_units(wt["domain"], wt["wt_cluster"], same_protein=())
)
wt["unit_r97"] = wt["domain"].map(provenance.merged_units(wt["domain"], wt["wt_cluster"], same_protein=cross))
wt["unit_corrected"] = wt["domain"].map(provenance.merged_units(wt["domain"], wt["wt_cluster"]))
unit_r97 = wt.set_index("domain")["unit_r97"]
unit_cor = wt.set_index("domain")["unit_corrected"]
prov = wt.set_index("domain")["provenance"]

# sequence identity among the 108 wild types
aligner = Align.PairwiseAligner()
aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
aligner.mode = "global"
aligner.open_gap_score, aligner.extend_gap_score = -10, -0.5
aligner.end_gap_score = 0  # free end gaps: a domain contained in a longer one is not penalised
recs = wt.to_dict("records")
idrows = []
for i in range(len(recs)):
    for k in range(i + 1, len(recs)):
        a, b = recs[i], recs[k]
        aln = aligner.align(a["seq"], b["seq"])[0]
        same = sum(1 for x, y in zip(aln[0], aln[1], strict=True) if x == y and x != "-")
        ident = same / min(len(a["seq"]), len(b["seq"]))
        if ident >= 0.40:
            idrows.append(
                {
                    "domain_a": a["domain"],
                    "domain_b": b["domain"],
                    "identity_over_shorter": ident,
                    "len_a": len(a["seq"]),
                    "len_b": len(b["seq"]),
                    "split_a": a["split"],
                    "split_b": b["split"],
                    "registered_a": a["stratum"],
                    "registered_b": b["stratum"],
                    "provenance_a": a["provenance"],
                    "provenance_b": b["provenance"],
                    "cluster_a": a["wt_cluster"],
                    "cluster_b": b["wt_cluster"],
                    "same_corrected_unit": a["unit_corrected"] == b["unit_corrected"],
                }
            )
idt = pd.DataFrame(idrows).sort_values("identity_over_shorter", ascending=False).reset_index(drop=True)
missed = idt[(idt["identity_over_shorter"] >= 0.9) & ~idt["same_corrected_unit"]]
assert missed.empty, f"same-protein pairs not merged by provenance.SAME_PROTEIN:\n{missed}"

# units shared across strata or splits
same_prot = {frozenset(p[:2]): p[2] for p in provenance.SAME_PROTEIN}
shared = []
for u, g in wt.groupby("unit_corrected"):
    if len(g) < 2:
        continue
    for _, r in g.iterrows():
        others = [d for d in g["domain"] if d != r["domain"]]
        why = []
        for o in others:
            if (
                wt.loc[wt["domain"] == o, "wt_cluster"].iloc[0] == r["wt_cluster"]
                and r["wt_cluster"].isdigit()
            ):
                why.append(f"same source-table cluster {r['wt_cluster']} as {o}")
            if frozenset((r["domain"], o)) in same_prot:
                why.append(f"same protein as {o} ({same_prot[frozenset((r['domain'], o))]})")
        shared.append(
            {
                "unit_corrected": u,
                "domain": r["domain"],
                "split": r["split"],
                "registered_unit": r["unit"],
                "registered_stratum": r["stratum"],
                "provenance": r["provenance"],
                "wt_cluster": r["wt_cluster"],
                "n_domains_in_unit": len(g),
                "cross_registered_strata": g["stratum"].nunique() > 1,
                "cross_split": g["split"].nunique() > 1,
                "shared_in_review_units": bool((wt["unit_r97"] == r["unit_r97"]).sum() > 1),
                "why": "; ".join(why) or "transitive",
            }
        )
shared = pd.DataFrame(shared)

# pair scores per arm
pm = pd.read_csv(RES / "armM_high_pair_scores.csv")
pl = pd.read_csv(RES / "armL_low_pair_scores.csv")
pt = pd.read_csv(RES / "armT_pair_scores.csv")
esm_by_pair = pm.set_index("pair_id")["score_esm2_pll"]
pt["score_esm2_pll"] = pt["pair_id"].map(esm_by_pair)
assert pt["score_esm2_pll"].notna().all()

r1 = analysis.load_responses(args.responses_m, lengths)
r2 = analysis.load_responses(args.responses_r, lengths)
r1 = r1[(r1["kind"] == "main") & (r1["replicate"] == 1)]
r2 = r2[(r2["kind"] == "main") & (r2["replicate"] == 2)]
retest_items = set(r2["item_id"])
pairs_all = analysis.pair_table(items[items["split"] == "test"]).reset_index(drop=True)
pr = pairs_all[pairs_all["id_tol"].isin(retest_items) & pairs_all["id_brk"].isin(retest_items)].reset_index(
    drop=True
)
r_scores = {}
for m in sorted(r2["model"].unique()):
    p1 = r1[r1["model"] == m].set_index("item_id")["p_fold"]
    p2 = r2[r2["model"] == m].set_index("item_id")["p_fold"]
    avg = pd.concat([p1.reindex(sorted(retest_items)), p2.reindex(sorted(retest_items))], axis=1)
    avg_p = avg.mean(axis=1, skipna=True)
    for which, p in (("rep1", p1), ("rep2", p2), ("avg", avg_p)):
        r_scores[(which, m)] = analysis.score_pairs(pr, p)
pr["score_esm2_pll"] = pr["pair_id"].map(esm_by_pair)

# truncation: PROTOCOL.md section 6 counts a truncated answer as missing; how many are there?
trunc = []
for arm, path in (
    ("M", args.responses_m),
    ("R", args.responses_r),
    ("L", args.responses_l),
    ("P", args.responses_p),
):
    if path:
        t = analysis.load_responses(path, lengths)
        trunc.append(
            {
                "arm": arm,
                "responses": len(t),
                "truncated": int(t["truncated"].sum()),
                "answered": int(t["answered"].sum()),
            }
        )
print("TRUNCATED ANSWERS PER ARM FILE")
print(pd.DataFrame(trunc).to_string(index=False))

# accuracy rows
V2 = provenance.V2_CONSTRUCT


def label_pairs(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p["provenance"] = p["domain"].map(prov)
    p["unit_r97"] = p["domain"].map(unit_r97)
    p["unit_corrected"] = p["domain"].map(unit_cor)
    assert p[["provenance", "unit_r97", "unit_corrected"]].notna().all().all()
    return p


ROWS = (  # (labelling, subset, unit column, mask)
    ("all", "all, registered units", "unit", lambda p: np.ones(len(p), bool)),
    (
        "all",
        "all, cluster units + cross-strata same protein (review)",
        "unit_r97",
        lambda p: np.ones(len(p), bool),
    ),
    ("all", "all, corrected units", "unit_corrected", lambda p: np.ones(len(p), bool)),
    ("registered", "natural", "unit", lambda p: (p["stratum"] == "natural").to_numpy()),
    ("registered", "designed", "unit", lambda p: (p["stratum"] == "designed").to_numpy()),
    ("corrected", "natural", "unit_corrected", lambda p: (p["provenance"] == "natural").to_numpy()),
    ("corrected", "design", "unit_corrected", lambda p: (p["provenance"] == "design").to_numpy()),
    (
        "corrected",
        "natural_construct",
        "unit_corrected",
        lambda p: (p["provenance"] == "natural_construct").to_numpy(),
    ),
    (
        "corrected",
        "natural_construct, v2 names only",
        "unit_corrected",
        lambda p: p["domain"].map(lambda d: bool(V2.match(d))).to_numpy(),
    ),
    ("corrected", "design_pdb", "unit_corrected", lambda p: (p["provenance"] == "design_pdb").to_numpy()),
    (
        "corrected",
        "natural_construct + design_pdb",
        "unit_corrected",
        lambda p: p["provenance"].isin(["natural_construct", "design_pdb"]).to_numpy(),
    ),
)
TESTED_STRATA = {
    ("registered", "natural"),
    ("registered", "designed"),
    ("corrected", "natural"),
    ("corrected", "design"),
}


def rows_for(arm: str, which: str, scorer: str, p: pd.DataFrame, scores: np.ndarray) -> list[dict]:
    out = []
    for labelling, subset, ucol, mask_fn in ROWS:
        mask = mask_fn(p)
        base = {
            "arm": arm,
            "which": which,
            "scorer": scorer,
            "labelling": labelling,
            "subset": subset,
            "units": ucol,
            "n_domains": int(p.loc[mask, "domain"].nunique()),
        }
        if not mask.any():
            out.append({**base, "n_pairs": 0, "n_units": 0, "p_text": "no pairs", "tested": False})
            continue
        sub = p[mask].reset_index(drop=True).assign(unit=lambda x, c=ucol: x[c])
        row = analysis.accuracy_row(sub, scores[mask])
        tested = labelling == "all" or (
            (labelling, subset) in TESTED_STRATA and arm != "T" and row["n_units"] >= 10
        )
        if not tested:
            row["p_vs_chance"], row["p_method"] = float("nan"), ""
        row["p_text"] = (
            analysis.p_text(row["p_vs_chance"], row["p_method"]) if tested else "not tested (descriptive)"
        )
        row["tested"] = tested
        out.append({**base, **row})
    return out


acc_rows = []
for arm, which, p in (("M", "rep1", pm), ("L", "rep1", pl), ("T", "rep1", pt)):
    p = label_pairs(p)
    for col in [c for c in p.columns if c.startswith("score_")]:
        acc_rows += rows_for(arm, which, col[len("score_") :], p, p[col].to_numpy(dtype=float))
prl = label_pairs(pr)
for (which, m), sc in r_scores.items():
    acc_rows += rows_for("R", which, m, prl, sc)
acc_rows += rows_for("R", "-", "esm2_pll", prl, prl["score_esm2_pll"].to_numpy(dtype=float))
acc = pd.DataFrame(acc_rows)
acc["note"] = np.where(
    acc["labelling"] == "corrected",
    "post hoc provenance strata (deviation 2026-12-08); designed-minus-natural not tested",
    np.where(acc["labelling"] == "registered", "registered strata", "all pairs"),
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
acc = acc[cols]

# checks against the registered tables
print("\nREPRODUCTION OF THE REGISTERED TABLES (max abs difference over mean, ci_low, ci_high, p_vs_chance)")
checks = (
    ("M", "rep1", "armM_high_accuracy.csv", "subset"),
    ("L", "rep1", "armL_low_accuracy.csv", "subset"),
    ("T", "rep1", "armT_accuracy.csv", "subset"),
    ("R", None, "armR_retest_accuracy.csv", "which"),
)
sub_map = {
    "all": ("all", "all, registered units"),
    "natural": ("registered", "natural"),
    "designed": ("registered", "designed"),
}
for arm, which, fname, key in checks:
    old = pd.read_csv(RES / fname)
    worst = 0.0
    for _, o in old.iterrows():
        if key == "subset":
            lab, sub = sub_map[o["subset"]]
            new = acc[
                (acc["arm"] == arm)
                & (acc["which"] == which)
                & (acc["scorer"] == o["model"])
                & (acc["labelling"] == lab)
                & (acc["subset"] == sub)
            ]
        else:
            new = acc[
                (acc["arm"] == "R")
                & (acc["which"] == o["which"])
                & (acc["scorer"] == o["model"])
                & (acc["subset"] == "all, registered units")
            ]
        assert len(new) == 1, (arm, o.to_dict())
        n = new.iloc[0]
        assert int(n["n_pairs"]) == int(o["n_pairs"]) and int(n["n_units"]) == int(o["n_units"])
        fields = ["mean", "ci_low", "ci_high"] + (["p_vs_chance"] if np.isfinite(n["p_vs_chance"]) else [])
        worst = max(worst, max(abs(float(n[f]) - float(o[f])) for f in fields))
    print(f"  arm {arm}: {len(old)} registered rows, max abs difference {worst:.2e}")

print(
    "\nREVIEW CHECK (arm M): all pairs under the review's units, and 'designed without the 6 v2 constructs'"
)
chk = acc[
    (acc["arm"] == "M")
    & acc["subset"].isin(
        [
            "all, registered units",
            "all, cluster units + cross-strata same protein (review)",
            "all, corrected units",
            "designed",
            "design",
            "natural_construct, v2 names only",
        ]
    )
]
print(
    chk[["scorer", "labelling", "subset", "n_pairs", "n_units", "mean", "ci_low", "ci_high"]]
    .round(4)
    .to_string(index=False)
)

# counts
pairs_any = analysis.pair_table(items).reset_index(drop=True)
subsets = {
    "test": set(wt.loc[wt["split"] == "test", "domain"]),
    "dev": set(wt.loc[wt["split"] == "dev", "domain"]),
    "tool_arm": set(pt["domain"]),
    "retest": set(pr["domain"]),
}
cnt = []
wt_i = wt.set_index("domain")
for name, doms in subsets.items():
    w = wt_i.loc[sorted(doms)]
    npairs = pairs_any[pairs_any["domain"].isin(doms)].groupby("domain").size()
    for lab, col, ucol, values in (
        ("registered", "stratum", "unit", ("natural", "designed")),
        ("corrected", "provenance", "unit_corrected", provenance.PROVENANCE_CLASSES),
    ):
        for v in values:
            g = w[w[col] == v]
            cnt.append(
                {
                    "subset": name,
                    "labelling": lab,
                    "stratum": v,
                    "n_domains": len(g),
                    "n_pairs": int(npairs.reindex(g.index).sum()),
                    "n_units": int(g[ucol].nunique()),
                }
            )
    for ucol, lab in (
        ("unit", "registered units"),
        ("unit_cluster", "numeric cluster for every domain"),
        ("unit_r97", "+ cross-strata same protein (review)"),
        ("unit_corrected", "corrected units"),
    ):
        cnt.append(
            {
                "subset": name,
                "labelling": "all",
                "stratum": lab,
                "n_domains": len(w),
                "n_pairs": int(npairs.sum()),
                "n_units": int(w[ucol].nunique()),
            }
        )
cnt = pd.DataFrame(cnt)
print("\nCOUNTS (domains, pairs, units)")
print(cnt.to_string(index=False))

print("\nPROVENANCE BY SPLIT")
print(pd.crosstab([wt["split"], wt["stratum"]], wt["provenance"]).to_string())
print("\nDOMAINS WHOSE PROVENANCE DIFFERS FROM THE REGISTERED STRATUM")
odd = wt[
    ~(
        ((wt["stratum"] == "natural") & (wt["provenance"] == "natural"))
        | ((wt["stratum"] == "designed") & (wt["provenance"] == "design"))
    )
]
print(
    odd[["domain", "split", "stratum", "provenance", "pdb_entry", "wt_cluster", "unit_corrected"]].to_string(
        index=False
    )
)
print("\nUNITS WITH MORE THAN ONE DOMAIN (dev + test)")
print(shared.drop(columns=["registered_unit"]).to_string(index=False))
print("\nIDENTITY >= 0.40 BETWEEN DOMAINS OF DIFFERENT CORRECTED UNITS, at least one not a design (top 20)")
nd = idt[
    ~idt["same_corrected_unit"] & ~((idt["provenance_a"] == "design") & (idt["provenance_b"] == "design"))
]
print(nd.head(20).round(3).to_string(index=False))
print(
    "design-design pairs at >= 0.50 identity (registered as separate units, kept separate):",
    int(
        (
            (idt["provenance_a"] == "design")
            & (idt["provenance_b"] == "design")
            & (idt["identity_over_shorter"] >= 0.5)
        ).sum()
    ),
)

print("\nACCURACY BY STRATUM (arms M, L, T; R averaged replicate)")
show = acc[(acc["which"].isin(["rep1", "avg", "-"]))]
print(
    show[
        [
            "arm",
            "which",
            "scorer",
            "labelling",
            "subset",
            "n_domains",
            "n_pairs",
            "n_units",
            "mean",
            "ci_low",
            "ci_high",
            "p_text",
        ]
    ]
    .round(3)
    .to_string(index=False)
)

out = pathlib.Path(args.out_prefix)
out.parent.mkdir(parents=True, exist_ok=True)
wt["in_tool_arm"] = wt["domain"].isin(subsets["tool_arm"])
wt["in_retest"] = wt["domain"].isin(subsets["retest"])
wt.drop(columns=["seq"]).rename(columns={"unit": "registered_unit", "stratum": "registered_stratum"}).to_csv(
    f"{out}_provenance.csv", index=False
)
shared.to_csv(f"{out}_shared_units.csv", index=False)
idt.to_csv(f"{out}_identity_pairs.csv", index=False)
acc.to_csv(f"{out}_accuracy.csv", index=False)
cnt.to_csv(f"{out}_counts.csv", index=False)
print("\nwrote", f"{out}_*.csv")
