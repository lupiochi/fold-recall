"""Recognition probe (arm P): does a model name the PDB entry of a test domain, and score better on those.

    python scripts/analyze_probe.py <probe_responses.jsonl> <items_folder> <arm_M_prefix> <out_prefix>

Recognised = the stated PDB ID equals the true one (strict, a lower bound). Arm M pair accuracy is compared on
recognised and not-recognised natural domains of the SAME model: difference of per-domain means,
label-permutation test over domains (one per homology cluster), 200,000 draws, +1 corrected. Writes
<out_prefix>_recognition*.csv and the same tables with suffix _corrected (truth from
`foldrecall.provenance.pdb_entry`).
"""

import os
import pathlib
import sys

import numpy as np
import pandas as pd

from foldrecall import analysis, provenance

resp_path, items_dir, prefix_m, out_prefix = sys.argv[1:5]
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
items = pd.read_csv(R / items_dir / "items_private.csv")
pub = pd.read_csv(R / items_dir / "items_public.csv")
resp = analysis.load_responses(resp_path, dict(zip(pub["item_id"], pub["length"], strict=True)))
resp = resp[resp["kind"] == "probe"]
wt = items[(items["split"] == "test") & (items["kind"] == "wt")].set_index("item_id")
pairs = pd.read_csv(f"{prefix_m}_pair_scores.csv")
rng = np.random.default_rng(0)
pd.set_option("display.width", 250)


def perm_split(acc: np.ndarray, lab: np.ndarray, gen: np.random.Generator, n_mc: int = 200_000):
    """Difference of means (recognised minus not) and its two-sided label-permutation p, +1 corrected.
    Needs at least 2 domains in each group (otherwise nan, nan and the generator is not used)."""
    a1, a0 = acc[lab], acc[~lab]
    if len(a1) < 2 or len(a0) < 2:
        return float("nan"), float("nan")
    obs = a1.mean() - a0.mean()
    count = 0
    for _ in range(n_mc // 20_000):
        idx = np.argsort(gen.random((20_000, len(lab))), axis=1)
        perm = lab[idx]
        d = (acc * perm).sum(1) / perm.sum(1) - (acc * ~perm).sum(1) / (~perm).sum(1)
        count += int(np.count_nonzero(np.abs(d) >= abs(obs) - 1e-12))
    return obs, (1 + count) / (1 + n_mc)


rows, perm_rows, rec_tables = [], [], []
for model, g in resp.groupby("model"):
    g = g.set_index("item_id")
    recs = []
    for item_id, r in wt.iterrows():
        probe = g.loc[item_id, "probe"] if item_id in g.index else None
        truth = r["domain"].split(".")[0].upper() if r["stratum"] == "natural" else None
        stated = (probe.pdb_id or "").upper() if probe is not None and probe.pdb_ok else ""
        recs.append(
            {
                "domain": r["domain"],
                "stratum": r["stratum"],
                "recognised": bool(truth and stated == truth),
                "stated_pdb": stated,
                "named_pdb": bool(stated),
                "confidence": getattr(probe, "confidence", None),
                "parsed": bool(probe is not None and probe.ok),
            }
        )
    rec = pd.DataFrame(recs)
    rec["model"] = model
    rec_tables.append(rec)
    nat = rec[rec["stratum"] == "natural"]
    des = rec[rec["stratum"] == "designed"]
    rows.append(
        {
            "model": model,
            "natural_n": len(nat),
            "natural_recognised": int(nat["recognised"].sum()),
            "natural_wrong_pdb": int((nat["named_pdb"] & ~nat["recognised"]).sum()),
            "designed_n": len(des),
            "designed_pdb_named": int(des["named_pdb"].sum()),
            "probe_parsed": f"{int(rec['parsed'].sum())}/{len(rec)}",
            "cost_usd": float(g["cost_usd"].sum()),
        }
    )
    # accuracy per natural domain in arm M for this model
    col = f"score_{model}"
    pm = pairs[pairs["stratum"] == "natural"].groupby("domain")[col].mean()
    nat = nat.assign(acc=nat["domain"].map(pm))
    lab = nat["recognised"].to_numpy()
    acc = nat["acc"].to_numpy()
    obs, p = perm_split(acc, lab, rng)
    a1, a0 = acc[lab], acc[~lab]
    perm_rows.append(
        {
            "model": model,
            "n_recognised": len(a1),
            "n_not": len(a0),
            "acc_recognised": float(a1.mean()) if len(a1) else float("nan"),
            "acc_not": float(a0.mean()) if len(a0) else float("nan"),
            "diff": obs,
            "p_perm": p,
        }
    )
print("RECOGNITION (strict: stated PDB ID equals the true one)")
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\nACCURACY (arm M) on recognised vs not-recognised natural domains, same model")
print(pd.DataFrame(perm_rows).round(3).to_string(index=False))
pd.concat(rec_tables).to_csv(f"{out_prefix}_recognition.csv", index=False)
pd.DataFrame(rows).to_csv(f"{out_prefix}_recognition_summary.csv", index=False)
pd.DataFrame(perm_rows).to_csv(f"{out_prefix}_recognition_split.csv", index=False)

# corrected truth (provenance map)
rng_c = np.random.default_rng(0)
acc_dom = pairs.groupby("domain")[[c for c in pairs.columns if c.startswith("score_")]].mean()
crec = pd.concat(rec_tables, ignore_index=True)
crec["provenance"] = crec["domain"].map(provenance.provenance)
crec["true_pdb"] = crec["domain"].map(provenance.pdb_entry)
crec["recognised_corrected"] = [
    isinstance(t, str) and s == t for t, s in zip(crec["true_pdb"], crec["stated_pdb"], strict=True)
]
crec["named_rocklin_entry"] = crec["stated_pdb"].isin(provenance.ROCKLIN_DESIGN_ENTRIES)
crec["acc_armM"] = [acc_dom.loc[d, f"score_{m}"] for d, m in zip(crec["domain"], crec["model"], strict=True)]


def summary_row(model: str, label: str, g: pd.DataFrame) -> dict:
    named = g.loc[g["named_rocklin_entry"], "stated_pdb"].value_counts().sort_index()
    return {
        "model": model,
        "provenance": label,
        "n_domains": len(g),
        "with_pdb_entry": int(g["true_pdb"].notna().sum()),
        "recognised_corrected": int(g["recognised_corrected"].sum()),
        "recognised_registered": int(g["recognised"].sum()),
        "named_any_pdb": int(g["named_pdb"].sum()),
        "named_wrong_pdb": int((g["named_pdb"] & ~g["recognised_corrected"]).sum()),
        "named_rocklin_entry": int(g["named_rocklin_entry"].sum()),
        "rocklin_entries_named": ", ".join(f"{k} x{v}" for k, v in named.items()),
    }


srows = []
for model, g in crec.groupby("model"):
    for cls in provenance.PROVENANCE_CLASSES:
        srows.append(summary_row(model, cls, g[g["provenance"] == cls]))
    srows.append(summary_row(model, "registered natural (50)", g[g["stratum"] == "natural"]))
    srows.append(summary_row(model, "registered designed (50)", g[g["stratum"] == "designed"]))
    srows.append(summary_row(model, "all (100)", g))
summ = pd.DataFrame(srows)

prow = []
for model, g in crec.groupby("model"):
    for label, sub in (
        ("every test domain with a PDB entry", g[g["true_pdb"].notna()]),
        ("provenance natural only", g[g["provenance"] == "natural"]),
    ):
        lab = sub["recognised_corrected"].to_numpy(dtype=bool)
        acc = sub["acc_armM"].to_numpy(dtype=float)
        obs, p = perm_split(acc, lab, rng_c)
        prow.append(
            {
                "model": model,
                "domains": label,
                "n_domains": len(sub),
                "n_recognised": int(lab.sum()),
                "n_not": int((~lab).sum()),
                "acc_recognised": float(acc[lab].mean()) if lab.any() else float("nan"),
                "acc_not": float(acc[~lab].mean()) if (~lab).any() else float("nan"),
                "diff": obs,
                "p_perm": p,
                "recognised_domains": ", ".join(sub.loc[sub["recognised_corrected"], "domain"]),
            }
        )
split_c = pd.DataFrame(prow)

print("\nCORRECTED RECOGNITION (truth from the provenance map), by provenance class")
print(summ.to_string(index=False))
print(
    "\nCORRECTED SPLIT: arm M accuracy on recognised vs not-recognised domains (exploratory re-run of the registered"
    " split)"
)
print(split_c.drop(columns=["recognised_domains"]).round(3).to_string(index=False))
newly = crec[crec["recognised_corrected"] & ~crec["recognised"]]
print("\nrecognised under the corrected truth but not under the registered one:")
print(newly[["model", "domain", "stratum", "provenance", "true_pdb", "stated_pdb"]].to_string(index=False))
lost = crec[~crec["recognised_corrected"] & crec["recognised"]]
print("recognised under the registered truth but not under the corrected one:", len(lost))
crec.to_csv(f"{out_prefix}_recognition_corrected.csv", index=False)
summ.to_csv(f"{out_prefix}_recognition_summary_corrected.csv", index=False)
split_c.to_csv(f"{out_prefix}_recognition_split_corrected.csv", index=False)
