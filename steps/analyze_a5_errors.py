"""Exploratory A5 (descriptive only): where do the Claude models make their pair mistakes?

Usage: analyze_a5_errors.py <a1_item_pfold.csv> <a1_pair_scores.csv> <baselines_folder> <out_prefix>
Cells (introduced residue class, chain-end distance, length tertile, composition entropy tertile) were fixed before
looking at accuracy. No tests: cells are small and many; treat a difference below about 0.1 as noise.
"""

from __future__ import annotations

import os
import pathlib
import sys
from collections import Counter

import numpy as np
import pandas as pd

ITEMS = "items_v3"  # the frozen item folder (PROTOCOL.md section 2), for the wild-type sequences
AA_CLASS = {
    **dict.fromkeys("AVILMFWC", "hydrophobic"),
    **dict.fromkeys("STNQYH", "polar"),
    **dict.fromkeys("DEKR", "charged"),
    "G": "glycine",
    "P": "proline",
}


def entropy_bits(seq: str) -> float:
    """Shannon entropy of the amino-acid composition of a sequence, in bits (max log2(20) = 4.32)."""
    counts = np.array(list(Counter(seq).values()), float)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def end_distance(mutation: str, length: int) -> int:
    """Residues between the substituted position and the nearer chain end (0 = first or last residue)."""
    pos = int(mutation[1:-1])
    if not 1 <= pos <= length:
        raise ValueError(f"{mutation} outside a chain of {length}")
    return min(pos - 1, length - pos)


def tertile(values: pd.Series) -> pd.Series:
    """'low' / 'mid' / 'high' by the tertiles of the values (one value per domain)."""
    q1, q2 = np.quantile(values, [1 / 3, 2 / 3])
    return pd.Series(np.where(values <= q1, "low", np.where(values <= q2, "mid", "high")), index=values.index)


def main() -> None:
    from foldrecall import stats

    pf_path, ps_path, base_dir, out_prefix = sys.argv[1:5]
    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    pf = pd.read_csv(pf_path)
    ps = pd.read_csv(ps_path)
    items = pd.read_csv(runs / ITEMS / "items_private.csv")
    wt_seq = items[items["kind"] == "wt"].set_index("domain")["seq"]
    by_id = pf.set_index("item_id")
    base = pd.read_csv(runs / base_dir / "baselines.csv").set_index("item_id")

    ps["mut_tol"] = ps["id_tol"].map(by_id["mutation"])
    ps["mut_brk"] = ps["id_brk"].map(by_id["mutation"])
    ps["length"] = ps["id_tol"].map(by_id["length"]).astype(int)
    assert (ps["mut_tol"].str[-1] == ps["mut_brk"].str[-1]).all(), "pairs must share the introduced residue"
    ps["aa_class"] = ps["mut_tol"].str[-1].map(AA_CLASS)
    d_tol = [end_distance(m, n) for m, n in zip(ps["mut_tol"], ps["length"], strict=True)]
    d_brk = [end_distance(m, n) for m, n in zip(ps["mut_brk"], ps["length"], strict=True)]
    ps["tolerated_nearer_end"] = np.select(
        [np.less(d_tol, d_brk), np.greater(d_tol, d_brk)], ["yes", "no"], "equal"
    )
    dom = pd.DataFrame({"domain": ps["domain"].unique()})
    dom["length"] = dom["domain"].map(wt_seq).str.len()
    dom["entropy"] = dom["domain"].map(wt_seq).map(entropy_bits)
    dom["length_tertile"] = tertile(dom["length"])
    dom["entropy_tertile"] = tertile(dom["entropy"])
    ps = ps.merge(dom[["domain", "length_tertile", "entropy_tertile"]], on="domain", validate="many_to_one")
    t = ps["id_tol"].map(base["esm2_pll"]).to_numpy()
    b = ps["id_brk"].map(base["esm2_pll"]).to_numpy()
    ps["score_esm2"] = stats.pair_scores(t, b)

    methods = {
        "fable_M": "score_fable_M",
        "opus_M": "score_opus_M",
        "sonnet_M": "score_sonnet_M",
        "all6": "score_all6",
        "esm2_pll": "score_esm2",
    }
    rows = []
    for factor in ("aa_class", "tolerated_nearer_end", "length_tertile", "entropy_tertile"):
        for level, g in ps.groupby(factor):
            row = {"factor": factor, "level": level, "n_pairs": len(g), "n_units": g["unit"].nunique()}
            for name, col in methods.items():
                row[name] = stats.unit_means(g[col].to_numpy(), g["unit"].to_numpy())[1]
            rows.append(row)
    res = pd.DataFrame(rows)
    cuts = {
        "length": np.quantile(dom["length"], [1 / 3, 2 / 3]).round(1).tolist(),
        "entropy_bits": np.quantile(dom["entropy"], [1 / 3, 2 / 3]).round(3).tolist(),
    }
    pd.set_option("display.width", 250)
    print("A5 (EXPLORATORY, descriptive): pair accuracy by cell; tertile cut points", cuts)
    print(res.round(3).to_string(index=False))
    out = pathlib.Path(out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(f"{out}_errors.csv", index=False)
    print("wrote", f"{out}_errors.csv (EXPLORATORY)")


if __name__ == "__main__":
    main()
