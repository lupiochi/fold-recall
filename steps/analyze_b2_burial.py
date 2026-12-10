"""Exploratory burial analysis (B2, not registered): how much pair accuracy a plain burial rule explains.

Usage: analyze_b2_burial.py <a1_item_pfold.csv> <items_folder> <baselines_folder> <out_prefix>
                            [--pair-scores a1_pair_scores.csv] [--strata strata_provenance.csv]
Needs Biopython (Bio.PDB.SASA) and $FOLDRECALL_DATA / $FOLDRECALL_RUNS; no API call; writes <prefix>_*.csv.
Rule: the more buried mutated position (lower RSA, wild-type AlphaFold model) is the broken one; a pair
with an unscorable position scores 0.5 and is counted. Statistics as PROTOCOL.md section 6.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re

import numpy as np
import pandas as pd

N_BOOT, SEED = 10000, 0
PROBE, N_POINTS = 1.40, 100  # Shrake-Rupley probe radius (Angstrom) and points per atom
MIN_UNITS = 10  # a bin with fewer units is reported but marked too small to read
# Theoretical maximum accessible surface per residue type, Angstrom^2 (Tien et al. 2013; Biopython's "Wilke" table).
MAX_ASA = {
    "A": 129.0,
    "R": 274.0,
    "N": 195.0,
    "D": 193.0,
    "C": 167.0,
    "Q": 225.0,
    "E": 223.0,
    "G": 104.0,
    "H": 224.0,
    "I": 197.0,
    "L": 201.0,
    "K": 236.0,
    "M": 224.0,
    "F": 240.0,
    "P": 159.0,
    "S": 155.0,
    "T": 172.0,
    "W": 285.0,
    "Y": 263.0,
    "V": 174.0,
}
HYDROPHOBIC = frozenset("AVILMFWC")
POLAR_OR_CHARGED = frozenset("STNQYH") | frozenset("DEKR")
MUTATION = re.compile(r"^([A-Z])(\d+)([A-Z])$")

LLM_SETS = ("fable_M", "fable_L", "opus_M", "opus_L", "sonnet_M", "sonnet_L")
FAMILY = LLM_SETS + ("esm2_pll",)  # the two Holm families of 7
DESCRIPTIVE = ("all6", "esmfold_plddt", "wt_hydrophobic")
RULE = "burial_rule"
LABEL = {
    "burial_rule": "burial rule (needs the structure)",
    "fable_M": "Fable 5.2, effort high",
    "fable_L": "Fable 5.2, effort low",
    "opus_M": "Opus 5.5, effort high",
    "opus_L": "Opus 5.5, effort low",
    "sonnet_M": "Sonnet 5.5, effort high",
    "sonnet_L": "Sonnet 5.5, effort low",
    "all6": "mean of the six Claude answers (A1)",
    "esm2_pll": "ESM-2 650M pseudo-likelihood (variant only)",
    "esmfold_plddt": "ESMFold mean pLDDT (variant only)",
    "wt_hydrophobic": "wild-type-hydrophobic rule (needs the wild type)",
    "dg": "measured dG (the data)",
}
STRATA = (("all", None), ("natural", "natural"), ("design", "design"))
NOTE = "EXPLORATORY (B2, not registered)"


def parse_mutation(text: str) -> tuple[str, int, str]:
    """'L12Y' -> ('L', 12, 'Y'); the position is 1-based in the wild type. Anything else is an error."""
    m = MUTATION.match(str(text))
    if m is None:
        raise ValueError(f"not a single substitution: {text!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def hydrophobic_to_polar(wt: str, new: str) -> bool:
    """True when a hydrophobic wild-type residue (AVILMFWC) is replaced by a polar or charged one (STNQYH, DEKR)."""
    return wt in HYDROPHOBIC and new in POLAR_OR_CHARGED


def chain_sasa(path) -> tuple[str, np.ndarray]:
    """One-letter sequence and per-residue solvent-accessible surface (Angstrom^2) of the single protein chain of
    model 1, heavy atoms only. The residues are exactly those structure.load_backbone reads, in the same order."""
    from Bio.PDB.SASA import ShrakeRupley

    from foldrecall import structure

    residues = structure._read_chain(path)
    model = residues[0].get_parent().get_parent()
    for res in model.get_residues():
        for atom in [a for a in res if a.element in ("H", "D")]:
            res.detach_child(atom.get_id())
    ShrakeRupley(probe_radius=PROBE, n_points=N_POINTS).compute(model, level="R")
    seq = "".join(structure.THREE_TO_ONE.get(r.get_resname(), "X") for r in residues)
    return seq, np.array([float(r.sasa) for r in residues])


def position_record(
    mutation: str, wt_seq: str, chain_seq: str, sasa, ss3: str, wt_offset: int = 0, cropped_from: int = 0
) -> dict:
    """RSA, secondary structure and checks for one mutated position.

    chain_seq / sasa: the whole structure chain; ss3: the 3-state string of the backbone that load_backbone aligned
    to the wild type, whose residue k is wild-type position wt_offset + k + 1 and chain residue cropped_from + k.
    `status` is 'ok' or the reason the position cannot be scored."""
    wt, pos, new = parse_mutation(mutation)
    rec = {
        "mut_wt": wt,
        "pos": pos,
        "mut_new": new,
        "wt_residue": "",
        "struct_residue": "",
        "sasa": np.nan,
        "rsa": np.nan,
        "ss3": "",
        "h2p": hydrophobic_to_polar(wt, new),
        "status": "ok",
    }
    if not 1 <= pos <= len(wt_seq):
        rec["status"] = "position outside the wild-type sequence"
        return rec
    rec["wt_residue"] = wt_seq[pos - 1]
    if wt_seq[pos - 1] != wt:
        rec["status"] = "mutation names a residue that is not the wild type's"
        return rec
    k = pos - 1 - wt_offset
    if not 0 <= k < len(ss3):
        rec["status"] = "position not covered by the structure"
        return rec
    j = cropped_from + k
    rec["struct_residue"] = chain_seq[j]
    rec["ss3"] = ss3[k]
    if chain_seq[j] != wt:
        rec["status"] = "structure residue differs from the wild-type residue"
        return rec
    if wt not in MAX_ASA:
        rec["status"] = "residue type without a maximum surface"
        return rec
    rec["sasa"] = float(sasa[j])
    rec["rsa"] = float(sasa[j]) / MAX_ASA[wt]
    return rec


def burial_rule_scores(rsa_tol, rsa_brk) -> np.ndarray:
    """1 when the tolerated position is the more exposed (higher RSA), 0.5 on equal RSA or a missing value, else 0."""
    t, b = np.asarray(rsa_tol, float), np.asarray(rsa_brk, float)
    out = np.where(t > b, 1.0, np.where(t < b, 0.0, 0.5))
    return np.where(np.isnan(t) | np.isnan(b), 0.5, out)


def rule_status(gap) -> np.ndarray:
    """'right' (gap > 0), 'wrong' (gap < 0), 'tie' (gap == 0), 'unscorable' (missing). gap = RSA tol - RSA brk."""
    g = np.asarray(gap, float)
    return np.select([np.isnan(g), g > 0, g < 0], ["unscorable", "right", "wrong"], "tie")


def gap_tertiles(gap) -> tuple[np.ndarray, list[float]]:
    """'low' / 'mid' / 'high' by the tertiles of the scorable gaps (<= first cut, <= second cut, above), and
    'unscorable' for a missing gap; also the two cut points."""
    g = np.asarray(gap, float)
    ok = ~np.isnan(g)
    if not ok.any():
        return np.full(len(g), "unscorable", dtype=object), [float("nan"), float("nan")]
    q1, q2 = np.quantile(g[ok], [1 / 3, 2 / 3])
    lab = np.where(g <= q1, "low", np.where(g <= q2, "mid", "high")).astype(object)
    lab[~ok] = "unscorable"
    return lab, [float(q1), float(q2)]


def h2p_pattern(h2p_brk, h2p_tol) -> np.ndarray:
    """Which position of a pair is a hydrophobic to polar/charged substitution: 'broken only', 'tolerated only',
    'both', 'neither'."""
    b, t = np.asarray(h2p_brk, bool), np.asarray(h2p_tol, bool)
    return np.select([b & t, b, t], ["both", "broken only", "tolerated only"], "neither")


def subset_difference(
    values, units, mask, n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05
) -> dict:
    """Unit-weighted mean of `values` on the pairs in `mask` minus that on the other pairs, with a percentile
    interval from one bootstrap over ALL units (a drawn unit brings its pairs of both kinds). A unit counts in a
    subset's mean once, by the mean of its pairs in that subset. A resample with no pair of one kind is left out of the
    interval and counted (`n_boot_empty`)."""
    v = np.asarray(values, float)
    m = np.asarray(mask, bool)
    labels, inv = np.unique(np.asarray(units), return_inverse=True)
    k = len(labels)

    def per_unit(sel):
        n = np.bincount(inv[sel], minlength=k)
        s = np.bincount(inv[sel], weights=v[sel], minlength=k)
        return np.divide(s, n, out=np.zeros(k), where=n > 0), n > 0

    ma, ha = per_unit(m)
    mb, hb = per_unit(~m)
    if not ha.any() or not hb.any():
        nan = float("nan")
        return {
            "mean_in": nan,
            "mean_out": nan,
            "diff": nan,
            "ci_low": nan,
            "ci_high": nan,
            "n_units_in": int(ha.sum()),
            "n_units_out": int(hb.sum()),
            "n_boot_empty": 0,
        }
    point_a, point_b = ma[ha].mean(), mb[hb].mean()
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for start in range(0, n_boot, 2000):
        r = min(2000, n_boot - start)
        draws = rng.integers(0, k, size=(r, k))
        w = np.zeros((r, k))
        np.add.at(w, (np.repeat(np.arange(r), k), draws.ravel()), 1.0)
        wa, wb = w * ha, w * hb
        with np.errstate(invalid="ignore", divide="ignore"):
            diffs[start : start + r] = (wa @ ma) / wa.sum(axis=1) - (wb @ mb) / wb.sum(axis=1)
    ok = np.isfinite(diffs)
    lo, hi = np.quantile(diffs[ok], [alpha / 2, 1 - alpha / 2])
    return {
        "mean_in": float(point_a),
        "mean_out": float(point_b),
        "diff": float(point_a - point_b),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_units_in": int(ha.sum()),
        "n_units_out": int(hb.sum()),
        "n_boot_empty": int((~ok).sum()),
    }


def spearman(x, y) -> float:
    """Spearman rho (average ranks for ties) over the finite pairs; nan with fewer than 3 or a constant variable."""
    from scipy.stats import rankdata

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def summary_or_empty(values, units) -> dict:
    """stats.summary_row, or a row of NaN with n 0 when there are no values (an empty bin is reported, not an
    error)."""
    from foldrecall import stats

    if len(np.asarray(values)) == 0:
        keys = ("mean", "ci_low", "ci_high", "unit_min", "unit_q1", "unit_median", "unit_q3", "unit_max")
        return {"n_pairs": 0, "n_units": 0, **dict.fromkeys(keys, float("nan"))}
    return stats.summary_row(values, units, n_boot=N_BOOT, seed=SEED)


def spread(values) -> dict:
    """n, mean, min, quartiles and max of the finite values (never a bare mean)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "min": np.nan,
            "q1": np.nan,
            "median": np.nan,
            "q3": np.nan,
            "max": np.nan,
        }
    q = np.quantile(v, [0, 0.25, 0.5, 0.75, 1])
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "min": float(q[0]),
        "q1": float(q[1]),
        "median": float(q[2]),
        "q3": float(q[3]),
        "max": float(q[4]),
    }


def same_label_concordance(frame: pd.DataFrame, score: str, x: str = "rsa") -> pd.DataFrame:
    """For each domain and label (broken / tolerated): its two variants compared on `score` and on `x`. 1 when the
    variant with the higher x has the higher score, 0 when the lower, 0.5 when either variable ties or is missing.
    One row per (domain, kind) with exactly two items."""
    rows = []
    for (dom, kind), g in frame.groupby(["domain", "kind"], sort=True):
        if len(g) != 2:
            continue
        s, r = g[score].to_numpy(float), g[x].to_numpy(float)
        if np.isnan(s).any() or np.isnan(r).any() or s[0] == s[1] or r[0] == r[1]:
            val = 0.5
        else:
            val = 1.0 if (s[0] > s[1]) == (r[0] > r[1]) else 0.0
        rows.append({"domain": dom, "kind": kind, "unit": g["unit"].iloc[0], "concordant": val})
    return pd.DataFrame(rows)


def main() -> None:
    from foldrecall import analysis, provenance, stats, structure

    ap = argparse.ArgumentParser()
    ap.add_argument("item_pfold")
    ap.add_argument("items")
    ap.add_argument("baselines")
    ap.add_argument("out_prefix")
    ap.add_argument(
        "--pair-scores", default="", help="a1_pair_scores.csv: the six answer sets must reproduce it"
    )
    ap.add_argument(
        "--strata", default="", help="strata_provenance.csv: units and provenance must agree with it"
    )
    args = ap.parse_args()
    runs = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
    data = pathlib.Path(os.environ["FOLDRECALL_DATA"])
    root = data / "AlphaFold_model_PDBs"
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)

    pf = pd.read_csv(args.item_pfold)
    items = pd.read_csv(runs / args.items / "items_private.csv")
    test = items[items["split"] == "test"]
    wt_seq = test[test["kind"] == "wt"].set_index("domain")["seq"]
    seq_by_item = test.set_index("item_id")["seq"]
    base = pd.read_csv(runs / args.baselines / "baselines.csv").set_index("item_id")
    clusters = pd.read_csv(data / "Single_DMS_list.csv", usecols=["name", "WT_cluster"], dtype=str)
    clusters = clusters.set_index("name")["WT_cluster"]
    assert len(pf) == 400 and set(pf["kind"]) == {"broken", "tolerated"}, (
        "expected the 400 test variant items"
    )
    assert pf["item_id"].isin(seq_by_item.index).all()

    # corrected units and provenance (foldrecall.provenance), checked against the strata table if given
    doms = sorted(pf["domain"].unique())
    unit_cor = provenance.merged_units(doms, [clusters[d] for d in doms])
    pf["unit"] = pf["domain"].map(unit_cor)
    pf["provenance"] = pf["domain"].map(provenance.provenance)
    if args.strata:
        sp = pd.read_csv(args.strata).set_index("domain")
        assert (pf["unit"] == pf["domain"].map(sp["unit_corrected"])).all(), (
            "units differ from the strata table"
        )
        assert (pf["provenance"] == pf["domain"].map(sp["provenance"])).all()
        print(f"corrected units and provenance agree with {args.strata}")
    n_units = pf["unit"].nunique()
    print(
        f"{len(pf)} items, {pf['domain'].nunique()} domains, {n_units} corrected units; provenance (domains):",
        pf.drop_duplicates("domain")["provenance"].value_counts().to_dict(),
    )

    # variant sequences must be the wild type with the stated substitution
    for _, it in pf.iterrows():
        wt, pos, new = parse_mutation(it["mutation"])
        w = wt_seq[it["domain"]]
        assert w[pos - 1] == wt and seq_by_item[it["item_id"]] == w[: pos - 1] + new + w[pos:], it["item_id"]

    # RSA, secondary structure, checks: one record per variant item, failures kept with their reason
    recs = []
    struct_rows = []
    for dom, g in pf.groupby("domain", sort=True):
        seq = wt_seq[dom]
        path = structure.find_structure(dom, root)
        ctx, why = None, ""
        if path is None:
            why = "no structure file for the domain"
        else:
            try:
                bb = structure.load_backbone(path, seq)
                ss3 = structure.secondary_structure(bb)
                chain_seq, sasa = chain_sasa(path)
                if chain_seq[bb.cropped_from : bb.cropped_from + len(bb)] != bb.seq:
                    raise ValueError("SASA chain and backbone chain differ")
                ctx = (chain_seq, sasa, ss3, bb.wt_offset, bb.cropped_from)
                struct_rows.append(
                    {
                        "domain": dom,
                        "match": bb.match,
                        "structure_length": len(chain_seq),
                        "wt_length": len(seq),
                        "wt_offset": bb.wt_offset,
                        "cropped_from": bb.cropped_from,
                    }
                )
            except Exception as err:  # any failure is kept as the reason of every position of the domain
                why = f"structure not usable: {type(err).__name__}: {err}"[:200]
        for _, it in g.iterrows():
            if ctx is None:
                wt, pos, new = parse_mutation(it["mutation"])
                rec = {
                    "mut_wt": wt,
                    "pos": pos,
                    "mut_new": new,
                    "wt_residue": seq[pos - 1],
                    "struct_residue": "",
                    "sasa": np.nan,
                    "rsa": np.nan,
                    "ss3": "",
                    "h2p": hydrophobic_to_polar(wt, new),
                    "status": why,
                }
            else:
                rec = position_record(it["mutation"], seq, *ctx)
            recs.append(
                {
                    "item_id": it["item_id"],
                    "pair_id": it["pair_id"],
                    "domain": dom,
                    "unit": it["unit"],
                    "provenance": it["provenance"],
                    "kind": it["kind"],
                    "mutation": it["mutation"],
                    "dg": it["dg"],
                    **rec,
                }
            )
    pos_df = pd.DataFrame(recs)
    sdf = pd.DataFrame(struct_rows)
    print(
        "\nstructures:",
        sdf["match"].value_counts().to_dict() if len(sdf) else {},
        f"({len(sdf)} of {len(doms)} usable)",
    )
    bad = pos_df[pos_df["status"] != "ok"]
    print(
        f"positions scored: {int((pos_df['status'] == 'ok').sum())} of {len(pos_df)}; not scored: {len(bad)}"
    )
    if len(bad):
        print(bad.groupby("status").size().to_string())
        print(
            bad[
                ["item_id", "domain", "kind", "mutation", "wt_residue", "struct_residue", "status"]
            ].to_string(index=False)
        )

    # item scores of every method
    item = pos_df.set_index("item_id")
    pfi = pf.set_index("item_id")
    for s in LLM_SETS + ("all6",):
        item[s] = pfi[f"p_{s}"]
    for c in ("esm2_pll", "esmfold_plddt", "wt_hydrophobic"):
        item[c] = base[c].reindex(item.index)
        assert item[c].notna().all(), f"baselines.csv lacks {c} for some test variant"
    item[RULE] = item["rsa"]

    # pair table
    pairs = analysis.pair_table(
        test[test["kind"].isin(["broken", "tolerated"])].assign(unit=lambda x: x["domain"].map(unit_cor))
    )
    pairs = pairs[["pair_id", "domain", "unit", "id_tol", "id_brk"]].copy()
    pairs["provenance"] = pairs["domain"].map(provenance.provenance)
    ids, units = pairs["pair_id"], pairs["unit"].to_numpy()
    scores = {m: analysis.score_pairs(pairs, item[m]) for m in (RULE,) + FAMILY + DESCRIPTIVE}
    n_missing = {m: analysis.n_missing(pairs, item[m]) for m in scores}
    if args.pair_scores:
        ref = pd.read_csv(args.pair_scores).set_index("pair_id").loc[ids]
        for s in LLM_SETS + ("all6",):
            assert np.array_equal(ref[f"score_{s}"].to_numpy(), scores[s]), (
                f"{s} does not reproduce {args.pair_scores}"
            )
        print(f"the six answer sets and their mean reproduce {args.pair_scores}")
    rt, rb = (
        pairs["id_tol"].map(item["rsa"]).to_numpy(float),
        pairs["id_brk"].map(item["rsa"]).to_numpy(float),
    )
    assert np.array_equal(burial_rule_scores(rt, rb), scores[RULE])
    pairs["rsa_tol"], pairs["rsa_brk"] = rt, rb
    pairs["gap"] = rt - rb
    pairs["rule_status"] = rule_status(pairs["gap"])
    pairs["gap_tertile"], cuts = gap_tertiles(pairs["gap"])
    pairs["ss_broken"] = pairs["id_brk"].map(item["ss3"]).replace("", "unscorable")
    pairs["ss_tolerated"] = pairs["id_tol"].map(item["ss3"]).replace("", "unscorable")
    pairs["h2p"] = h2p_pattern(pairs["id_brk"].map(item["h2p"]), pairs["id_tol"].map(item["h2p"]))
    for m, s in scores.items():
        pairs[f"score_{m}"] = s
    print(
        f"\npairs {len(pairs)}, units {pairs['unit'].nunique()}; burial rule on the pair:",
        pairs["rule_status"].value_counts().to_dict(),
        "; gap tertile cut points",
        np.round(cuts, 4).tolist(),
    )

    # (1) accuracy of the rule and of every method; rule minus each method
    acc_rows = []
    for m in (RULE,) + FAMILY + DESCRIPTIVE:
        row = stats.summary_row(scores[m], units)
        acc_rows.append(
            {
                "section": "accuracy",
                "method": m,
                "label": LABEL[m],
                **row,
                "ties": int((scores[m] == 0.5).sum()),
                "n_missing_pairs": n_missing[m],
            }
        )
    fam = []
    for m in FAMILY + DESCRIPTIVE:
        d = stats.paired_difference(
            scores[RULE], scores[m], units, ids_a=ids, ids_b=ids, n_boot=N_BOOT, seed=SEED
        )
        fam.append(
            {
                "section": "rule_minus_method",
                "method": m,
                "label": f"burial rule minus {LABEL[m]}",
                "n_pairs": d.n_pairs,
                "n_units": d.n_units,
                "mean": d.diff,
                "ci_low": d.ci_low,
                "ci_high": d.ci_high,
                "unit_q1": float(np.quantile(d.unit_deltas, 0.25)),
                "unit_median": float(np.median(d.unit_deltas)),
                "unit_q3": float(np.quantile(d.unit_deltas, 0.75)),
                "p": d.p if m in FAMILY else np.nan,
                "family": "B2-1 (Holm over 7)" if m in FAMILY else "descriptive (no test)",
            }
        )
    fam = pd.DataFrame(fam)
    in_fam = fam["family"].str.startswith("B2-1")
    fam["p_holm"] = np.nan
    fam.loc[in_fam, "p_holm"] = stats.holm(fam.loc[in_fam, "p"].to_numpy())
    acc = pd.concat([pd.DataFrame(acc_rows), fam], ignore_index=True)
    acc["p_holm_text"] = [analysis.p_text(p, "monte_carlo") if np.isfinite(p) else "" for p in acc["p_holm"]]
    acc["note"] = NOTE + "; corrected units; rule = 'the more buried mutated position is the broken one'"
    print("\n(1) PAIR ACCURACY, 200 pairs, corrected units (EXPLORATORY)")
    print(
        acc[
            [
                "section",
                "method",
                "n_pairs",
                "n_units",
                "mean",
                "ci_low",
                "ci_high",
                "unit_q1",
                "unit_q3",
                "ties",
                "n_missing_pairs",
                "p",
                "p_holm",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    # (2) and (4) accuracy by bin, per provenance stratum
    factors = ("all", "gap_tertile", "rule_status", "ss_broken", "h2p")
    strata_rows = []
    for sname, prov in STRATA:
        sp_mask = np.ones(len(pairs), bool) if prov is None else (pairs["provenance"] == prov).to_numpy()
        for factor in factors:
            levels = ["all"] if factor == "all" else sorted(pairs.loc[sp_mask, factor].unique())
            for level in levels:
                mask = sp_mask & (
                    np.ones(len(pairs), bool) if factor == "all" else (pairs[factor] == level).to_numpy()
                )
                if not mask.any():
                    continue
                for m in (RULE,) + FAMILY + DESCRIPTIVE:
                    if m == RULE and factor == "rule_status":
                        continue  # 1, 0 and 0.5 by construction
                    r = summary_or_empty(scores[m][mask], units[mask])
                    strata_rows.append(
                        {
                            "stratum": sname,
                            "factor": factor,
                            "level": level,
                            "method": m,
                            **r,
                            "too_small": r["n_units"] < MIN_UNITS,
                        }
                    )
    st_df = pd.DataFrame(strata_rows)
    st_df["note"] = [
        "; ".join(
            [NOTE]
            + ([f"too small to read (fewer than {MIN_UNITS} units)"] if small else [])
            + ([] if s == "all" else ["provenance stratum, side by side, not tested"])
        )
        for small, s in zip(st_df["too_small"], st_df["stratum"], strict=True)
    ]
    piv = st_df[(st_df["stratum"] == "all") & st_df["factor"].isin(["gap_tertile", "rule_status"])]
    print("\n(2) ACCURACY BY BURIAL GAP TERTILE AND BY RULE STATUS (all pairs; EXPLORATORY)")
    print(piv.pivot_table(index=["factor", "level"], columns="method", values="mean").round(3).to_string())
    print(
        piv.drop_duplicates(["factor", "level"])[["factor", "level", "n_pairs", "n_units"]].to_string(
            index=False
        )
    )

    # beyond burial: rule-wrong pairs against chance (Holm over 7) and rule right minus rule wrong
    beyond = []
    for sname, prov in STRATA:
        sp_mask = np.ones(len(pairs), bool) if prov is None else (pairs["provenance"] == prov).to_numpy()
        right = sp_mask & (pairs["rule_status"] == "right").to_numpy()
        wrong = sp_mask & (pairs["rule_status"] == "wrong").to_numpy()
        for m in FAMILY + DESCRIPTIVE:
            row = {"stratum": sname, "method": m, "label": LABEL[m]}
            rr = summary_or_empty(scores[m][right], units[right])
            rw = summary_or_empty(scores[m][wrong], units[wrong])
            row.update(
                {
                    "n_pairs_right": rr["n_pairs"],
                    "n_units_right": rr["n_units"],
                    "acc_right": rr["mean"],
                    "acc_right_ci_low": rr["ci_low"],
                    "acc_right_ci_high": rr["ci_high"],
                    "n_pairs_wrong": rw["n_pairs"],
                    "n_units_wrong": rw["n_units"],
                    "acc_wrong": rw["mean"],
                    "acc_wrong_ci_low": rw["ci_low"],
                    "acc_wrong_ci_high": rw["ci_high"],
                    "acc_wrong_unit_q1": rw["unit_q1"],
                    "acc_wrong_unit_q3": rw["unit_q3"],
                }
            )
            sel = right | wrong
            d = subset_difference(scores[m][sel], units[sel], right[sel])
            row.update(
                {
                    "right_minus_wrong": d["diff"],
                    "rmw_ci_low": d["ci_low"],
                    "rmw_ci_high": d["ci_high"],
                    "rmw_boot_empty": d["n_boot_empty"],
                }
            )
            p = np.nan
            if sname == "all" and m in FAMILY and wrong.any():
                per_unit, _ = stats.unit_means(scores[m][wrong], units[wrong])
                p = stats.sign_flip_test(per_unit - 0.5, seed=SEED).p
            row["p_wrong_vs_chance"] = p
            beyond.append(row)
    beyond = pd.DataFrame(beyond)
    fam2 = (beyond["stratum"] == "all") & beyond["method"].isin(FAMILY)
    beyond["p_holm"] = np.nan
    beyond.loc[fam2, "p_holm"] = stats.holm(beyond.loc[fam2, "p_wrong_vs_chance"].to_numpy())
    beyond["family"] = np.where(fam2, "B2-2 (Holm over 7)", "descriptive (no test)")
    beyond["note"] = NOTE + np.where(
        beyond["n_units_wrong"] < MIN_UNITS,
        f"; rule-wrong pairs too few to read (fewer than {MIN_UNITS} units)",
        "",
    )
    print("\n(2b) BEYOND BURIAL: accuracy where the burial rule is right / wrong (EXPLORATORY)")
    print(
        beyond[
            [
                "stratum",
                "method",
                "n_pairs_right",
                "acc_right",
                "n_pairs_wrong",
                "n_units_wrong",
                "acc_wrong",
                "acc_wrong_ci_low",
                "acc_wrong_ci_high",
                "right_minus_wrong",
                "rmw_ci_low",
                "rmw_ci_high",
                "p_wrong_vs_chance",
                "p_holm",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    # (3) within-domain correlation with RSA, and same-label concordance
    it_df = item.reset_index()
    wd_rows = []
    for sname, prov in STRATA:
        sub = it_df if prov is None else it_df[it_df["provenance"] == prov]
        for m in FAMILY + DESCRIPTIVE + ("dg",):
            rhos, n_miss = [], 0
            for _, g in sub.groupby("domain"):
                n_miss += int(g[m].isna().sum())
                rhos.append(spearman(g[m], g["rsa"]))
            rhos = np.array(rhos)
            sp = spread(rhos)
            conc = same_label_concordance(sub, m)
            cs = summary_or_empty(conc["concordant"].to_numpy(), conc["unit"].to_numpy())
            wd_rows.append(
                {
                    "stratum": sname,
                    "method": m,
                    "label": LABEL[m],
                    "n_domains": len(rhos),
                    "n_rho_defined": sp["n"],
                    "n_rho_undefined": int(np.isnan(rhos).sum()),
                    "n_missing_items": n_miss,
                    "rho_median": sp["median"],
                    "rho_q1": sp["q1"],
                    "rho_q3": sp["q3"],
                    "rho_min": sp["min"],
                    "rho_max": sp["max"],
                    "rho_mean": sp["mean"],
                    "share_rho_positive": float(np.mean(rhos[np.isfinite(rhos)] > 0)) if sp["n"] else np.nan,
                    "same_label_n_comparisons": cs["n_pairs"],
                    "same_label_n_units": cs["n_units"],
                    "same_label_concordance": cs["mean"],
                    "same_label_ci_low": cs["ci_low"],
                    "same_label_ci_high": cs["ci_high"],
                    "same_label_ties": int((conc["concordant"] == 0.5).sum()),
                }
            )
    wd = pd.DataFrame(wd_rows)
    wd["note"] = (
        NOTE + "; rho per domain over its 4 variants (undefined when a variable is constant or fewer than 3 "
        "values, counted); same-label concordance: of two broken (or two tolerated) variants, is the more exposed "
        "rated higher (ties 0.5)" + np.where(wd["stratum"] == "all", "", "; provenance stratum, not tested")
    )
    print("\n(3) WITHIN-DOMAIN SPEARMAN OF SCORE WITH RSA, AND SAME-LABEL CONCORDANCE (EXPLORATORY)")
    print(
        wd[
            [
                "stratum",
                "method",
                "n_domains",
                "n_rho_defined",
                "n_missing_items",
                "rho_median",
                "rho_q1",
                "rho_q3",
                "share_rho_positive",
                "same_label_n_comparisons",
                "same_label_concordance",
                "same_label_ci_low",
                "same_label_ci_high",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )

    # position summary
    ps_rows = []
    for sname, prov in STRATA:
        sub = pos_df if prov is None else pos_df[pos_df["provenance"] == prov]
        for kind in ("broken", "tolerated"):
            g = sub[sub["kind"] == kind]
            ok = g[g["status"] == "ok"]
            sp = spread(ok["rsa"])
            ps_rows.append(
                {
                    "stratum": sname,
                    "kind": kind,
                    "n_positions": len(g),
                    "n_scored": len(ok),
                    "n_not_scored": len(g) - len(ok),
                    "rsa_median": sp["median"],
                    "rsa_q1": sp["q1"],
                    "rsa_q3": sp["q3"],
                    "rsa_min": sp["min"],
                    "rsa_max": sp["max"],
                    "share_rsa_below_0.2": float((ok["rsa"] < 0.2).mean()) if len(ok) else np.nan,
                    "share_H": float((ok["ss3"] == "H").mean()) if len(ok) else np.nan,
                    "share_E": float((ok["ss3"] == "E").mean()) if len(ok) else np.nan,
                    "share_C": float((ok["ss3"] == "C").mean()) if len(ok) else np.nan,
                    "share_h2p": float(g["h2p"].mean()),
                    "note": NOTE,
                }
            )
    ps = pd.DataFrame(ps_rows)
    print("\nMUTATED POSITIONS (RSA from the wild-type AlphaFold model; EXPLORATORY)")
    print(ps.drop(columns="note").round(3).to_string(index=False))

    out = pathlib.Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    pos_df.to_csv(f"{out}_positions.csv", index=False)
    pairs.to_csv(f"{out}_pairs.csv", index=False)
    acc.to_csv(f"{out}_accuracy.csv", index=False)
    st_df.to_csv(f"{out}_strata.csv", index=False)
    beyond.to_csv(f"{out}_beyond.csv", index=False)
    wd.to_csv(f"{out}_within_domain.csv", index=False)
    ps.to_csv(f"{out}_position_summary.csv", index=False)
    print("\nwrote", f"{out}_*.csv (EXPLORATORY)")


if __name__ == "__main__":
    main()
