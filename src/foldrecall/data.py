"""Build the benchmark items from the mega-scale stability table (Tsuboyama et al. 2023, Zenodo 7992926).

dG (kcal/mol, positive = stable) is measurable only between -1 and 5. Only true wild types are used, not
"backgrounds" (a wild type carrying mutations, e.g. 2ROT.pdb_F60A). A PAIR is two single substitutions of the
SAME wild-type domain that introduce the SAME new amino acid at DIFFERENT positions, one that unfolds the
domain ("broken") and one that leaves it as stable as the wild type ("tolerated"), so a rule that looks only
at what was inserted scores exactly 0.5. The wild type and a composition-preserving shuffle are the controls.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

SUB = re.compile(r"^([A-Z])(\d+)([A-Z])$")
PDB_ID = re.compile(r"^[0-9][A-Za-z0-9]{3}\.pdb$")
AA = "ACDEFGHIKLMNPQRSTVWY"

# Fixed selection rules (mirrored in PROTOCOL.md).
WT_DG_MIN, WT_DG_MAX = 2.0, 4.5  # the wild type must be clearly folded and inside the measurable range
BROKEN_DG_MAX = 0.0  # unfolded: well below the 1 kcal/mol line used in the prompt
TOLERATED_DELTA = 0.5  # within 0.5 kcal/mol of the wild type
PROTEASE_MARGIN = 1.0  # trypsin AND chymotrypsin readouts must both support the label
LEN_MIN, LEN_MAX = 30, 72
PAIRS_PER_DOMAIN = 2


def _is_wt_name(names: pd.Series) -> pd.Series:
    """True wild types end in '.pdb'; backgrounds carrying a mutation (2ROT.pdb_F60A) do not."""
    return names.str.endswith(".pdb")


def read_table(path: str) -> pd.DataFrame:
    """Read only what is needed: true wild types and single substitutions of true wild types."""
    cols = ["name", "aa_seq", "mut_type", "WT_name", "WT_cluster", "dG_ML", "deltaG_t", "deltaG_c"]
    df = pd.read_csv(path, usecols=cols, low_memory=False, dtype=str)
    keep = _is_wt_name(df["WT_name"]) & ((df["mut_type"] == "wt") | df["mut_type"].str.match(SUB))
    return parse_dg(df[keep].copy())


def parse_dg(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the text column dG_ML into a number plus a censoring flag ('below' for <-1, 'above' for >5)."""
    s = df["dG_ML"]
    df["dg"] = pd.to_numeric(s, errors="coerce")
    for col, new in (("deltaG_t", "dg_t"), ("deltaG_c", "dg_c")):
        df[new] = pd.to_numeric(df[col], errors="coerce") if col in df else df["dg"]
    df["dg_flag"] = np.select([s == "<-1", s == ">5"], ["below", "above"], default="")
    df.loc[s == "<-1", "dg"] = -1.0
    df.loc[s == ">5", "dg"] = 5.0
    return df.drop(columns=[c for c in ("dG_ML", "deltaG_t", "deltaG_c") if c in df])


def domain_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per true wild type: sequence, stability, cluster, stratum, and whether it is usable."""
    wt = df[(df["mut_type"] == "wt") & _is_wt_name(df["WT_name"])]
    rows = []
    for name, g in wt.groupby("WT_name"):
        seqs = g["aa_seq"].unique()
        ok = g[(g["dg_flag"] == "") & g["dg"].notna()]
        rows.append(
            {
                "domain": name,
                "seq": seqs[0],
                "n_seq_variants": len(seqs),  # must be 1, otherwise the domain is ambiguous
                "dg_wt": float(ok["dg"].median()) if len(ok) else np.nan,
                "n_wt_rows": len(ok),
                "wt_cluster": g["WT_cluster"].iloc[0],
            }
        )
    d = pd.DataFrame(rows)
    d["length"] = d["seq"].str.len()
    d["stratum"] = np.where(d["domain"].str.match(PDB_ID), "natural", "designed")
    # Bootstrap unit: homologous natural domains share a numeric cluster; designed ones are their own unit.
    homolog = d["wt_cluster"].str.fullmatch(r"\d+") & (d["stratum"] == "natural")
    d["unit"] = np.where(homolog, "c" + d["wt_cluster"], d["domain"])
    d["eligible"] = (
        (d["n_seq_variants"] == 1)
        & d["dg_wt"].between(WT_DG_MIN, WT_DG_MAX)
        & d["length"].between(LEN_MIN, LEN_MAX)
    )
    return d


def singles(df: pd.DataFrame, dom: pd.DataFrame) -> pd.DataFrame:
    """Labelled single substitutions of eligible wild types, checked against the wild-type sequence."""
    sub = df[(df["mut_type"] != "wt") & _is_wt_name(df["WT_name"])]
    s = sub.merge(
        dom[dom["eligible"]][["domain", "seq", "dg_wt"]],
        left_on="WT_name",
        right_on="domain",
        suffixes=("", "_wt"),
    )
    m = s["mut_type"].str.extract(SUB)
    s["wt_aa"], s["pos"], s["mut_aa"] = m[0], m[1].astype(int), m[2]
    # A ">5" value is censored and is not used as a label.
    s = s[s["dg"].notna() & s["dg_flag"].ne("above")]
    # Consistency: the stated wild-type residue must sit at that position, and the variant sequence must
    # be the wild type with exactly that substitution.
    wt_ok = [
        0 < p <= len(q) and q[p - 1] == w for p, q, w in zip(s["pos"], s["seq"], s["wt_aa"], strict=True)
    ]
    s = s[np.array(wt_ok, dtype=bool)]
    mutated = [q[: p - 1] + a + q[p:] for p, q, a in zip(s["pos"], s["seq"], s["mut_aa"], strict=True)]
    same = [x == y for x, y in zip(mutated, s["aa_seq"], strict=True)]
    s = s[np.array(same, dtype=bool)].copy()
    s["delta"] = s["dg"] - s["dg_wt"]
    # The label must hold in both protease readouts: a substitution that adds or removes a cleavage site
    # can mimic a stability change in one of them.
    both_unfolded = (s["dg_t"] <= 1.0) & (s["dg_c"] <= 1.0)
    both_fine = (s["dg_t"] >= s["dg_wt"] - PROTEASE_MARGIN) & (s["dg_c"] >= s["dg_wt"] - PROTEASE_MARGIN)
    is_broken = (s["dg"] <= BROKEN_DG_MAX) & both_unfolded
    is_tolerated = (s["delta"].abs() <= TOLERATED_DELTA) & both_fine
    s["cls"] = np.select([is_broken, is_tolerated], ["broken", "tolerated"], default="other")
    return s[(s["cls"] != "other") & (s["mut_aa"] != "C") & (s["wt_aa"] != "C")]


def choose_pairs(s: pd.DataFrame, domain: str, rng: np.random.Generator, k: int = PAIRS_PER_DOMAIN):
    """Up to k pairs in one domain: same new amino acid, different positions, all 2k positions distinct,
    all k new amino acids distinct. Returns a list of (broken_row, tolerated_row) or None if impossible."""
    g = s[s["domain"] == domain]
    b, t = g[g["cls"] == "broken"], g[g["cls"] == "tolerated"]
    common = sorted(set(b["mut_aa"]) & set(t["mut_aa"]))
    rng.shuffle(common)
    out: list = []
    used_pos: set = set()
    for aa in common:
        bs = [r for _, r in b[b["mut_aa"] == aa].iterrows() if r["pos"] not in used_pos]
        ts = [r for _, r in t[t["mut_aa"] == aa].iterrows() if r["pos"] not in used_pos]
        if not bs or not ts:
            continue
        br = bs[rng.integers(len(bs))]
        cand = [r for r in ts if r["pos"] != br["pos"]]
        if not cand:
            continue
        tr = cand[rng.integers(len(cand))]
        out.append((br, tr))
        used_pos |= {br["pos"], tr["pos"]}
        if len(out) == k:
            return out
    return None


def shuffled(seq: str, rng: np.random.Generator, min_changed: float = 0.5) -> str:
    """Composition-preserving shuffle that differs from the original at >= min_changed of the positions."""
    for _ in range(1000):
        p = "".join(rng.permutation(list(seq)))
        if sum(a != b for a, b in zip(p, seq, strict=True)) / len(seq) >= min_changed:
            return p
    raise RuntimeError("could not shuffle")


def item_id(domain: str, kind: str, salt: str) -> str:
    """Opaque identifier: reveals neither the class nor the domain to anyone reading a request."""
    return hashlib.sha256(f"{salt}|{domain}|{kind}".encode()).hexdigest()[:12]


@dataclass
class Selection:
    items: pd.DataFrame
    domains: pd.DataFrame


def _pick(ok: pd.DataFrame, stratum: str, n: int, taken_units: set, rng: np.random.Generator) -> list[str]:
    """Natural domains: at most one per homology cluster. Designed: round-robin over topology labels."""
    cand = ok[(ok["stratum"] == stratum) & ~ok["unit"].isin(taken_units)]
    chosen: list[str] = []
    if stratum == "natural":
        units: set = set()
        for _, r in cand.iterrows():
            if r["unit"] not in units:
                chosen.append(r["domain"])
                units.add(r["unit"])
            if len(chosen) == n:
                break
        return chosen
    by = {k: list(v["domain"]) for k, v in cand.groupby("wt_cluster")}
    keys = sorted(by)
    rng.shuffle(keys)
    while len(chosen) < n and any(by.values()):
        for k in keys:
            if by[k] and len(chosen) < n:
                chosen.append(by[k].pop(0))
    return chosen


def select(
    dom: pd.DataFrame, s: pd.DataFrame, n_dev: int, n_test_per_stratum: int, seed: int, salt: str
) -> Selection:
    """Dev domains first (prompt formatting only), then test domains from different units."""
    rng = np.random.default_rng(seed)
    order = dom[dom["eligible"]].sort_values("domain")["domain"].tolist()
    rng.shuffle(order)
    pairs_by_domain = {}
    for d in order:  # only domains that can give k full pairs are usable
        p = choose_pairs(s, d, rng)
        if p is not None:
            pairs_by_domain[d] = p
    ok = dom[dom["domain"].isin(pairs_by_domain)].copy()
    ok["order"] = ok["domain"].map({d: i for i, d in enumerate(order)})
    ok = ok.sort_values("order")

    taken: set = set()
    split_of: dict[str, str] = {}
    for split, n in (("dev", n_dev // 2), ("test", n_test_per_stratum)):
        for stratum in ("natural", "designed"):
            chosen = _pick(ok, stratum, n, taken, rng)
            taken |= set(ok[ok["domain"].isin(chosen)]["unit"])
            split_of.update({d: split for d in chosen})

    rows = []
    for d, split in split_of.items():
        r = dom[dom["domain"] == d].iloc[0]
        base = {"domain": d, "unit": r["unit"], "stratum": r["stratum"], "split": split, "dg_wt": r["dg_wt"]}
        rows.append({**base, "kind": "wt", "pair": -1, "seq": r["seq"], "mutation": "", "dg": r["dg_wt"]})
        rows.append(
            {
                **base,
                "kind": "shuffled",
                "pair": -1,
                "seq": shuffled(r["seq"], rng),
                "mutation": "",
                "dg": np.nan,
            }
        )
        for i, (br, tr) in enumerate(pairs_by_domain[d]):
            for kind, x in (("broken", br), ("tolerated", tr)):
                rows.append(
                    {
                        **base,
                        "kind": kind,
                        "pair": i,
                        "seq": x["aa_seq"],
                        "mutation": f"{x['wt_aa']}{x['pos']}{x['mut_aa']}",
                        "dg": x["dg"],
                    }
                )
    it = pd.DataFrame(rows)
    it["length"] = it["seq"].str.len()
    it["item_id"] = [
        item_id(d, f"{k}{p}", salt) for d, k, p in zip(it["domain"], it["kind"], it["pair"], strict=True)
    ]
    assert it["item_id"].is_unique
    return Selection(it, ok[ok["domain"].isin(split_of)])
