"""One-off check of the reference structures: folder coverage of the stability table's wild types, sequence agreement
with the table, and validation of the numpy DSSP against mkdssp and mdtraj.

Usage: FOLDRECALL_DATA=<data dir> [MKDSSP=<mkdssp binary>] python scripts/check_structures.py
"""

import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from foldrecall import structure as st

DATA = Path(os.environ["FOLDRECALL_DATA"])
ROOT = DATA / "AlphaFold_model_PDBs"
TABLE = DATA / "Tsuboyama2023_Dataset2_Dataset3_20230416.csv"
MKDSSP = Path(os.environ.get("MKDSSP", "mkdssp"))  # path to a mkdssp binary
PDB_ID = re.compile(r"^[0-9][A-Za-z0-9]{3}\.pdb$")
TOPO = re.compile(r"^([EH]+)_")
TO3 = str.maketrans({"H": "H", "G": "H", "I": "H", "E": "E", "B": "E"})


def to3(ss8: str) -> str:
    return "".join(c if c in "HE" else "C" for c in ss8.translate(TO3))


def mkdssp_version() -> str:
    r = subprocess.run([str(MKDSSP), "--version"], capture_output=True, text=True, timeout=60)
    return (r.stdout + r.stderr).strip()


def run_mkdssp(path: Path, major: int, tmp: Path) -> str:
    """8-state string from mkdssp (T, S, P and blank -> '-'), breaks skipped."""
    out = tmp / "out.dssp"
    src = path
    for attempt in range(2):
        if attempt == 1:  # DSSP 4 may insist on a CRYST1 record
            src = tmp / "in.pdb"
            body = path.read_text()
            src.write_text(
                "HEADER    DE NOVO PROTEIN                         01-JAN-00   XXXX              \n"
                "CRYST1    1.000    1.000    1.000  90.00  90.00  90.00 P 1           1          \n" + body
            )
        cmd = (
            [str(MKDSSP), "--output-format", "dssp", str(src), str(out)]
            if major >= 4
            else [str(MKDSSP), "-i", str(src), "-o", str(out)]
        )
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and out.exists():
            break
    else:
        raise RuntimeError(f"mkdssp failed on {path.name}: {r.stderr.strip()[:300]}")
    lines = out.read_text().splitlines()
    out.unlink()
    ss = []
    if any(x.startswith("# AA STRUCTURE ACC") for x in lines):
        # OPUS-BFactor build of DSSP 3.0.10: only the writer is replaced, "num aa ss acc" per residue.
        k = next(i for i, x in enumerate(lines) if x.startswith("# AA STRUCTURE ACC"))
        for x in lines[k + 1 :]:
            f = x.split()
            if len(f) == 4:
                ss.append(f[2] if f[2] in "HGIEB" else "-")
        return "".join(ss)
    k = next(i for i, x in enumerate(lines) if x.startswith("  #  RESIDUE"))
    for x in lines[k + 1 :]:
        if len(x) > 16 and x[13] != "!":
            ss.append(x[16] if x[16] in "HGIEB" else "-")
    return "".join(ss)


def run_mdtraj(path: Path) -> str:
    import mdtraj as md

    t = md.load_pdb(str(path))
    return "".join(c for c in md.compute_dssp(t, simplified=True)[0] if c != "NA")


def topology(ss3: str) -> str:
    """Segment string: helices of >= 4 residues and strands of >= 2, in sequence order."""
    out = []
    for m in re.finditer(r"H+|E+", ss3):
        seg = m.group()
        if (seg[0] == "H" and len(seg) >= 4) or (seg[0] == "E" and len(seg) >= 2):
            out.append(seg[0])
    return "".join(out)


def agreement(name: str, pairs: list[tuple[str, str, str]]) -> None:
    """Per-residue agreement summary over (structure, mine, reference) triples."""
    n = sum(len(a) for _, a, _ in pairs)
    ok = sum(sum(x == y for x, y in zip(a, b, strict=True)) for _, a, b in pairs)
    per = np.array([np.mean([x == y for x, y in zip(a, b, strict=True)]) for _, a, b in pairs])
    ident = int(np.sum(per == 1.0))
    q = np.quantile(per, [0, 0.25, 0.5, 0.75, 1]) if len(per) else []
    print(
        f"{name}: structures {len(pairs)}, residues {n}, agree {ok} ({ok / max(n, 1):.5f}); identical "
        f"structures {ident}/{len(pairs)}; per-structure min/q1/med/q3/max {np.round(q, 4).tolist()}"
    )
    worst = np.argsort(per, kind="stable")[:4]
    for w in worst:
        if per[w] < 1.0:
            s, a, b = pairs[w]
            print(f"   {s} {per[w]:.3f}\n     mine {a}\n     ref  {b}")


def main() -> None:
    t0 = time.time()
    df = pd.read_csv(TABLE, usecols=["WT_name", "aa_seq", "mut_type"], dtype=str)
    wt = df[df["WT_name"].str.endswith(".pdb", na=False) & (df["mut_type"] == "wt")]
    seqs = wt.groupby("WT_name")["aa_seq"].unique()
    print(f"table rows {len(df)}, wt rows {len(wt)}, wild-type names {len(seqs)} ({time.time() - t0:.0f}s)")
    index = st._structure_index(str(ROOT))
    print(f"structure files (junk excluded) {len(index)}")

    # coverage
    rows = []
    for name, sq in seqs.items():
        stratum = "natural" if PDB_ID.match(name) else "designed"
        path = st.find_structure(name, ROOT)
        rows.append({"name": name, "stratum": stratum, "path": path, "seqs": list(sq)})
    cov = pd.DataFrame(rows)
    cov["found"] = cov["path"].notna()
    print("\n== coverage (wild-type names in table with a structure file)")
    print(cov.groupby("stratum")["found"].agg(["sum", "count"]).to_string())
    missing = cov[~cov["found"]]
    for stratum, g in missing.groupby("stratum"):
        print(f"missing {stratum} ({len(g)}): {g['name'].tolist()[:25]}")
    norm = {k.lower().replace(":", "_").replace("|", "_"): k for k in index}
    alt = [n for n in missing["name"] if n.lower().replace(":", "_").replace("|", "_") in norm]
    print(f"missing names that would match after lower-casing and ':'/'|'->'_': {len(alt)} {alt[:10]}")
    via_sub = cov[cov["found"] & (cov["name"].map(lambda n: n not in index))]
    print(f"found only through the '|'->':' rule: {len(via_sub)}")
    used = cov.loc[cov["found"], "path"].map(str)
    print(f"files claimed by more than one table name: {int(used.duplicated().sum())}")
    extra = sorted(set(index) - {Path(p).name for p in used})
    print(f"files with no wild-type name in the table: {len(extra)} {extra[:15]}")
    print("names with >1 wild-type sequence:", int((cov["seqs"].map(len) > 1).sum()))

    # sequence agreement
    print("\n== sequence agreement (structure vs table wild type)")
    cats = Counter()
    details = []
    ok_paths = []
    for _, r in cov[cov["found"]].iterrows():
        res = []
        for s in r["seqs"]:
            try:
                bb = st.load_backbone(r["path"], s)
                res.append(bb.match)
            except ValueError as err:
                res.append("no_match")
                raw = st.load_backbone(r["path"])
                ham = sum(a != b for a, b in zip(raw.seq, s, strict=True)) if len(raw.seq) == len(s) else None
                details.append(
                    f"{r['name']}: struct len {len(raw.seq)} wt len {len(s)} hamming {ham} | {err}"[:300]
                )
        cat = res[0] if len(res) == 1 else "multi:" + ",".join(sorted(set(res)))
        cats[(r["stratum"], cat)] += 1
        if res[0] != "no_match":
            ok_paths.append((r["name"], r["stratum"], r["path"]))
    for k, v in sorted(cats.items()):
        print(f"  {k[0]:9s} {k[1]:20s} {v}")
    for d in details[:15]:
        print("  ", d)

    # DSSP validation
    print("\n== DSSP validation")
    ver = mkdssp_version()
    print("mkdssp:", MKDSSP, "->", ver.splitlines()[0] if ver else "(no version output)")
    mver = re.search(r"(\d+)\.(\d+)", ver)
    major = int(mver.group(1)) if mver else 4
    vs_mk8, vs_mk3, vs_mk3_nopi, vs_md3, vs_md3_nopi = [], [], [], [], []
    topo_rows = []
    mk_fail = []
    t1 = time.time()
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        for name, stratum, path in ok_paths:
            bb = st.load_backbone(path)
            mine8 = st.dssp8(bb, prefer_pi=True)
            mine3 = to3(mine8)
            mine3_nopi = st.secondary_structure(bb, prefer_pi=False)
            assert mine3 == st.secondary_structure(bb)
            try:
                mk8 = run_mkdssp(Path(path), major, tmp)
            except (RuntimeError, StopIteration, subprocess.TimeoutExpired) as err:
                mk_fail.append(f"{name}: {err}"[:200])
                mk8 = None
            if mk8 is not None and len(mk8) == len(mine8):
                vs_mk8.append((name, mine8, mk8))
                vs_mk3.append((name, mine3, to3(mk8)))
                vs_mk3_nopi.append((name, mine3_nopi, to3(mk8)))
            elif mk8 is not None:
                mk_fail.append(f"{name}: length {len(mk8)} vs {len(mine8)}")
            md3 = run_mdtraj(Path(path))
            if len(md3) == len(mine3):
                vs_md3.append((name, mine3, md3))
                vs_md3_nopi.append((name, mine3_nopi, md3))
            m = TOPO.match(name)
            if m and stratum == "designed":
                topo_rows.append(
                    {
                        "label": m.group(1),
                        "mine": topology(mine3),
                        "mkdssp": topology(to3(mk8)) if mk8 else None,
                    }
                )
    print(f"DSSP runs took {time.time() - t1:.0f}s; mkdssp failures {len(mk_fail)} {mk_fail[:5]}")
    agreement("mine(prefer_pi) vs mkdssp, 8-state H/G/I/E/B/-", vs_mk8)
    agreement("mine(prefer_pi) vs mkdssp, 3-state", vs_mk3)
    agreement("mine(DSSP2 pi rule) vs mkdssp, 3-state", vs_mk3_nopi)
    agreement("mine(prefer_pi) vs mdtraj, 3-state", vs_md3)
    agreement("mine(DSSP2 pi rule) vs mdtraj, 3-state", vs_md3_nopi)
    if vs_mk8:
        conf = Counter((a, b) for _, x, y in vs_mk8 for a, b in zip(x, y, strict=True) if a != b)
        print("8-state disagreements (mine, mkdssp):", conf.most_common(10))

    print("\n== designed topologies from the name vs DSSP segment string (helix >= 4, strand >= 2)")
    tp = pd.DataFrame(topo_rows)
    if len(tp):
        tp["ok_mine"] = tp["label"] == tp["mine"]
        tp["ok_mk"] = tp["label"] == tp["mkdssp"]
        tp["mine_eq_mk"] = tp["mine"] == tp["mkdssp"]
        print(tp.groupby("label")[["ok_mine", "ok_mk", "mine_eq_mk"]].agg(["sum", "count"]).to_string())
        print(
            "overall: mine",
            f"{tp['ok_mine'].mean():.3f}",
            "mkdssp",
            f"{tp['ok_mk'].mean():.3f}",
            "mine==mkdssp",
            f"{tp['mine_eq_mk'].mean():.3f}",
            "n",
            len(tp),
        )
        print("examples of label != mine:", tp[~tp["ok_mine"]].head(8).to_dict("records"))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
