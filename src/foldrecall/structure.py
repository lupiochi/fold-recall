"""Reference structures: locate them, read the backbone, derive the secondary-structure and contact targets.

DSSP (Kabsch & Sander 1983) is implemented by hand in numpy and validated against a reference implementation
by steps/check_structures.py. Only the 3-state reduction is exposed (H,G,I -> H; E,B -> E; rest -> C), so
turns, bends and polyproline all map to C.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
}

# DSSP constants (Kabsch & Sander 1983; values as in the DSSP source).
_COUPLING = 27.888  # 0.42 e * 0.20 e * 332 kcal Angstrom / (mol e^2)
_MIN_HBOND_ENERGY = -9.9
_MAX_HBOND_ENERGY = -0.5  # an H-bond needs E < -0.5 kcal/mol
_MIN_DISTANCE = 0.5
_MAX_CA_DISTANCE = 9.0  # energies are only computed for CA-CA < 9 Angstrom
_MAX_PEPTIDE_BOND = 2.5  # C(i)-N(i+1) longer than this is a chain break


def _is_junk(name: str) -> bool:
    return name.startswith("._") or name == ".DS_Store"


@functools.lru_cache(maxsize=8)
def _structure_index(root: str) -> dict[str, str]:
    """File name -> path for every structure under root, skipping macOS archive junk (__MACOSX, ._*)."""
    index: dict[str, str] = {}
    dupes: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__MACOSX")
        for f in sorted(filenames):
            if _is_junk(f) or not f.lower().endswith((".pdb", ".cif")):
                continue
            if f in index:
                dupes.add(f)
            index[f] = os.path.join(dirpath, f)
    if dupes:
        raise RuntimeError(
            f"{len(dupes)} structure file names occur twice under {root}, e.g. {sorted(dupes)[:3]}"
        )
    return index


def find_structure(domain_name: str, root: str | os.PathLike) -> Path | None:
    """Path of the reference structure for a stability-table WT_name (e.g. '2N88.pdb'), or None.

    The match is exact on the file name, with one fixed exception: the archive stores the table's '|' as
    ':' ('GG|run3_0396_0003.pdb' -> 'GG:run3_0396_0003.pdb'). Nothing fuzzier is tried, because a loose
    match could pair a domain with another one; load_backbone then checks the sequence exactly."""
    index = _structure_index(str(root))
    for candidate in (domain_name, domain_name.replace("|", ":")):
        if candidate in index:
            return Path(index[candidate])
    return None


@dataclass(frozen=True, eq=False)
class Backbone:
    """Backbone of one chain, residue k <-> wild-type position wt_offset + k (0-based)."""

    seq: str
    N: np.ndarray
    CA: np.ndarray
    C: np.ndarray
    O: np.ndarray  # noqa: E741  (the atom name)
    CB: np.ndarray  # CA for glycine
    resids: list[tuple[int, str]]
    wt_offset: int = 0
    match: str = "unchecked"  # exact | structure_longer | structure_shorter | unchecked
    cropped_from: int = 0  # index in the file's chain of residue 0

    def __len__(self) -> int:
        return len(self.seq)


def _read_chain(path: str | os.PathLike):
    """Residues of the single protein chain of model 1, with all backbone atoms required."""
    from Bio.PDB import MMCIFParser, PDBParser

    path = str(path)
    parser = MMCIFParser(QUIET=True) if path.lower().endswith(".cif") else PDBParser(QUIET=True)
    model = next(iter(parser.get_structure("s", path)))
    chains = []
    for chain in model:
        res = [r for r in chain if r.id[0] == " " or r.get_resname() == "MSE"]
        if res:
            chains.append((chain.id, res))
    if len(chains) != 1:
        raise ValueError(f"{path}: expected one protein chain, found {[c for c, _ in chains]}")
    return chains[0][1]


def load_backbone(path: str | os.PathLike, wt_seq: str | None = None) -> Backbone:
    """Read N, CA, C, O, CB (CA for glycine) and, if wt_seq is given, align the chain to it.

    Alignment is exact or nothing: equal sequences; or the wild type found exactly once inside the
    structure (construct with extra residues, which are cropped); or the structure found exactly once
    inside the wild type (shorter construct, wt_offset says where it starts). Anything else raises,
    because an approximate alignment would shift every residue index the scores rely on."""
    residues = _read_chain(path)
    seq, coords, resids = [], {k: [] for k in ("N", "CA", "C", "O", "CB")}, []
    for r in residues:
        name = r.get_resname()
        aa = THREE_TO_ONE.get(name, "X")
        missing = [a for a in ("N", "CA", "C", "O") if a not in r]
        if missing:
            raise ValueError(
                f"{path}: residue {name} {r.id[1]}{r.id[2].strip()} lacks backbone atoms {missing}"
            )
        if aa != "G" and "CB" not in r:
            raise ValueError(f"{path}: residue {name} {r.id[1]} lacks CB")
        for a in ("N", "CA", "C", "O"):
            coords[a].append(r[a].coord)
        coords["CB"].append(r["CA"].coord if aa == "G" else r["CB"].coord)
        seq.append(aa)
        resids.append((int(r.id[1]), r.id[2].strip()))
    s = "".join(seq)
    arr = {k: np.asarray(v, dtype=float).reshape(-1, 3) for k, v in coords.items()}
    if wt_seq is None:
        return Backbone(s, arr["N"], arr["CA"], arr["C"], arr["O"], arr["CB"], resids)
    if s == wt_seq:
        return Backbone(s, arr["N"], arr["CA"], arr["C"], arr["O"], arr["CB"], resids, 0, "exact", 0)
    if wt_seq in s:
        if s.count(wt_seq) != 1:
            raise ValueError(f"{path}: wild type occurs {s.count(wt_seq)} times in the structure; ambiguous")
        k = s.index(wt_seq)
        sl = slice(k, k + len(wt_seq))
        return Backbone(
            wt_seq, *(arr[a][sl] for a in ("N", "CA", "C", "O", "CB")), resids[sl], 0, "structure_longer", k
        )
    if s in wt_seq:
        if wt_seq.count(s) != 1:
            raise ValueError(f"{path}: structure occurs {wt_seq.count(s)} times in the wild type; ambiguous")
        return Backbone(
            s,
            arr["N"],
            arr["CA"],
            arr["C"],
            arr["O"],
            arr["CB"],
            resids,
            wt_seq.index(s),
            "structure_shorter",
            0,
        )
    raise ValueError(
        f"{path}: structure sequence (len {len(s)}) and wild type (len {len(wt_seq)}) do not "
        "match exactly or as substrings; no residue mapping is possible"
    )


def _chain_breaks(bb: Backbone) -> np.ndarray:
    """brk[k] is True when residues k and k+1 are not peptide-bonded."""
    if len(bb) < 2:
        return np.zeros(0, dtype=bool)
    return np.linalg.norm(bb.N[1:] - bb.C[:-1], axis=1) > _MAX_PEPTIDE_BOND


def hbond_energies(bb: Backbone) -> np.ndarray:
    """E[d, a] (kcal/mol): electrostatic energy of the N-H of donor d with the C=O of acceptor a.

    The amide H is placed as DSSP does (1 Angstrom from N, opposite the previous C=O), so explicit
    hydrogens in the file are ignored and models with and without H give the same answer. Proline,
    the first residue and residues after a chain break do not donate."""
    n = len(bb)
    brk = _chain_breaks(bb)
    h = bb.N.copy()
    co = bb.C[:-1] - bb.O[:-1]
    h[1:] = bb.N[1:] + co / np.linalg.norm(co, axis=1, keepdims=True)
    donor = np.array([aa != "P" for aa in bb.seq], dtype=bool)
    donor[0] = False
    donor[1:] &= ~brk

    def dist(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2)

    d_ho, d_hc = dist(h, bb.O), dist(h, bb.C)
    d_nc, d_no = dist(bb.N, bb.C), dist(bb.N, bb.O)
    close = (d_ho < _MIN_DISTANCE) | (d_hc < _MIN_DISTANCE) | (d_nc < _MIN_DISTANCE) | (d_no < _MIN_DISTANCE)
    with np.errstate(divide="ignore", invalid="ignore"):  # zero distances are caught by `close`
        e = _COUPLING * (1.0 / d_no + 1.0 / d_hc - 1.0 / d_ho - 1.0 / d_nc)
    e = np.where(close, _MIN_HBOND_ENERGY, e)
    e = np.sign(e) * np.floor(np.abs(e) * 1000.0 + 0.5) / 1000.0  # DSSP rounds half away from zero
    e = np.maximum(e, _MIN_HBOND_ENERGY)
    idx = np.arange(n)
    mask = (dist(bb.CA, bb.CA) < _MAX_CA_DISTANCE) & donor[:, None]
    mask &= idx[:, None] != idx[None, :]
    mask &= idx[:, None] != idx[None, :] + 1  # DSSP never pairs N-H(i+1) with C=O(i)
    return np.where(mask, e, 0.0)


def _hbond_matrix(e: np.ndarray) -> np.ndarray:
    """hb[d, a]: a is one of the two lowest-energy acceptors of donor d and E < -0.5 (as in DSSP)."""
    n = e.shape[0]
    hb = np.zeros((n, n), dtype=bool)
    if n == 0:
        return hb
    best = np.argsort(e, axis=1, kind="stable")[:, :2]
    rows = np.repeat(np.arange(n), best.shape[1])
    cols = best.ravel()
    hb[rows, cols] = e[rows, cols] < _MAX_HBOND_ENERGY
    return hb


def dssp8(bb: Backbone, prefer_pi: bool = True) -> str:
    """DSSP letters H, G, I, E, B and '-' (T, S and P are not computed).

    prefer_pi=True follows DSSP 4 (pi-helices may overwrite alpha-helices), False follows DSSP 2.x."""
    n = len(bb)
    ss = ["-"] * n
    if n == 0:
        return ""
    hb = _hbond_matrix(hbond_energies(bb))
    brk = _chain_breaks(bb)
    cum = np.concatenate([[0], np.cumsum(brk)])

    def unbroken(a: int, b: int) -> bool:
        return cum[b] - cum[a] == 0

    def bond(d: int, a: int) -> bool:
        return 0 <= d < n and 0 <= a < n and bool(hb[d, a])

    # Bridges and ladders (computed first, helices overwrite them as in DSSP).
    ladders: list[dict] = []
    for i in range(1, n - 4):
        for j in range(i + 3, n - 1):
            if not (unbroken(i - 1, i + 1) and unbroken(j - 1, j + 1)):
                continue
            if (bond(i + 1, j) and bond(j, i - 1)) or (bond(j + 1, i) and bond(i, j - 1)):
                kind = "p"
            elif (bond(i + 1, j - 1) and bond(j + 1, i - 1)) or (bond(j, i) and bond(i, j)):
                kind = "a"
            else:
                continue
            for lad in ladders:
                if lad["type"] != kind or i != lad["i"][-1] + 1:
                    continue
                if kind == "p" and lad["j"][-1] + 1 == j:
                    lad["i"].append(i)
                    lad["j"].append(j)
                    break
                if kind == "a" and lad["j"][0] - 1 == j:
                    lad["i"].append(i)
                    lad["j"].insert(0, j)
                    break
            else:
                ladders.append({"type": kind, "i": [i], "j": [j]})
    ladders.sort(key=lambda lad: lad["i"][0])
    a = 0
    while a < len(ladders):  # join ladders separated by a beta-bulge
        b = a + 1
        while b < len(ladders):
            la, lb = ladders[a], ladders[b]
            ibi, iei, jbi, jei = la["i"][0], la["i"][-1], la["j"][0], la["j"][-1]
            ibj, iej, jbj, jej = lb["i"][0], lb["i"][-1], lb["j"][0], lb["j"][-1]
            skip = (
                la["type"] != lb["type"]
                or not unbroken(min(ibi, ibj), max(iei, iej))
                or not unbroken(min(jbi, jbj), max(jei, jej))
                or not 0 <= ibj - iei < 6  # unsigned arithmetic in DSSP
                or (iei >= ibj and ibi <= iej)
            )
            if not skip:
                if la["type"] == "p":
                    bulge = (0 <= jbj - jei < 6 and 0 <= ibj - iei < 3) or 0 <= jbj - jei < 3
                else:
                    bulge = (0 <= jbi - jej < 6 and 0 <= ibj - iei < 3) or 0 <= jbi - jej < 3
                if bulge:
                    la["i"].extend(lb["i"])
                    la["j"] = la["j"] + lb["j"] if la["type"] == "p" else lb["j"] + la["j"]
                    del ladders[b]
                    continue
            b += 1
        a += 1
    for lad in ladders:
        code = "E" if len(lad["i"]) > 1 else "B"
        for lo, hi in ((lad["i"][0], lad["i"][-1]), (lad["j"][0], lad["j"][-1])):
            for k in range(lo, hi + 1):
                if ss[k] != "E":
                    ss[k] = code

    # n-turns and helices.
    start = {}
    for m in (3, 4, 5):
        start[m] = np.array(
            [i + m < n and unbroken(i, i + m) and bond(i + m, i) for i in range(n)], dtype=bool
        )
    for i in range(1, n - 4):
        if start[4][i] and start[4][i - 1]:
            for k in range(i, i + 4):
                ss[k] = "H"
    for i in range(1, n - 3):
        if start[3][i] and start[3][i - 1] and all(ss[k] in "-G" for k in range(i, i + 3)):
            for k in range(i, i + 3):
                ss[k] = "G"
    allowed = "-IH" if prefer_pi else "-I"
    for i in range(1, n - 5):
        if start[5][i] and start[5][i - 1] and all(ss[k] in allowed for k in range(i, i + 5)):
            for k in range(i, i + 5):
                ss[k] = "I"
    return "".join(ss)


_TO3 = str.maketrans({"H": "H", "G": "H", "I": "H", "E": "E", "B": "E", "-": "C"})


def secondary_structure(bb: Backbone, prefer_pi: bool = True) -> str:
    """3-state DSSP string, one of H/E/C per backbone residue (H,G,I -> H; E,B -> E; rest -> C)."""
    return dssp8(bb, prefer_pi=prefer_pi).translate(_TO3)


def contact_map(bb: Backbone, cutoff: float = 8.0, min_sep: int = 12) -> set[tuple[int, int]]:
    """Long-range contacts (i, j), i < j, 1-based WILD-TYPE positions: CB-CB (CA for Gly) < cutoff
    and j - i >= min_sep. Wild-type numbering makes them comparable with predictions on the full sequence."""
    gly = np.array([aa == "G" for aa in bb.seq], dtype=bool)
    x = np.where(gly[:, None], bb.CA, bb.CB)
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    ii, jj = np.nonzero(np.triu(d < cutoff, k=min_sep))
    base = bb.wt_offset + 1
    return {(int(i) + base, int(j) + base) for i, j in zip(ii, jj, strict=True)}


_SS3 = frozenset("HEC")


def q3(pred_ss: str, true_ss: str) -> float:
    """Fraction of residues whose 3-state letter is right. Lengths and alphabet must already agree:
    silently truncating or mapping unknown letters would hide parsing errors."""
    if len(pred_ss) != len(true_ss):
        raise ValueError(f"length mismatch: predicted {len(pred_ss)}, reference {len(true_ss)}")
    if not pred_ss:
        raise ValueError("empty secondary-structure strings")
    bad = (set(pred_ss) | set(true_ss)) - _SS3
    if bad:
        raise ValueError(f"letters outside H/E/C: {sorted(bad)}")
    return sum(p == t for p, t in zip(pred_ss, true_ss, strict=True)) / len(true_ss)


def contact_precision(pred_contacts, true_contacts, k: int, min_sep: int | None = None) -> float:
    """Precision of the top-k predictions, denominator always k (missing predictions count as wrong).

    pred_contacts: (i, j, p) triples, 1-based. Ranking is by p descending with ties kept in input
    order (stable), (i, j) and (j, i) are the same pair, and a repeated pair counts once. If min_sep is
    given, predicted pairs closer than min_sep in sequence are dropped BEFORE ranking (CASP-style
    range filter); with min_sep=None they stay in the list and count as wrong when they are not in
    true_contacts."""
    if k < 1:
        raise ValueError("k must be >= 1")
    truth = {(min(i, j), max(i, j)) for i, j in true_contacts}
    rows = []
    for t, (i, j, p) in enumerate(pred_contacts):
        p = float(p)
        if not np.isfinite(p):
            raise ValueError(f"non-finite score for predicted contact {(i, j)}")
        rows.append((-p, t, (min(int(i), int(j)), max(int(i), int(j)))))
    rows.sort(key=lambda r: (r[0], r[1]))
    seen: set[tuple[int, int]] = set()
    top = []
    for _, _, pair in rows:
        if pair in seen or (min_sep is not None and pair[1] - pair[0] < min_sep):
            continue
        seen.add(pair)
        top.append(pair)
        if len(top) == k:
            break
    return sum(pair in truth for pair in top) / k


def k_l5(length: int) -> int:
    """Top-L/5 cut-off, at least 1."""
    return max(1, length // 5)


def precision_at_l5(pred_contacts, true_contacts, length: int, min_sep: int | None = None) -> float:
    return contact_precision(pred_contacts, true_contacts, k_l5(length), min_sep=min_sep)


def precision_at_l(pred_contacts, true_contacts, length: int, min_sep: int | None = None) -> float:
    return contact_precision(pred_contacts, true_contacts, max(1, length), min_sep=min_sep)


def n_long_range_pairs(length: int, min_sep: int = 12) -> int:
    """Number of residue pairs i < j with j - i >= min_sep."""
    m = length - min_sep
    return m * (m + 1) // 2 if m > 0 else 0


def random_baselines(
    true_ss: str, true_contacts, length: int, min_sep: int = 12, pred_ss: str | None = None
) -> dict:
    """Chance levels, so Q3 and contact precision can be read against a guess that knows only composition.

    q3_random: expected Q3 of the true string's letters placed at random (sum_k f_k^2); if pred_ss is
    given, of the PREDICTION's letters placed at random (sum_k f_k g_k), i.e. chance for that answer.
    p_l5_random, p_l_random: expected precision of k distinct long-range pairs drawn at random, which is
    the contact density among long-range pairs (scaled down only when k exceeds the number of pairs)."""
    if len(true_ss) != length:
        raise ValueError(f"true_ss has {len(true_ss)} letters, length is {length}")
    if set(true_ss) - _SS3 or (pred_ss is not None and set(pred_ss) - _SS3):
        raise ValueError("secondary-structure strings must use only H/E/C")
    f = {c: true_ss.count(c) / length for c in "HEC"}
    if pred_ss is None:
        q = sum(v * v for v in f.values())
    else:
        if len(pred_ss) != length:
            raise ValueError("pred_ss length differs from length")
        q = sum(f[c] * pred_ss.count(c) / length for c in "HEC")
    n_pairs = n_long_range_pairs(length, min_sep)
    n_true = len({(min(i, j), max(i, j)) for i, j in true_contacts})
    density = n_true / n_pairs if n_pairs else 0.0

    def expected(k: int) -> float:
        return min(k, n_pairs) * density / k

    return {
        "q3_random": q,
        "contact_density": density,
        "n_long_range_pairs": n_pairs,
        "p_l5_random": expected(k_l5(length)),
        "p_l_random": expected(max(1, length)),
    }
