"""Structure targets on synthetic geometry: ideal helix, extended strand, a two-strand sheet, a hand-built
contact map, and the edge cases of the scoring functions."""

import numpy as np
import pytest

from foldrecall import structure as st

# Ideal backbone geometry (Engh & Huber): bond lengths in Angstrom, angles in degrees.
B_N_CA, B_CA_C, B_C_N, B_C_O = 1.458, 1.525, 1.329, 1.231
A_N_CA_C, A_CA_C_N, A_C_N_CA, A_CA_C_O = 111.2, 116.2, 121.7, 120.5


def _place(a, b, c, bond, angle, torsion):
    """NeRF: the atom bonded to c with bond length, angle b-c-x and torsion a-b-c-x (degrees)."""
    ang, tor = np.radians(angle), np.radians(torsion)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.stack([bc, np.cross(n, bc), n], axis=1)
    d2 = np.array([-bond * np.cos(ang), bond * np.sin(ang) * np.cos(tor), bond * np.sin(ang) * np.sin(tor)])
    return c + m @ d2


def _dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def build_backbone(phi, psi, seq=None, omega=180.0):
    """Backbone from per-residue (phi, psi) with ideal bonds; virtual CB from the standard formula."""
    n_res = len(phi)
    seq = seq or "A" * n_res
    N, CA, C, OX = (np.zeros((n_res, 3)) for _ in range(4))
    N[0] = [0.0, 0.0, 0.0]
    CA[0] = [B_N_CA, 0.0, 0.0]
    ang = np.radians(A_N_CA_C)
    C[0] = CA[0] + B_CA_C * np.array([-np.cos(ang), np.sin(ang), 0.0])
    for i in range(n_res):
        OX[i] = _place(N[i], CA[i], C[i], B_C_O, A_CA_C_O, psi[i] + 180.0)
        if i + 1 < n_res:
            N[i + 1] = _place(N[i], CA[i], C[i], B_C_N, A_CA_C_N, psi[i])
            CA[i + 1] = _place(CA[i], C[i], N[i + 1], B_N_CA, A_C_N_CA, omega)
            C[i + 1] = _place(C[i], N[i + 1], CA[i + 1], B_CA_C, A_N_CA_C, phi[i + 1])
    b, c = CA - N, C - CA
    CB = -0.58273431 * np.cross(b, c) + 0.56802827 * b - 0.54067466 * c + CA
    CB = np.where(np.array([aa == "G" for aa in seq])[:, None], CA, CB)
    return st.Backbone(seq, N, CA, C, OX, CB, [(i + 1, "") for i in range(n_res)])


def _concat(a, b):
    return st.Backbone(
        a.seq + b.seq,
        *(np.concatenate([getattr(a, k), getattr(b, k)]) for k in ("N", "CA", "C", "O", "CB")),
        a.resids + [(r + 1000, i) for r, i in b.resids],
    )


SHEET_D = 5.5  # CA-CA of the facing pair; gives E(N-H...O=C) = -2.8 kcal/mol (steps/check_synthetic.py)


def antiparallel_pair(n_res=9, d=5.0, phi=-139.0, psi=135.0):
    """Two copies of one extended strand, the second turned 180 degrees about the sheet normal through a
    point d/2 away, so residue m faces its image with both N-H and C=O pointing at each other."""
    s = build_backbone([phi] * n_res, [psi] * n_res)
    m = n_res // 2
    x = s.CA[-1] - s.CA[0]
    x /= np.linalg.norm(x)
    y = s.O[m] - s.C[m]
    y -= np.dot(y, x) * x
    y /= np.linalg.norm(y)
    frame = np.stack([x, y, np.cross(x, y)], axis=1)

    def to_frame(p):
        return (p - s.CA[m]) @ frame

    def turn(p):
        q = to_frame(p)
        return np.stack([-q[:, 0], d - q[:, 1], q[:, 2]], axis=1)

    a = st.Backbone(s.seq, *(to_frame(getattr(s, k)) for k in ("N", "CA", "C", "O", "CB")), s.resids)
    b = st.Backbone(s.seq, *(turn(getattr(s, k)) for k in ("N", "CA", "C", "O", "CB")), s.resids)
    return _concat(a, b)


def test_builder_reproduces_torsions():
    bb = build_backbone([-57.0] * 6, [-47.0] * 6)
    assert _dihedral(bb.C[1], bb.N[2], bb.CA[2], bb.C[2]) == pytest.approx(-57.0, abs=1e-6)
    assert _dihedral(bb.N[2], bb.CA[2], bb.C[2], bb.N[3]) == pytest.approx(-47.0, abs=1e-6)
    assert np.linalg.norm(bb.N[3] - bb.C[2]) == pytest.approx(B_C_N)


def test_ideal_alpha_helix_is_helix_in_the_interior():
    n = 20
    bb = build_backbone([-57.0] * n, [-47.0] * n)
    ss = st.secondary_structure(bb)
    assert len(ss) == n
    assert ss[1:-1] == "H" * (n - 2)  # DSSP cannot assign H to the first and last residue
    assert ss[0] == "C" and ss[-1] == "C"
    # the i -> i+4 hydrogen bonds carry the helix: about -2 to -3 kcal/mol for ideal geometry
    e = st.hbond_energies(bb)
    assert all(e[i + 4, i] < -1.0 for i in range(n - 4))


def test_single_extended_strand_has_no_structure():
    bb = build_backbone([-139.0] * 12, [135.0] * 12)
    assert st.secondary_structure(bb) == "C" * 12  # E needs a partner strand


def test_two_antiparallel_strands_are_sheet():
    bb = antiparallel_pair(n_res=9, d=SHEET_D)
    ss = st.secondary_structure(bb)
    assert np.linalg.norm(bb.N[9] - bb.C[8]) > 2.5  # the strands are separate chains (a break)
    assert ss[1:8] == "E" * 7 and ss[10:17] == "E" * 7, ss


def test_prefer_pi_changes_nothing_on_ideal_helix():
    bb = build_backbone([-57.0] * 16, [-47.0] * 16)
    assert st.secondary_structure(bb, prefer_pi=True) == st.secondary_structure(bb, prefer_pi=False)


def _line_backbone(seq, spacing=10.0):
    """Residues on a straight line, far apart: no contacts unless moved by hand."""
    n = len(seq)
    ca = np.zeros((n, 3))
    ca[:, 0] = spacing * np.arange(n)
    off = np.array([0.0, 1.0, 0.0])
    return st.Backbone(
        seq,
        ca - off,
        ca,
        ca + off,
        ca + 2 * off,
        ca + np.array([0.0, 0.0, 1.5]),
        [(i + 1, "") for i in range(n)],
    )


def test_contact_map_hand_built():
    seq = "A" * 30
    bb = _line_backbone(seq)
    cb = bb.CB.copy()
    cb[19] = cb[0] + [0, 0, 7.99]  # 1-20: separation 19, distance 7.99 -> contact
    cb[25] = cb[5] + [0, 8.01, 0]  # 6-26: just outside the cutoff
    cb[16] = cb[4] + [0, -3.0, 0]  # 5-17: separation 12 -> long range, contact
    cb[14] = cb[3] + [0, 0, -3.0]  # 4-15: separation 11 -> not long range
    bb = st.Backbone(seq, bb.N, bb.CA, bb.C, bb.O, cb, bb.resids)
    assert st.contact_map(bb) == {(1, 20), (5, 17)}


def test_contact_map_uses_ca_for_glycine_and_wild_type_numbering():
    seq = "A" * 10 + "G" + "A" * 19
    bb = _line_backbone(seq)
    cb = bb.CB.copy()
    cb[10] = cb[25] + [0, 1.0, 0]  # glycine "CB" is ignored: its CA is far away
    cb[29] = cb[2] + [0, 2.0, 0]
    bb = st.Backbone(seq, bb.N, bb.CA, bb.C, bb.O, cb, bb.resids, wt_offset=5, match="structure_shorter")
    assert st.contact_map(bb) == {(3 + 5, 30 + 5)}


def test_q3():
    assert st.q3("HHEC", "HHCC") == 0.75
    with pytest.raises(ValueError):
        st.q3("HHE", "HHEC")
    with pytest.raises(ValueError):
        st.q3("HHX", "HHE")


def test_contact_precision_fewer_predictions_than_k():
    true = {(1, 20), (2, 30), (5, 40)}
    pred = [(1, 20, 0.9), (3, 33, 0.8)]
    assert st.contact_precision(pred, true, k=5) == pytest.approx(1 / 5)


def test_contact_precision_ties_keep_input_order():
    true = {(1, 20)}
    pred = [(3, 33, 0.5), (20, 1, 0.5), (4, 40, 0.9)]  # (20, 1) is the same pair as (1, 20)
    assert st.contact_precision(pred, true, k=2) == 0.0  # top 2: (4,40) then (3,33) by input order
    assert st.contact_precision(pred, true, k=3) == pytest.approx(1 / 3)


def test_contact_precision_duplicates_count_once_and_range_filter():
    true = {(1, 20)}
    pred = [(1, 20, 0.9), (20, 1, 0.8), (2, 5, 0.85)]
    assert st.contact_precision(pred, true, k=2) == 0.5  # dup dropped, (2,5) is wrong
    assert st.contact_precision(pred, true, k=1, min_sep=12) == 1.0
    assert st.contact_precision([(2, 5, 0.99), (1, 20, 0.1)], true, k=1, min_sep=12) == 1.0
    with pytest.raises(ValueError):
        st.contact_precision(pred, true, k=0)


def test_precision_cutoffs():
    assert st.k_l5(64) == 12 and st.k_l5(3) == 1
    true = {(1, 20)}
    assert st.precision_at_l([(1, 20, 1.0)], true, 40) == pytest.approx(1 / 40)
    assert st.precision_at_l5([(1, 20, 1.0)], true, 40) == pytest.approx(1 / 8)


def test_random_baselines():
    true_ss = "HHHHHHEEEECCCC"
    contacts = {(1, 13), (2, 14)}
    r = st.random_baselines(true_ss, contacts, 14, min_sep=12)
    assert r["q3_random"] == pytest.approx((6 / 14) ** 2 + (4 / 14) ** 2 + (4 / 14) ** 2)
    assert r["n_long_range_pairs"] == 3  # (1,13), (1,14), (2,14)
    assert r["contact_density"] == pytest.approx(2 / 3)
    assert r["p_l5_random"] == pytest.approx(2 / 3)  # k = 2 <= 3 pairs
    assert r["p_l_random"] == pytest.approx(3 * (2 / 3) / 14)  # only 3 pairs exist for k = 14
    r2 = st.random_baselines(true_ss, contacts, 14, pred_ss="H" * 14)
    assert r2["q3_random"] == pytest.approx(6 / 14)
    with pytest.raises(ValueError):
        st.random_baselines(true_ss, contacts, 15)


def test_random_q3_matches_simulation():
    rng = np.random.default_rng(0)
    true_ss = "HHHHHHEEEECCCCC"
    expected = st.random_baselines(true_ss, set(), len(true_ss))["q3_random"]
    sims = [st.q3("".join(rng.permutation(list(true_ss))), true_ss) for _ in range(20000)]
    assert np.mean(sims) == pytest.approx(expected, abs=0.005)


def test_find_structure_ignores_macos_junk(tmp_path):
    (tmp_path / "AlphaFold_model_PDBs").mkdir()
    (tmp_path / "__MACOSX" / "AlphaFold_model_PDBs").mkdir(parents=True)
    (tmp_path / "AlphaFold_model_PDBs" / "2N88.pdb").write_text("END\n")
    (tmp_path / "AlphaFold_model_PDBs" / "._2N88.pdb").write_text("junk")
    (tmp_path / "__MACOSX" / "AlphaFold_model_PDBs" / "._EEHEE_rd3_1367.pdb").write_text("junk")
    assert st.find_structure("2N88.pdb", tmp_path) == tmp_path / "AlphaFold_model_PDBs" / "2N88.pdb"
    assert st.find_structure("EEHEE_rd3_1367.pdb", tmp_path) is None
    (tmp_path / "AlphaFold_model_PDBs" / "GG:run3_0396_0003.pdb").write_text("END\n")
    st._structure_index.cache_clear()
    hit = st.find_structure("GG|run3_0396_0003.pdb", tmp_path)  # the table writes '|', the archive ':'
    assert hit == tmp_path / "AlphaFold_model_PDBs" / "GG:run3_0396_0003.pdb"
    assert st.find_structure("gg|run3_0396_0003.pdb", tmp_path) is None  # nothing fuzzier than that


def _write_pdb(path, bb):
    three = {v: k for k, v in st.THREE_TO_ONE.items() if k != "MSE"}
    lines, serial = [], 1
    for k, aa in enumerate(bb.seq):
        atoms = [("N", bb.N[k]), ("CA", bb.CA[k]), ("C", bb.C[k]), ("O", bb.O[k])]
        if aa != "G":
            atoms.append(("CB", bb.CB[k]))
        for name, xyz in atoms:
            lines.append(
                f"ATOM  {serial:5d}  {name:<3s} {three[aa]} A{k + 1:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           {name[0]}"
            )
            serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def test_load_backbone_alignment(tmp_path):
    seq = "MKTAYGLLEV"
    bb = build_backbone([-57.0] * len(seq), [-47.0] * len(seq), seq=seq)
    p = tmp_path / "x.pdb"
    _write_pdb(p, bb)
    exact = st.load_backbone(p, seq)
    assert exact.match == "exact" and exact.seq == seq and exact.wt_offset == 0
    assert np.allclose(exact.CB[5], exact.CA[5])  # glycine: CA stands in for CB
    assert np.allclose(exact.CA, bb.CA, atol=1e-3)
    longer = st.load_backbone(p, seq[2:8])  # structure has extra residues
    assert longer.match == "structure_longer" and longer.seq == seq[2:8] and longer.cropped_from == 2
    assert np.allclose(longer.CA, bb.CA[2:8], atol=1e-3)
    shorter = st.load_backbone(p, "GS" + seq + "LE")  # structure is a sub-construct
    assert shorter.match == "structure_shorter" and shorter.wt_offset == 2
    with pytest.raises(ValueError, match="do not match"):
        st.load_backbone(p, "MKTAYGLLEW")
