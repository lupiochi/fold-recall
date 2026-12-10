import numpy as np
import pandas as pd

from foldrecall import data

WT = "MKVLAAGIVGLLRPDEFTWY" * 2  # 40 aa


def _row(name, wt_name, mut, seq, dg, flag="", cluster="7", dg_t=None, dg_c=None):
    return {
        "name": name,
        "aa_seq": seq,
        "mut_type": mut,
        "WT_name": wt_name,
        "WT_cluster": cluster,
        "dg": dg,
        "dg_flag": flag,
        "dg_t": dg if dg_t is None else dg_t,
        "dg_c": dg if dg_c is None else dg_c,
    }


def _sub(seq, pos, aa):
    return seq[: pos - 1] + aa + seq[pos:]


def _toy():
    rows = [_row("1ABC.pdb", "1ABC.pdb", "wt", WT, 3.0), _row("1ABC.pdb_wtm", "1ABC.pdb", "wt", WT, 3.2)]
    for pos, aa, dg in [
        (5, "P", -1.0),
        (6, "P", 2.9),
        (10, "D", 0.0),
        (11, "D", 3.1),
        (20, "K", -0.5),
        (21, "K", 3.3),
        (30, "A", 2.0),
    ]:
        mut = f"{WT[pos - 1]}{pos}{aa}"
        rows.append(
            _row(f"1ABC.pdb_{mut}", "1ABC.pdb", mut, _sub(WT, pos, aa), dg, "below" if dg == -1.0 else "")
        )
    # a background and a variant on it must never be used
    bg = _sub(WT, 3, "G")
    rows.append(_row("1ABC.pdb_V3G", "1ABC.pdb_V3G", "wt", bg, 3.0))
    return pd.DataFrame(rows)


def test_pairs_match_new_amino_acid_and_differ_in_position():
    df = _toy()
    dom = data.domain_table(df)
    assert bool(dom.loc[0, "eligible"]) and dom.loc[0, "stratum"] == "natural"
    s = data.singles(df, dom)
    assert set(s["cls"]) == {"broken", "tolerated"}  # the 2.0 variant (delta -1.0) is neither
    pairs = data.choose_pairs(s, "1ABC.pdb", np.random.default_rng(0))
    assert pairs is not None and len(pairs) == 2
    for b, t in pairs:
        assert b["mut_aa"] == t["mut_aa"] and b["pos"] != t["pos"]
        assert b["cls"] == "broken" and t["cls"] == "tolerated"
    assert len({b["mut_aa"] for b, _ in pairs}) == 2
    assert len({r["pos"] for p in pairs for r in p}) == 4


def test_backgrounds_are_not_wild_types():
    df = _toy()
    assert "1ABC.pdb_V3G" not in set(data.domain_table(df)["domain"])


def test_inconsistent_residue_is_dropped():
    df = _toy()
    bad = df.iloc[2].copy()
    bad["mut_type"] = "W5P"  # wrong wild-type residue at that position
    df = pd.concat([df, bad.to_frame().T], ignore_index=True)
    s = data.singles(df, data.domain_table(df))
    assert "W5P" not in set(s["mut_type"])


def test_shuffle_keeps_composition_and_changes_sequence():
    p = data.shuffled(WT, np.random.default_rng(1))
    assert sorted(p) == sorted(WT) and sum(a != b for a, b in zip(p, WT, strict=True)) >= 20


def test_selection_is_reproducible_and_dev_test_disjoint():
    rows = []
    for i in range(12):
        name = f"{i}ABC.pdb"
        seq = "".join(np.random.default_rng(i).choice(list(data.AA), 40))
        rows.append(_row(name, name, "wt", seq, 3.0, cluster=str(i)))
        for pos, aa, dg in [(5, "P", -1.0), (6, "P", 3.0), (10, "D", 0.0), (11, "D", 3.1)]:
            if seq[pos - 1] == aa:
                continue
            mut = f"{seq[pos - 1]}{pos}{aa}"
            rows.append(
                _row(
                    f"{name}_{mut}",
                    name,
                    mut,
                    _sub(seq, pos, aa),
                    dg,
                    "below" if dg == -1.0 else "",
                    cluster=str(i),
                )
            )
    df = pd.DataFrame(rows)
    dom = data.domain_table(df)
    s = data.singles(df, dom)
    a = data.select(dom, s, n_dev=2, n_test_per_stratum=4, seed=5, salt="x")
    b = data.select(dom, s, n_dev=2, n_test_per_stratum=4, seed=5, salt="x")
    pd.testing.assert_frame_equal(a.items, b.items)
    dev = set(a.items[a.items["split"] == "dev"]["unit"])
    test = set(a.items[a.items["split"] == "test"]["unit"])
    assert dev and test and not (dev & test)


def test_label_must_hold_in_both_protease_readouts():
    df = _toy()
    extra = _row("1ABC.pdb_Y40T", "1ABC.pdb", "Y40T", _sub(WT, 40, "T"), 3.0, dg_t=1.5, dg_c=3.1)
    df = pd.concat([df, pd.DataFrame([extra])], ignore_index=True)
    s = data.singles(df, data.domain_table(df))
    assert "Y40T" not in set(s["mut_type"])  # trypsin says unstable, chymotrypsin says fine
