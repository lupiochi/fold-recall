"""CPU-only checks of the reference scores: no downloads, a random-weight ESM for the masking logic."""

import cmath
import math

import numpy as np
import pandas as pd
import pytest

from foldrecall import baselines as bl

# Token order of the ESM-2 checkpoints (vocab.txt); only the layout matters here.
ESM_TOKENS = [
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    *"LAGVSERTIDPKQNFYMHWCXBUZO",
    ".",
    "-",
    "<null_1>",
    "<mask>",
]
VOCAB = bl.Vocab({t: i for i, t in enumerate(ESM_TOKENS)}, cls=0, eos=2, mask=32)
WT = "MKVLAAGIVGLLRPDEFTWYSNQH"


def _sub(seq: str, pos: int, aa: str) -> str:
    return seq[: pos - 1] + aa + seq[pos:]


def _items() -> pd.DataFrame:
    """Two domains, two pairs each; a pair shares the new residue and differs in position."""
    rows = []
    for dom, stratum, wt in (("1ABC.pdb", "natural", WT), ("des_1", "designed", WT[::-1])):
        base = {"domain": dom, "stratum": stratum, "split": "test"}
        rows.append({**base, "kind": "wt", "pair": -1, "seq": wt, "mutation": ""})
        rows.append({**base, "kind": "shuffled", "pair": -1, "seq": wt[5:] + wt[:5], "mutation": ""})
        for pair, (aa, pb, pt) in enumerate((("P", 4, 9), ("D", 12, 20))):
            for kind, pos in (("broken", pb), ("tolerated", pt)):
                rows.append(
                    {
                        **base,
                        "kind": kind,
                        "pair": pair,
                        "seq": _sub(wt, pos, aa),
                        "mutation": f"{wt[pos - 1]}{pos}{aa}",
                    }
                )
    it = pd.DataFrame(rows)
    it["item_id"] = [f"id{i:03d}" for i in range(len(it))]
    return it


# ---- mutations and table lookups ----------------------------------------------------------------------
def test_parse_and_apply_mutation():
    m = bl.parse_mutation("L12P")
    assert (m.wt, m.pos, m.new) == ("L", 12, "P")
    assert bl.apply_mutation(WT, m) == WT[:11] + "P" + WT[12:]
    with pytest.raises(ValueError):
        bl.parse_mutation("L12")
    with pytest.raises(ValueError):
        bl.parse_mutation("")
    with pytest.raises(ValueError):
        bl.apply_mutation(WT, bl.parse_mutation("A12P"))  # position 12 is L, not A
    with pytest.raises(ValueError):
        bl.apply_mutation(WT, bl.parse_mutation("L99P"))


def test_hydropathy_scores_by_hand():
    m = bl.parse_mutation("L12P")
    assert bl.kd_delta(m) == pytest.approx(-1.6 - 3.8)  # proline -1.6, leucine 3.8
    assert bl.wt_hydrophobic(m) == pytest.approx(-3.8)
    charged = bl.parse_mutation("D15I")
    assert bl.kd_delta(charged) == pytest.approx(4.5 + 3.5)
    assert bl.wt_hydrophobic(charged) == pytest.approx(3.5)
    assert set(bl.KYTE_DOOLITTLE) == set(bl.AA) == set(bl.EISENBERG)
    assert max(bl.KYTE_DOOLITTLE, key=bl.KYTE_DOOLITTLE.get) == "I"
    assert min(bl.KYTE_DOOLITTLE, key=bl.KYTE_DOOLITTLE.get) == "R"


def test_blosum62_lookup():
    assert bl.blosum62(bl.parse_mutation("L12P")) == -3.0
    assert bl.blosum62(bl.parse_mutation("D15E")) == 2.0
    assert bl.blosum62(bl.parse_mutation("A5V")) == 0.0
    assert bl.blosum62(bl.parse_mutation("W19F")) == 1.0
    assert bl.blosum62(bl.parse_mutation("I8V")) == bl.blosum62(bl.Mutation("V", 8, "I")) == 3.0


# ---- hydrophobic moment -------------------------------------------------------------------------------
def test_moment_hand_examples():
    # Two residues half a turn apart: I (1.38) and R (-2.53) point the same way once R is flipped.
    assert bl.window_moment("IR", 180.0, window=2) == pytest.approx((1.38 + 2.53) / 2)
    # Quarter turns: I at 0, A at 90, R at 180, A at 270 -> (1.38 + 2.53, 0.62 - 0.62).
    assert bl.window_moment("IARA", 90.0, window=4) == pytest.approx(3.91 / 4)
    # A perfectly balanced wheel has no moment.
    assert bl.window_moment("IRIR", 90.0, window=4) == pytest.approx(0.0, abs=1e-12)
    # Two windows, "IARA" (3.91 / 4) and "ARAA" (|(0, -2.53 - 0.62)| / 4): the score is their mean.
    assert bl.window_moment("IARAA", 90.0, window=4) == pytest.approx((3.91 / 4 + 3.15 / 4) / 2)
    # A uniform sequence: geometric sum of 11 unit vectors 100 degrees apart, times H(A) = 0.62.
    expected = 0.62 * abs(math.sin(math.radians(550)) / math.sin(math.radians(50))) / 11
    assert bl.window_moment("A" * 11, 100.0) == pytest.approx(expected)
    assert expected == pytest.approx(0.012777, abs=1e-6)


def test_moment_matches_brute_force_and_takes_the_larger_angle():
    rng = np.random.default_rng(3)
    seq = "".join(rng.choice(list(bl.AA), 37))
    for angle in bl.MOMENT_ANGLES:
        per_window = []
        for start in range(len(seq) - 11 + 1):
            z = sum(
                bl.EISENBERG[a] * cmath.exp(1j * math.radians(angle) * n)
                for n, a in enumerate(seq[start : start + 11])
            )
            per_window.append(abs(z) / 11)
        assert len(per_window) == 27
        assert bl.window_moment(seq, angle) == pytest.approx(sum(per_window) / 27)
    assert bl.hydrophobic_moment(seq) == max(bl.window_moment(seq, 100.0), bl.window_moment(seq, 160.0))
    strand = "IRIRIRIRIRI"  # alternating: strand-like, not helix-like
    assert bl.window_moment(strand, 160.0) > 3 * bl.window_moment(strand, 100.0)
    assert bl.hydrophobic_moment(strand) == pytest.approx(0.97993, abs=2e-4)
    assert bl.hydrophobic_moment("IR") == bl.window_moment("IR", 160.0, window=2)  # shorter than a window
    with pytest.raises(KeyError):
        bl.hydrophobic_moment("AXA")


# ---- pair accuracy ------------------------------------------------------------------------------------
def test_pair_accuracy_counts_ties_as_half():
    it = _items()
    pr = it[it["kind"].isin(bl.PAIR_KINDS)]
    # pairs in order: tolerated higher, tie, tolerated lower, tolerated higher
    values = {"broken": [0.0, 1.5, 2.0, -1.0], "tolerated": [1.0, 1.5, 1.0, -0.5]}
    score = {}
    for i, (_, g) in enumerate(pr.groupby(["domain", "pair"], sort=False)):
        for _, r in g.iterrows():
            score[r["item_id"]] = values[r["kind"]][i]
    o = bl.pair_outcomes(it, pd.Series(score))
    assert sorted(o["outcome"]) == [0.0, 0.5, 1.0, 1.0]
    assert bl.pair_accuracy(o) == {"n_pairs": 4, "accuracy": 0.625, "ties": 1}
    assert set(o["stratum"]) == {"natural", "designed"}


def test_pair_outcomes_refuses_missing_scores_and_broken_pairs():
    it = _items()
    ids = it.loc[it["kind"].isin(bl.PAIR_KINDS), "item_id"]
    full = pd.Series(np.arange(len(ids), dtype=float), index=ids.to_numpy())
    bl.pair_outcomes(it, full)
    with pytest.raises(ValueError):
        bl.pair_outcomes(it, full.iloc[1:])  # one item without a score
    nan = full.copy()
    nan.iloc[0] = np.nan
    with pytest.raises(ValueError):
        bl.pair_outcomes(it, nan)
    lonely = it.drop(index=it[it["kind"] == "tolerated"].index[0])
    with pytest.raises(ValueError):
        bl.pair_outcomes(lonely, full)  # a broken item without its partner


def test_mut_identity_is_exactly_chance_on_matched_pairs():
    it = _items()
    scores = bl.cheap_scores(it)
    o = bl.pair_outcomes(it, scores.set_index("item_id")["mut_identity"])
    assert (o["outcome"] == 0.5).all() and bl.pair_accuracy(o)["accuracy"] == 0.5
    # and it is not chance by accident: break the matching of one pair and it stops tying
    unmatched = it.copy()
    row = unmatched.index[(unmatched["kind"] == "tolerated") & (unmatched["pair"] == 0)][0]
    unmatched.loc[row, "mutation"] = unmatched.loc[row, "mutation"][:-1] + "W"
    o2 = bl.pair_outcomes(unmatched, bl.cheap_scores(unmatched).set_index("item_id")["mut_identity"])
    assert (o2["outcome"] != 0.5).sum() == 1


def test_cheap_scores_leave_controls_empty_and_sanity_table_shape():
    it = _items()
    scores = bl.cheap_scores(it)
    controls = it["kind"].isin(["wt", "shuffled"]).to_numpy()
    for m in ("blosum62", "kd_delta", "wt_hydrophobic", "mut_identity"):
        assert scores.loc[controls, m].isna().all() and scores.loc[~controls, m].notna().all()
    assert scores["hydrophobic_moment"].notna().all()
    table = bl.sanity_table(it, scores, ["hydrophobic_moment", "mut_identity", "wt_hydrophobic"])
    assert len(table) == 3 * 3  # methods x (all, designed, natural)
    row = table[(table["method"] == "mut_identity") & (table["stratum"] == "all")].iloc[0]
    assert (row["n_pairs"], row["accuracy"], row["ties"], row["group"]) == (4, 0.5, 4, "wt_informed")
    assert set(table.loc[table["stratum"] != "all", "n_pairs"]) == {2}
    assert set(table.loc[table["method"] == "hydrophobic_moment", "group"]) == {"variant_only"}


def test_check_items_catches_inconsistent_tables():
    it = _items()
    bl.check_items(it)
    assert bl.wild_types(it) == {"1ABC.pdb": WT, "des_1": WT[::-1]}
    wrong = it.copy()
    row = wrong.index[wrong["kind"] == "broken"][0]
    wrong.loc[row, "seq"] = _sub(wrong.loc[row, "seq"], 2, "W")  # a second, undeclared change
    with pytest.raises(ValueError):
        bl.check_items(wrong)
    dup = it.copy()
    dup.loc[1, "item_id"] = dup.loc[0, "item_id"]
    with pytest.raises(ValueError):
        bl.check_items(dup)
    with pytest.raises(ValueError):
        bl.check_items(it[it["kind"] != "wt"])  # no wild type to compare with


# ---- pLDDT bookkeeping --------------------------------------------------------------------------------
def test_mean_plddt_ignores_atoms_that_do_not_exist():
    plddt = np.full((3, 37), 0.9)
    exists = np.zeros((3, 37))
    exists[:, :4] = 1
    plddt[:, 4:] = 0.0  # empty slots must not pull the mean down
    plddt[0, :4] = 0.5
    assert bl.mean_plddt(plddt, exists) == pytest.approx((0.5 * 4 + 0.9 * 8) / 12)
    with pytest.raises(ValueError):
        bl.mean_plddt(plddt, exists[:2])
    with pytest.raises(ValueError):
        bl.mean_plddt(plddt, np.zeros((3, 37)))


def test_plddt_factor_reads_the_scale_from_the_maximum():
    assert bl.plddt_factor(0.93) == 100.0
    assert bl.plddt_factor(93.0) == 1.0
    for bad in (0.0, -1.0, 250.0):
        with pytest.raises(ValueError):
            bl.plddt_factor(bad)


# ---- ESM masking --------------------------------------------------------------------------------------
def test_encode_and_mask_positions():
    tokens = VOCAB.encode("LAGV")
    assert tokens.tolist() == [0, 4, 5, 6, 7, 2]
    x = bl.masked_inputs(tokens, VOCAB.mask)
    assert x.shape == (4, 6)
    assert (x[:, 0] == 0).all() and (x[:, -1] == 2).all()  # <cls> and <eos> are never masked
    for i in range(4):
        assert x[i, i + 1] == 32 and (x[i] == 32).sum() == 1
        keep = np.arange(6) != i + 1
        assert (x[i, keep] == tokens[keep]).all()
    assert tokens.tolist() == [0, 4, 5, 6, 7, 2]  # the input is not modified
    with pytest.raises(ValueError):
        VOCAB.encode("LAXV")
    with pytest.raises(ValueError):
        VOCAB.encode("")


@pytest.fixture(scope="module")
def tiny_esm():
    """A two-layer ESM-2 with random weights: enough to test which position each number comes from."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.EsmConfig(
        vocab_size=33,
        mask_token_id=32,
        pad_token_id=1,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=1026,
        position_embedding_type="rotary",
        token_dropout=True,
        emb_layer_norm_before=False,
    )
    model = transformers.EsmForMaskedLM(cfg).eval()
    with torch.no_grad():  # default init is nearly linear: make residues interact
        for p in model.parameters():
            if p.ndim >= 2:
                p.mul_(10.0)
    return model


def test_masked_logprobs_come_from_the_masked_position(tiny_esm):
    torch = pytest.importorskip("torch")
    seq = "MKVLAAGIVGLLRPDEFTWY"
    lp = bl.masked_logprobs(tiny_esm, VOCAB, seq)
    assert lp.shape == (len(seq), 33)
    assert np.allclose(np.exp(lp).sum(axis=1), 1.0, atol=1e-4)
    # Independent one-at-a-time reference, written without the batching code.
    ids = VOCAB.encode(seq)
    for i in (0, 7, len(seq) - 1):
        one = torch.tensor(ids).unsqueeze(0).clone()
        one[0, i + 1] = VOCAB.mask
        with torch.no_grad():
            ref = torch.log_softmax(tiny_esm(input_ids=one).logits[0, i + 1], dim=-1).numpy()
        assert np.allclose(lp[i], ref, atol=1e-4)
    # Row i must not depend on the residue at i (it is hidden); every other row must.
    other = seq[:7] + "W" + seq[8:]
    lp2 = bl.masked_logprobs(tiny_esm, VOCAB, other)
    assert np.allclose(lp[7], lp2[7], atol=1e-4)
    changed = [float(np.abs(lp[j] - lp2[j]).max()) for j in range(len(seq)) if j != 7]
    assert min(changed) > 1e-2
    # Chunking is bookkeeping only.
    assert np.allclose(lp, bl.masked_logprobs(tiny_esm, VOCAB, seq, batch_size=3), atol=1e-4)
    assert np.array_equal(lp, bl.masked_logprobs(tiny_esm, VOCAB, seq))  # same call, same numbers


def test_pll_and_llr_from_logprobs(tiny_esm):
    seq = "MKVLAAGIVGLLRPDEFTWY"
    lp = bl.masked_logprobs(tiny_esm, VOCAB, seq)
    by_hand = sum(lp[i, VOCAB.ids[a]] for i, a in enumerate(seq)) / len(seq)
    assert bl.pll(lp, VOCAB, seq) == pytest.approx(by_hand)
    assert bl.pll(lp, VOCAB, seq) < 0
    m = bl.parse_mutation("L4P")
    assert bl.llr(lp, VOCAB, seq, m) == pytest.approx(lp[3, VOCAB.ids["P"]] - lp[3, VOCAB.ids["L"]])
    assert bl.llr(lp, VOCAB, seq, bl.Mutation("L", 4, "L")) == 0.0
    back = bl.masked_logprobs(tiny_esm, VOCAB, bl.apply_mutation(seq, m))
    # The masked context is identical for the forward and the reverse mutation, so the ratios cancel.
    assert bl.llr(back, VOCAB, bl.apply_mutation(seq, m), bl.Mutation("P", 4, "L")) == pytest.approx(
        -bl.llr(lp, VOCAB, seq, m), abs=1e-4
    )
    with pytest.raises(ValueError):
        bl.llr(lp, VOCAB, seq, bl.parse_mutation("A4P"))  # wrong wild-type residue
    with pytest.raises(ValueError):
        bl.pll(lp, VOCAB, seq[:-1])
