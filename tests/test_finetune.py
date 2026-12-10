"""Part 2 training library and pair builder (src/foldrecall/finetune.py, steps/build_p2_pairs.py): the registered rules
as pure functions, and a synthetic mega-scale table for the builder. No GPU, no model download."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from foldrecall import finetune as ft
from foldrecall import openmodels as om

ROOT = Path(__file__).resolve().parents[1]
SEQ = "SISSRVKSKRIQLGLNQAELAQKVGTTQQSIEQLENGKTKRPRFLPELDSALGVSVDWLLN"


# ------------------------------------------------------------------------------------ pure functions
def test_learning_rate_warms_up_then_decays_to_the_floor():
    total, base = 200, 1e-4
    rates = [ft.lr_at(s, total, base) for s in range(total)]
    warmup = round(0.05 * total)
    assert rates[0] == pytest.approx(base / warmup) and rates[warmup - 1] == pytest.approx(base)
    assert all(b <= a + 1e-15 for a, b in zip(rates[warmup - 1 :], rates[warmup:], strict=False))
    assert rates[-1] == pytest.approx(0.10 * base)
    with pytest.raises(ValueError):
        ft.lr_at(total, total)


def test_pair_accuracy_counts_ties_half_and_refuses_empty_or_unequal():
    assert ft.pair_accuracy([2.0, 1.0, 0.5, 3.0], [1.0, 1.0, 0.7, 1.0]) == pytest.approx(
        (1 + 0.5 + 0 + 1) / 4
    )
    for bad in (([], []), ([1.0], [1.0, 2.0])):
        with pytest.raises(ValueError):
            ft.pair_accuracy(*bad)


def test_checkpoint_choice_is_the_best_epoch_and_the_earlier_on_a_tie():
    assert ft.select_epoch([0.60, 0.71, 0.70, 0.71]) == 1
    assert ft.select_epoch([0.5]) == 0
    for bad in ([], [0.6, float("nan")]):
        with pytest.raises(ValueError):
            ft.select_epoch(bad)


def test_epochs_cover_every_pair_once_in_a_seeded_order_that_changes_by_epoch():
    n = 37
    e0 = list(ft.epoch_batches(n, 5, 0))
    assert sorted(i for b in e0 for i in b) == list(range(n))
    assert [len(b) for b in e0] == [16, 16, 5] and len(e0) == ft.total_steps(n, 1)
    assert e0 == list(ft.epoch_batches(n, 5, 0)) and e0 != list(ft.epoch_batches(n, 5, 1))
    assert ft.total_steps(n, 4) == 12


def test_control_positions_are_far_from_the_substitution_distinct_and_keyed_on_the_item():
    positions = ft.control_positions("item-a", 61, 48)
    assert len(positions) == 3 and len(set(positions)) == 3 and positions == sorted(positions)
    assert all(abs(p - 48) >= ft.MIN_CONTROL_DISTANCE for p in positions)
    assert positions == ft.control_positions("item-a", 61, 48)  # no hidden state
    ft.control_positions("item-b", 61, 48)
    assert positions == ft.control_positions("item-a", 61, 48)  # other items do not move it
    assert positions != ft.control_positions("item-b", 61, 48) or positions != ft.control_positions(
        "item-c", 61, 48
    )
    with pytest.raises(ft.FinetuneError, match="positions are 3 or more"):
        ft.control_positions("tiny", 6, 3)


def test_masking_changes_only_the_named_residues():
    assert ft.mask_at("ABCDEF", [0, 5]) == "XBCDEX"
    masked = ft.masked_variants("item-a", SEQ, 48)
    assert set(masked) == {"p", "q1", "q2", "q3"}
    assert masked["p"][48] == "X" and masked["p"][:48] + masked["p"][49:] == SEQ[:48] + SEQ[49:]
    for key in ("q1", "q2", "q3"):
        diff = [i for i, (a, b) in enumerate(zip(SEQ, masked[key], strict=True)) if a != b]
        assert len(diff) == 1 and abs(diff[0] - 48) >= ft.MIN_CONTROL_DISTANCE and masked[key][diff[0]] == "X"
    with pytest.raises(ValueError):
        ft.mask_at("ABC", [3])
    assert ft.masking_effect(-1.0, [-3.0, -2.0, -4.0]) == pytest.approx(2.0)


def test_window_overlap_counts_sequences_not_windows():
    other = "".join(reversed(SEQ))
    assert ft.shared_windows([SEQ, other], [SEQ[10:40]], 12) == 1
    assert ft.shared_windows([other], [SEQ], 12) == 0 and ft.shared_windows([SEQ], [], 12) == 0


def test_the_open_model_reader_still_refuses_the_mask_and_the_masked_reader_allows_only_that_letter(tmp_path):
    good = tmp_path / "masked.csv"
    good.write_text(f"item_id,seq,length\na,{SEQ[:10]}X{SEQ[11:]},{len(SEQ)}\n")
    assert ft.read_masked_items(str(good)) == [("a", SEQ[:10] + "X" + SEQ[11:])]
    with pytest.raises(om.OpenArmError):
        om.read_public_items(good)
    bad = tmp_path / "bad.csv"
    bad.write_text(f"item_id,seq,length\na,{SEQ[:10]}B{SEQ[11:]},{len(SEQ)}\n")
    with pytest.raises(ft.FinetuneError):
        ft.read_masked_items(str(bad))
    wrong_columns = tmp_path / "cols.csv"
    wrong_columns.write_text(f"item_id,seq,length,label\na,{SEQ},{len(SEQ)},broken\n")
    with pytest.raises(ft.FinetuneError, match="columns"):
        ft.read_masked_items(str(wrong_columns))


# --------------------------------------------------------------------------- torch: the score and the loss
def test_score_rows_is_the_yes_no_log_odds_and_independent_of_padding():
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        """Logits at a position depend on the token there only: padding cannot matter, the index must."""

        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(12, 8)
            self.out = torch.nn.Linear(8, 12)

        def forward(self, input_ids, attention_mask):
            return type("Out", (), {"logits": self.out(self.emb(input_ids))})()

    torch.manual_seed(0)
    model = Tiny()
    rows = [[3, 4, 5], [6, 7, 8, 9, 10], [2]]
    together = ft.score_rows(model, rows, 0, [1, 2], [3])
    alone = torch.stack([ft.score_rows(model, [r], 0, [1, 2], [3])[0] for r in rows])
    assert torch.allclose(together, alone, atol=1e-6)
    logits = model(torch.tensor([rows[1]]), None).logits[0, -1]
    logp = torch.log_softmax(logits, dim=-1)
    want = torch.logsumexp(logp[[1, 2]], dim=0) - logp[3]
    assert together[1].item() == pytest.approx(want.item(), abs=1e-6)
    loss = ft.pair_loss(together[:2], together[1:])
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    assert ft.pair_loss(torch.tensor([2.0]), torch.tensor([0.0])).item() == pytest.approx(
        math.log1p(math.exp(-2.0))
    )
    assert ft.pair_loss(torch.tensor([0.0]), torch.tensor([0.0])).item() == pytest.approx(math.log(2.0))


# ------------------------------------------------------------------------------------------ the builder
def _builder():
    spec = importlib.util.spec_from_file_location("build_p2_pairs", ROOT / "steps" / "build_p2_pairs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PLAN_POSITIONS = (5, 6, 10, 11, 12, 20, 21, 30, 31, 32)  # 1-based, the positions _table_rows substitutes


def _domain_seq(seed: int, n: int = 50) -> str:
    """A random 50-mer in which no substituted position already holds D or K, so every planned variant exists."""
    letters = list(np.random.default_rng(seed).choice(list("ACDEFGHIKLMNPQRSTVWY"), size=n))
    for pos in PLAN_POSITIONS:
        letters[pos - 1] = "A"
    return "".join(letters)


def _table_rows(domain: str, seq: str, cluster: str) -> list[dict]:
    """A wild type with 2 broken and 3 tolerated substitutions to D and to K (so pairs exist for both)."""
    rows = [
        {
            "name": domain,
            "aa_seq": seq,
            "mut_type": "wt",
            "WT_name": domain,
            "WT_cluster": cluster,
            "dG_ML": "3.0",
            "deltaG_t": "3.0",
            "deltaG_c": "3.0",
        }
    ]
    plan = {
        "D": [(5, -0.8), (6, -0.9), (10, 3.1), (11, 2.9), (12, 3.0)],
        "K": [(20, -0.7), (21, -0.9), (30, 3.2), (31, 3.0), (32, 2.8)],
    }
    for aa, entries in plan.items():
        for pos, dg in entries:
            if seq[pos - 1] == aa:
                continue
            mut = f"{seq[pos - 1]}{pos}{aa}"
            variant = seq[: pos - 1] + aa + seq[pos:]
            text = "<-1" if dg < -1 else str(dg)
            rows.append(
                {
                    "name": f"{domain}_{mut}",
                    "aa_seq": variant,
                    "mut_type": mut,
                    "WT_name": domain,
                    "WT_cluster": cluster,
                    "dG_ML": text,
                    "deltaG_t": str(dg),
                    "deltaG_c": str(dg),
                }
            )
    return rows


@pytest.fixture()
def toy(tmp_path):
    domains = {
        "1AAA.pdb": ("9", _domain_seq(1)),
        "1BBB.pdb": ("8", _domain_seq(2)),
        "1CCC.pdb": ("7", _domain_seq(3)),
        "1DDD.pdb": ("6", _domain_seq(4)),
        "1EEE.pdb": ("5", _domain_seq(5)),
    }
    rows = [r for d, (c, s) in domains.items() for r in _table_rows(d, s, c)]
    table = tmp_path / "table.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    bench = [{"domain": "1AAA.pdb", "unit": "c9", "seq": domains["1AAA.pdb"][1]}]
    items = tmp_path / "items_private.csv"
    pd.DataFrame(bench).to_csv(items, index=False)
    pool = pd.DataFrame(
        [
            {"domain": "1BBB.pdb", "unit": "c8", "stratum": "natural", "eligible": True, "min_evalue": 0.5},
            {"domain": "1CCC.pdb", "unit": "c7", "stratum": "natural", "eligible": True, "min_evalue": 0.9},
            {
                "domain": "1DDD.pdb",
                "unit": "c6",
                "stratum": "natural",
                "eligible": True,
                "min_evalue": 1e-6,
            },  # related
            {"domain": "1EEE.pdb", "unit": "c5", "stratum": "natural", "eligible": False, "min_evalue": 0.7},
        ]
    )
    pool_csv = tmp_path / "pool.csv"
    pool.to_csv(pool_csv, index=False)
    return table, items, pool_csv, tmp_path / "out"


def test_the_builder_pairs_the_same_new_amino_acid_keeps_validation_out_and_swaps_roles_for_f0(
    toy, monkeypatch
):
    table, items, pool, out = toy
    builder = _builder()
    monkeypatch.setitem(ft.TRAIN, "n_validation_units", 1)
    args = type("A", (), {"table": str(table), "items": str(items), "pool": str(pool), "out_dir": str(out)})()
    manifest = builder.build(args)
    val = pd.read_csv(out / "pairs_val.csv")
    f1, f0, f3 = (pd.read_csv(out / f"pairs_{a}_train.csv") for a in ("F1", "F0", "F3"))
    # P_clean = {1BBB, 1CCC} (1DDD is related, 1EEE is not eligible); one validation unit, so one domain each way.
    assert set(val["domain"]) | set(f1["domain"]) == {"1BBB.pdb", "1CCC.pdb"}
    assert not set(val["domain"]) & set(f1["domain"]) and not set(val["domain"]) & set(f3["domain"])
    assert "1DDD.pdb" in set(f3["domain"]) and "1DDD.pdb" not in set(f1["domain"]) | set(val["domain"])
    assert "1AAA.pdb" not in set(f3["domain"]) | set(val["domain"])  # the benchmark domain
    for frame in (val, f1, f3):
        for row in frame.itertuples():
            assert row.pos_mut[-1] == row.neg_mut[-1] == row.new_aa and row.pos_mut != row.neg_mut
            assert len(row.pos_seq) == len(row.neg_seq) and row.pos_dg > row.neg_dg  # tolerated above broken
    assert len(f1) == 2 * 3 * 2 and len(f1) == len(f0)  # 2 aa x (2 broken x 3 tolerated)
    assert set(f0["pos_seq"]) | set(f0["neg_seq"]) == set(f1["pos_seq"]) | set(f1["neg_seq"])
    swapped = f0["pos_seq"] != f1["pos_seq"]
    assert 0 < swapped.sum() < len(f0)  # some, not all
    assert manifest["files"]["pairs_F0_train.csv"]["share_of_pairs_with_swapped_roles"] == pytest.approx(
        swapped.mean()
    )
    assert (
        json.loads((out / "manifest.json").read_text())["validation_domains"]
        == manifest["validation_domains"]
    )
    assert all(v["sequences_sharing_a_12mer_with_the_benchmark"] == 0 for v in manifest["files"].values())


def test_the_builder_stops_when_a_clean_arm_shares_a_window_with_the_benchmark(toy, monkeypatch):
    table, items, pool, out = toy
    builder = _builder()
    monkeypatch.setitem(ft.TRAIN, "n_validation_units", 1)
    bench_seq = pd.read_csv(items)["seq"].iloc[0]
    df = pd.read_csv(table)
    # Make 1BBB carry a 14-residue stretch of the benchmark wild type (positions 35-48, away from every substituted
    # position, in the wild type and in all its variants): the clean arms must refuse it.
    for i, row in df[df["WT_name"] == "1BBB.pdb"].iterrows():
        s = row["aa_seq"]
        df.loc[i, "aa_seq"] = s[:34] + bench_seq[:14] + s[48:]
    df.to_csv(table, index=False)
    args = type("A", (), {"table": str(table), "items": str(items), "pool": str(pool), "out_dir": str(out)})()
    with pytest.raises(ft.FinetuneError, match="share a 12-residue window"):
        builder.build(args)
