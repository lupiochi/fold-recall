"""Part 2 analysis (src/foldrecall/part2.py) and the masked-item builder / scorer scripts: the registered rules on small
synthetic tables. No GPU, no model download."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from foldrecall import finetune as ft
from foldrecall import openmodels as om
from foldrecall import part2

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "steps" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------------------------ pool and relatedness
def toy_pool():
    return pd.DataFrame(
        {
            "domain": ["A", "B", "C", "D"],
            "eligible": [True, True, True, False],
            "min_evalue": [1e-5, 0.5, 5e-4, 1e-9],
        }
    )  # A, C related and eligible; B clean; D not eligible


def toy_related():
    return pd.DataFrame(
        {
            "pool_domain": ["A", "A", "C", "B", "D"],
            "benchmark_domain": ["T1", "T2", "T2", "T3", "T4"],
            "identity": 0.3,
            "coverage": 0.8,
            "evalue": [1e-6, 5e-4, 2e-4, 0.05, 1e-9],
        }
    )


def test_related_test_domains_are_those_near_an_eligible_wide_only_domain():
    # T1, T2 through A and C; T3 only at E = 0.05 through the clean B; T4 only through a domain that is not eligible
    assert part2.related_test_domains(toy_pool(), toy_related()) == {"T1", "T2"}


def test_nearest_evalue_uses_only_domains_the_arm_trained_on():
    nearest = part2.nearest_evalue(toy_related(), ["B", "C"], ["T1", "T2", "T3"])
    assert (
        nearest["T1"] == math.inf
        and nearest["T2"] == pytest.approx(2e-4)
        and nearest["T3"] == pytest.approx(0.05)
    )
    assert [part2.evalue_bin(x) for x in (nearest["T2"], nearest["T3"], nearest["T1"])] == list(
        part2.EVALUE_BINS
    )


def test_a_pool_file_other_than_the_registered_one_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "pool.csv"
    path.write_text("domain\nA\n")
    with pytest.raises(ft.FinetuneError, match="not the registered"):
        part2.check_registered(path, "p2_pool_domains.csv")
    import hashlib

    monkeypatch.setitem(
        part2.REGISTERED_SHA256, "p2_pool_domains.csv", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert part2.check_registered(path, "p2_pool_domains.csv")


def test_learned_needs_a_trained_epoch_above_the_floor():
    curve = [
        {"epoch": 0, "val_accuracy": 0.60},
        {"epoch": 1, "val_accuracy": 0.54},
        {"epoch": 2, "val_accuracy": 0.55},
    ]
    assert not part2.learned(curve)  # epoch 0 does not count, and 0.55 does not exceed the floor
    assert part2.learned(curve + [{"epoch": 3, "val_accuracy": 0.56}])
    assert not part2.learned([{"epoch": 0, "val_accuracy": 0.9}])


# ------------------------------------------------------------------------------------ masking test
def mask_tables(effects, n_units=6, missing=None):
    """A masked-item table and scores in which each unit has one broken and one tolerated variant; the broken variant
    gets D = effects[0] and the tolerated one D = effects[1] (s_p = D, every control 0)."""
    private, scores = [], {}
    for u in range(n_units):
        for kind, effect in (("broken", effects[0]), ("tolerated", effects[1])):
            base = f"u{u}-{kind}"
            for which in ("p", "q1", "q2", "q3"):
                mask_id = f"{base}-{which}"
                private.append(
                    {
                        "mask_id": mask_id,
                        "base_item_id": base,
                        "which": which,
                        "domain": f"d{u}",
                        "unit": f"c{u}",
                        "kind": kind,
                        "pair": 0,
                    }
                )
                scores[mask_id] = effect + 0.01 * u if which == "p" else 0.0
    if missing:
        scores[missing] = math.nan
    return pd.DataFrame(private), pd.Series(scores)


def test_masking_effect_table_has_D_equal_to_masked_substitution_minus_mean_of_controls():
    private, scores = mask_tables((2.0, 0.5))
    scores["u0-broken-q1"], scores["u0-broken-q2"], scores["u0-broken-q3"] = 1.0, 2.0, 3.0
    table = part2.masking_table(private, scores).set_index("base_item_id")
    assert table.loc["u0-broken", "D"] == pytest.approx(2.0 - 2.0)
    assert table.loc["u1-broken", "D"] == pytest.approx(2.01)
    assert len(table) == 12 and table["D"].notna().all()


def test_masking_test_is_positive_when_masking_helps_broken_variants_more_and_is_exact_for_few_units():
    private, scores = mask_tables((2.0, 0.5), n_units=6)
    row = part2.masking_test(part2.masking_table(private, scores), None, {"model": "F1"}, tested=True)
    assert row["diff"] == pytest.approx(1.5) and row["units_positive"] == 6 and row["n_units"] == 6
    assert row["p_method"] == "exact" and row["p"] == pytest.approx(2 / 2**6)
    assert row["ci_low"] > 0 and row["mean_D_broken"] > row["mean_D_tolerated"]
    descriptive = part2.masking_test(
        part2.masking_table(private, scores), None, {"model": "F0"}, tested=False
    )
    assert math.isnan(descriptive["p"]) and descriptive["diff"] == pytest.approx(row["diff"])


def test_masking_test_is_near_zero_without_an_effect_and_drops_variants_with_a_missing_score():
    private, scores = mask_tables((1.0, 1.0), n_units=6, missing="u2-tolerated-q3")
    table = part2.masking_table(private, scores)
    assert int(table["D"].isna().sum()) == 1
    row = part2.masking_test(table, None, {"model": "x"}, tested=True)
    assert row["n_missing"] == 1 and row["n_units"] == 5 and row["n_units_total"] == 6
    assert abs(row["diff"]) < 0.03 and row["p"] > 0.05


def test_masking_test_can_merge_domains_into_corrected_units():
    private, scores = mask_tables((2.0, 0.5), n_units=6)
    merged = {f"d{u}": f"m{u // 2}" for u in range(6)}
    row = part2.masking_test(part2.masking_table(private, scores), merged, {"model": "F1"}, tested=True)
    assert row["n_units"] == 3 and row["diff"] == pytest.approx(1.5)


def test_masking_table_refuses_a_table_without_its_columns_or_without_controls():
    private, scores = mask_tables((1.0, 0.0))
    with pytest.raises(ft.FinetuneError, match="lacks"):
        part2.masking_table(private.drop(columns=["kind"]), scores)
    with pytest.raises(ft.FinetuneError, match="q3"):
        part2.masking_table(private[private["which"] != "q3"], scores)


# ------------------------------------------------------------------------------------ related versus other pairs
def test_gain_contrast_finds_a_larger_gain_on_related_pairs_and_none_when_the_gains_are_equal():
    units = np.repeat(np.arange(40), 2)
    related = np.repeat(np.arange(40) < 15, 2)
    gain = np.where(related, 0.5, 0.0)
    out = part2.gain_contrast(gain, related, units)
    assert out["gain_related"] == pytest.approx(0.5) and out["gain_other"] == pytest.approx(0.0)
    assert out["difference"] == pytest.approx(0.5) and out["ci_low"] > 0 and out["excludes_zero"]
    assert out["n_units_related"] == 15 and out["n_units_other"] == 25 and out["n_draws_discarded"] == 0
    # equal means in both groups (units alternate +0.25 and -0.25, 8 and 8 on one side, 12 and 12 on the other) but
    # real spread between units: the observed difference is exactly 0 and its interval straddles 0
    related = np.repeat(np.arange(40) < 16, 2)
    alternating = np.repeat(np.where(np.arange(40) % 2 == 0, 0.25, -0.25), 2)
    flat = part2.gain_contrast(alternating, related, units)
    assert flat["difference"] == pytest.approx(0.0) and flat["ci_low"] < 0 < flat["ci_high"]
    assert not flat["excludes_zero"]


def test_gain_contrast_is_seeded_and_empty_when_one_side_has_no_unit():
    units = np.repeat(np.arange(10), 2)
    related = np.repeat(np.arange(10) < 3, 2)
    gain = np.linspace(-1, 1, 20)
    assert part2.gain_contrast(gain, related, units) == part2.gain_contrast(gain, related, units)
    none = part2.gain_contrast(gain, np.zeros(20, bool), units)
    assert math.isnan(none["difference"]) and none["n_units_related"] == 0 and not none["excludes_zero"]
    with pytest.raises(ValueError):
        part2.gain_contrast(gain, related[:-1], units)


def test_gain_contrast_counts_a_unit_on_both_sides_when_it_has_both_kinds_of_pairs():
    units = np.array([0, 0, 1, 1, 2, 2])
    related = np.array([True, False, True, False, False, False])
    gain = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    out = part2.gain_contrast(gain, related, units, n_boot=200)
    assert out["n_units_related"] == 2 and out["n_units_other"] == 3
    assert out["gain_related"] == pytest.approx(1.0) and out["gain_other"] == pytest.approx(0.0)


# ------------------------------------------------------------------------------------ reading rules
def make_rows(t1, t2, t3):
    rows = []
    for name, (diff, p) in (("T1", t1), ("T2", t2), ("T3", t3)):
        rows.append({"comparison": name, "units": "corrected", "diff": diff, "p_holm": p})
    return pd.DataFrame(rows)


GOOD_MASK = {"diff": 0.4, "p": 0.01}
GOOD_CONTRAST = {"difference": 0.1, "excludes_zero": True}


def test_training_teaches_reading_only_when_t1_t2_and_the_masking_test_all_hold():
    out = part2.reading_rules(
        make_rows((0.1, 0.01), (0.08, 0.03), (0.0, 0.9)), GOOD_MASK, GOOD_CONTRAST, True
    )
    assert out["training_teaches_reading_the_substitution"] and not out["F3_helps_on_the_related_pairs"]
    no_mask = part2.reading_rules(
        make_rows((0.1, 0.01), (0.08, 0.03), (0.0, 0.9)), {"diff": 0.4, "p": 0.2}, GOOD_CONTRAST, True
    )
    assert not no_mask["training_teaches_reading_the_substitution"]
    wrong_sign = part2.reading_rules(
        make_rows((0.1, 0.01), (-0.08, 0.03), (0.0, 0.9)), GOOD_MASK, GOOD_CONTRAST, True
    )
    assert not wrong_sign["training_teaches_reading_the_substitution"]


def test_a_gain_that_the_permuted_label_arm_matches_is_not_the_substitution():
    out = part2.reading_rules(make_rows((0.1, 0.01), (0.01, 0.6), (0.0, 0.9)), GOOD_MASK, GOOD_CONTRAST, True)
    assert out["what_was_learned_is_not_the_substitution"]
    assert not out["training_teaches_reading_the_substitution"]


def test_relatives_help_needs_the_related_gain_to_exceed_the_other_gain_with_an_interval_off_zero():
    base = make_rows((0.1, 0.01), (0.08, 0.03), (0.12, 0.02))
    helped = part2.reading_rules(base, GOOD_MASK, GOOD_CONTRAST, True)
    assert (
        helped["F3_helps_on_the_related_pairs"]
        and helped["trained_model_is_helped_by_relatives_of_the_test_proteins"]
    )
    more_domains_only = part2.reading_rules(
        base, GOOD_MASK, {"difference": 0.02, "excludes_zero": False}, True
    )
    assert more_domains_only["F3_helps_on_the_related_pairs"]
    assert not more_domains_only["trained_model_is_helped_by_relatives_of_the_test_proteins"]
    other_side = part2.reading_rules(base, GOOD_MASK, {"difference": -0.2, "excludes_zero": True}, True)
    assert not other_side["trained_model_is_helped_by_relatives_of_the_test_proteins"]


def test_an_arm_that_never_beat_the_floor_is_reported_as_not_learned_and_a_missing_row_is_an_error():
    out = part2.reading_rules(
        make_rows((0.1, 0.01), (0.08, 0.03), (0.0, 0.9)), GOOD_MASK, GOOD_CONTRAST, False
    )
    assert out["F1_reported_as_not_learned"] is True
    with pytest.raises(ft.FinetuneError, match="expected one row"):
        part2.reading_rules(
            make_rows((0.1, 0.01), (0.08, 0.03), (0.0, 0.9)).iloc[:2], GOOD_MASK, GOOD_CONTRAST, True
        )


# ------------------------------------------------------------------------------------ the masked-item builder
LETTERS = "ACDEFGHIKLMNPQRSTVWY"


def toy_items():
    rng = np.random.default_rng(3)
    rows = []
    for d in range(3):
        wt = "".join(rng.choice(list(LETTERS), size=44))
        for kind, position in (("broken", 10), ("tolerated", 20)):
            new = "W"
            seq = wt[: position - 1] + new + wt[position:]
            rows.append(
                {
                    "item_id": f"d{d}-{kind}",
                    "seq": seq,
                    "split": "test" if d else "dev",
                    "kind": kind,
                    "mutation": f"{wt[position - 1]}{position}{new}",
                    "domain": f"dom{d}",
                    "unit": f"c{d}",
                    "pair": 0,
                    "dg": 1.0,
                }
            )
        rows.append(
            {
                "item_id": f"d{d}-wt",
                "seq": wt,
                "split": "test" if d else "dev",
                "kind": "wt",
                "mutation": "",
                "domain": f"dom{d}",
                "unit": f"c{d}",
                "pair": -1,
                "dg": 3.0,
            }
        )
    return pd.DataFrame(rows)


def test_the_builder_masks_the_substituted_residue_and_three_distant_ones_for_test_variants_only(tmp_path):
    builder = load_script("build_p2_mask_items")
    items = toy_items()
    path = tmp_path / "items_private.csv"
    items.to_csv(path, index=False)
    public, private = builder.build(str(path), str(tmp_path / "out"))
    assert len(public) == 4 * 4 and set(private["base_item_id"]) == {
        "d1-broken",
        "d1-tolerated",
        "d2-broken",
        "d2-tolerated",
    }
    assert set(private["which"]) == {"p", "q1", "q2", "q3"} and (public["seq"].str.count("X") == 1).all()
    for row in private.itertuples():
        variant = items.set_index("item_id").loc[row.base_item_id, "seq"]
        masked = public.set_index("item_id").loc[row.mask_id, "seq"]
        at = masked.index("X")
        assert masked[:at] + variant[at] + masked[at + 1 :] == variant
        if row.which == "p":
            assert at + 1 == row.position and variant[at] == row.new_aa
        else:
            assert abs(at + 1 - row.position) >= ft.MIN_CONTROL_DISTANCE
    assert sorted(public.columns) == sorted(om.PUBLIC_COLUMNS)
    assert ft.read_masked_items(str(tmp_path / "out" / "items_mask_public.csv")) == list(
        zip(public["item_id"], public["seq"], strict=True)
    )
    with pytest.raises(om.OpenArmError):  # arm O's reader still refuses the mask letter
        om.read_public_items(tmp_path / "out" / "items_mask_public.csv")
    again, _ = builder.build(str(path), str(tmp_path / "out2"))
    assert again["seq"].tolist() == public["seq"].tolist()  # the draw is keyed on the item, not on the run
    dev_public, dev_private = builder.build(str(path), str(tmp_path / "out_dev"), split="dev")
    assert set(dev_private["base_item_id"]) == {"d0-broken", "d0-tolerated"} and len(dev_public) == 8
    with pytest.raises(ft.FinetuneError, match="split"):
        builder.build(str(path), str(tmp_path / "out_x"), split="train")


def test_the_builder_refuses_a_mutation_that_does_not_match_the_variant(tmp_path):
    builder = load_script("build_p2_mask_items")
    items = toy_items()
    items.loc[items["item_id"] == "d1-broken", "mutation"] = (
        "A60W"  # position 60 is outside a 44-residue domain
    )
    path = tmp_path / "items_private.csv"
    items.to_csv(path, index=False)
    with pytest.raises(ft.FinetuneError, match="does not hold"):
        builder.build(str(path), str(tmp_path / "out"))


# ------------------------------------------------------------------------------------ the scorer's argument checks
def test_the_scorer_checks_its_arguments_before_loading_anything(tmp_path):
    scorer = load_script("score_p2")

    def run(*extra):
        return scorer.run(scorer.parse_args(["--out-dir", str(tmp_path), *extra]))

    with pytest.raises(ft.FinetuneError, match="adapter-dir"):
        run("--arm", "F1", "--masked-items", "m.csv")
    with pytest.raises(ft.FinetuneError, match="adapter-dir"):
        run("--arm", "F1", "--shuffled-items", "s.csv")
    with pytest.raises(ft.FinetuneError, match="adapter-dir"):
        run("--arm", "base", "--adapter-dir", str(tmp_path), "--masked-items", "m.csv")
    with pytest.raises(ft.FinetuneError, match="only the masked and shuffled items"):
        run("--arm", "base", "--items", "i.csv", "--test-ids", "t.csv")
    with pytest.raises(ft.FinetuneError, match="nothing to score"):
        run("--arm", "base")


# ------------------------------------------------------------------------------------ the composition control
def test_shuffles_are_permutations_that_differ_are_distinct_and_keyed_on_the_item():
    seq = "".join(np.random.default_rng(5).choice(list(LETTERS), size=44))
    out = ft.shuffled_variants("item-a", seq)
    assert list(out) == ["s1", "s2", "s3"] and len(set(out.values())) == 3
    for shuffled in out.values():
        assert sorted(shuffled) == sorted(seq) and len(shuffled) == len(seq)
        assert sum(a != b for a, b in zip(shuffled, seq, strict=True)) / len(seq) >= ft.MIN_CHANGED
    assert ft.shuffled_variants("item-a", seq) == out  # deterministic
    assert ft.shuffled_variants("item-b", seq) != out  # keyed on the item
    assert (
        ft.shuffled_variants("item-a", seq, n=5)["s2"] == out["s2"]
    )  # a longer draw extends the shorter one
    with pytest.raises(ft.FinetuneError, match="could not draw"):
        ft.shuffled_variants("flat", "A" * 30)  # nothing to permute


def test_the_shuffle_builder_keeps_composition_for_test_variants_only(tmp_path):
    builder = load_script("build_p2_shuffle_items")
    items = toy_items()
    path = tmp_path / "items_private.csv"
    items.to_csv(path, index=False)
    public, private = builder.build(str(path), str(tmp_path / "out"))
    assert len(public) == 4 * 3 and set(private["base_item_id"]) == {
        "d1-broken",
        "d1-tolerated",
        "d2-broken",
        "d2-tolerated",
    }
    assert set(private["which"]) == {"s1", "s2", "s3"} and sorted(public.columns) == sorted(om.PUBLIC_COLUMNS)
    by_id = items.set_index("item_id")
    for row in private.itertuples():
        shuffled = public.set_index("item_id").loc[row.shuf_id, "seq"]
        assert (
            sorted(shuffled) == sorted(by_id.loc[row.base_item_id, "seq"])
            and shuffled != by_id.loc[row.base_item_id, "seq"]
        )
    assert om.read_public_items(tmp_path / "out" / "items_shuf_public.csv")  # arm O's own reader accepts it
    again, _ = builder.build(str(path), str(tmp_path / "out2"))
    assert again["seq"].tolist() == public["seq"].tolist()
    dev_public, dev_private = builder.build(str(path), str(tmp_path / "out_dev"), split="dev")
    assert set(dev_private["base_item_id"]) == {"d0-broken", "d0-tolerated"} and len(dev_public) == 6
    with pytest.raises(ft.FinetuneError, match="split"):
        builder.build(str(path), str(tmp_path / "out_x"), split="train")


def test_hydropathy_sum_is_exactly_the_same_for_any_order_of_the_residues():
    rng = np.random.default_rng(11)
    for _ in range(50):
        seq = "".join(rng.choice(list(LETTERS), size=50))
        assert part2.hydropathy_sum(seq) == part2.hydropathy_sum("".join(rng.permutation(list(seq))))
    assert part2.hydropathy_sum("AI") == pytest.approx(6.3)


def shuffle_private(ids=("v1", "v2")):
    return pd.DataFrame(
        [
            {
                "shuf_id": f"{i}-s{k}",
                "base_item_id": i,
                "which": f"s{k}",
                "domain": "D",
                "unit": "U",
                "kind": "broken",
                "pair": 0,
            }
            for i in ids
            for k in (1, 2, 3)
        ]
    )


def test_the_shuffle_score_of_a_variant_is_the_mean_of_its_three_and_missing_if_one_is():
    scores = pd.Series(
        {"v1-s1": 1.0, "v1-s2": 2.0, "v1-s3": 6.0, "v2-s1": 1.0, "v2-s2": np.nan, "v2-s3": 2.0}
    )
    table = part2.shuffle_scores(shuffle_private(), scores)
    assert table.loc["v1", "s_mean"] == pytest.approx(3.0) and np.isnan(table.loc["v2", "s_mean"])
    assert table.loc["v2", "s1"] == 1.0 and list(table.columns) == ["s1", "s2", "s3", "s_mean"]
    with pytest.raises(ft.FinetuneError, match="lacks"):
        part2.shuffle_scores(shuffle_private().drop(columns=["unit"]), scores)
    with pytest.raises(ft.FinetuneError, match="no shuffled item of kind"):
        part2.shuffle_scores(shuffle_private().query("which != 's3'"), scores)


def interval(low, high):
    return {"ci_low": low, "ci_high": high}


@pytest.mark.parametrize(
    ("acc", "delta", "verdict"),
    [
        (interval(0.70, 0.85), interval(-0.08, 0.04), "composition suffices"),  # level with the real accuracy
        (
            interval(0.62, 0.78),
            interval(-0.10, -0.01),
            "composition suffices",
        ),  # fell, but within the margin (edge)
        (interval(0.40, 0.58), interval(-0.45, -0.20), "order is needed"),  # to chance
        (interval(0.51, 0.63), interval(-0.35, -0.12), "part of it"),  # above chance, clearly lower
        (interval(0.51, 0.63), interval(-0.35, 0.02), "not decided"),  # above chance, delta wide
        (interval(0.40, 0.60), interval(-0.30, 0.05), "not decided"),  # at chance but delta wide
    ],
)
def test_composition_reading_is_the_registered_rule(acc, delta, verdict):
    assert part2.composition_reading(acc, delta)["verdict"] == verdict


def test_the_four_verdicts_are_mutually_exclusive_and_cover_every_interval():
    grid = np.linspace(-0.6, 0.6, 13)
    seen = set()
    for a_low in np.linspace(0.3, 0.9, 13):
        for d_low in grid:
            for d_high in (d_low, d_low + 0.1, d_low + 0.4):
                out = part2.composition_reading(interval(a_low, a_low + 0.1), interval(d_low, d_high))
                assert out["verdict"] in part2.VERDICTS
                seen.add(out["verdict"])
                above, drops = out["above_chance_on_shuffles"], out["delta_upper_below_zero"]
                suffices = above and out["delta_lower_at_or_above_minus_margin"]
                assert (out["verdict"] == "composition suffices") == suffices
                assert (out["verdict"] == "order is needed") == (not above and drops)
                assert (out["verdict"] == "part of it") == (above and drops and not suffices)
    assert seen == set(part2.VERDICTS)
    with pytest.raises(ft.FinetuneError, match="finite"):
        part2.composition_reading(interval(float("nan"), 0.6), interval(-0.1, 0.0))


def test_one_pair_per_corrected_unit_is_drawn_by_a_generator_keyed_on_the_unit():
    pairs = pd.DataFrame(
        {
            "pair_id": range(12),
            "unit_corrected": ["u1"] * 5 + ["u2"] * 4 + ["u3"] * 3,
            "id_tol": [f"t{i}" for i in range(12)],
            "id_brk": [f"b{i}" for i in range(12)],
        }
    )
    chosen = part2.claude_mask_pairs(pairs)
    assert sorted(chosen["unit_corrected"]) == ["u1", "u2", "u3"] and chosen["pair_id"].is_unique
    assert part2.claude_mask_pairs(pairs.iloc[::-1]).sort_values("pair_id")["pair_id"].tolist() == sorted(
        chosen["pair_id"]
    )  # the order of the table does not matter
    without_u1 = part2.claude_mask_pairs(pairs[pairs["unit_corrected"] != "u1"])
    assert (
        without_u1.set_index("unit_corrected").loc["u2", "pair_id"]
        == chosen.set_index("unit_corrected").loc["u2", "pair_id"]
    )  # nor do the other units
    with pytest.raises(ft.FinetuneError, match="lacks"):
        part2.claude_mask_pairs(pairs.drop(columns=["id_tol"]))
