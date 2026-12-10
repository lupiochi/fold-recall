"""Part 4 analysis (Amendment 6): P1-P3, the readings and the descriptive tables on synthetic prediction folders."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "steps"))
sys.path.insert(0, str(REPO / "src"))

import p4_analyze as pa  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make(
    tmp: Path, gain_pretrain: float, gain_scr: float, shuffle_loss: float, with_scr: bool = True
) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    n, per = 120, 4
    ids = [f"c{i:03d}" for i in range(n)]
    unit = [f"u{i // per}" for i in range(n)]
    strata = ["novel", "<30%", ">=90%"]
    quality = rng.uniform(0.3, 0.8, n // per)[[i // per for i in range(n)]]
    base_rows = [
        {
            "chain_id": c,
            "c30": u,
            "stratum": strata[(i // per) % 3],
            "unit_stratum": strata[(i // per) % 3],
            "has_hit": "1",
            "tm_full_engine": f"{min(q + 0.1, 1):.4f}",
            "tm_full_template": f"{max(q - 0.2, 0):.4f}",
        }
        for i, (c, u, q) in enumerate(zip(ids, unit, quality, strict=True))
    ]
    tables = tmp / "results"
    write_csv(tables / "per_chain_test.csv", base_rows)

    def run(arm: str, folder: str, shift: float, mode: str = "real") -> None:
        noise = rng.normal(0, 0.02, n)
        rows = [
            {"chain_id": c, "tm_full": f"{np.clip(q + shift + e, 0, 1):.4f}"}
            for c, q, e in zip(ids, quality, noise, strict=True)
        ]
        write_csv(tmp / "pred" / folder / f"pred_{arm}_{mode}_test.csv", rows)

    run("P4-LLM", "P4-LLM", 0.0)
    run("P4-LLM", "P4-LLM", -shuffle_loss, "shufseq")
    run("P4-LLM-R", "P4-LLM-R", -gain_pretrain)
    if with_scr:
        run("P4-SCR", "P4-SCR-lr3e-4", -gain_scr)
    return tmp / "pred", tables


def test_readings_hold_when_effects_are_large(tmp_path):
    pred, tables = make(tmp_path, gain_pretrain=0.06, gain_scr=0.05, shuffle_loss=0.30)
    readings = pa.analyze(pred, tables, tmp_path / "out", "3e-4")
    assert [h for _, h in readings] == [True, True, True]
    rows = pa.read_rows(tmp_path / "out" / "p4_tests.csv")
    assert len(rows) == 6 and {r["subset"] for r in rows} == {"le30", "all"}  # one family per subset
    assert all(float(r["p_holm"]) < 0.05 for r in rows if r["subset"] == "le30")
    assert {int(r["n_chains"]) for r in rows if r["subset"] == "le30"} == {80}  # novel + <30% units only
    summary = pa.read_rows(tmp_path / "out" / "p4_summary.csv")
    assert any("minus ESMFold" in r["model"] for r in summary)
    assert {r["subset"] for r in summary} >= {
        "all",
        "le30 (primary)",
        "stratum novel",
        "stratum <30%",
        "stratum >=90%",
    }


def test_small_pretraining_gain_fails_the_size_rule(tmp_path):
    pred, tables = make(tmp_path, gain_pretrain=0.01, gain_scr=0.0, shuffle_loss=0.02)
    readings = dict(pa.analyze(pred, tables, tmp_path / "out", "3e-4"))
    keys = list(readings)
    assert readings[keys[0]] is False  # significant but below 0.02 TM
    assert readings[keys[1]] is False  # no difference against the from-scratch trunk
    assert readings[keys[2]] is False  # shuffle loss below 0.05


def test_missing_run_is_not_computed_not_dropped(tmp_path):
    pred, tables = make(tmp_path, 0.06, 0.05, 0.30, with_scr=False)
    readings = dict(pa.analyze(pred, tables, tmp_path / "out", "3e-4"))
    keys = list(readings)
    assert readings[keys[1]] == "not computed" and readings[keys[0]] is True
    assert (
        len(pa.read_rows(tmp_path / "out" / "p4_tests.csv")) == 4
    )  # Holm over the tests that exist, in each subset


# ---------------------------------------------------------------------------------------------- 10 Dec additions
import json  # noqa: E402

import pytest  # noqa: E402


def strict_rows(spec: dict[str, list[bool]]) -> list[dict]:
    """spec: unit -> per-member `le30_strict` flags; `unit_le30_strict` filled by the every-member rule."""
    rows = []
    for unit, flags in spec.items():
        for k, flag in enumerate(flags):
            rows.append(
                {
                    "chain_id": f"{unit}_{k}",
                    "c30": unit,
                    "le30_strict": str(flag),
                    "unit_le30_strict": str(all(flags)),
                }
            )
    return rows


def test_strict_subset_needs_every_member_of_the_unit():
    rows = strict_rows({"u1": [True, True], "u2": [True, False], "u3": [False, False], "u4": [True]})
    assert sorted(pa.strict_members(rows)) == [
        "u1_0",
        "u1_1",
        "u4_0",
    ]  # u2: one failing member removes the whole unit


def test_strict_subset_refuses_a_column_that_disagrees():
    rows = strict_rows({"u1": [True, False], "u2": [True, True]})
    rows[0]["unit_le30_strict"] = "True"  # u1_0 claims the unit passes, u1_1 does not
    with pytest.raises(ValueError, match="disagree"):
        pa.strict_members(rows)


def full(
    tmp: Path, b_shift: float, b_noise: float, epoch_files: int = 6, epoch_b: int = 5, split: str = "test"
):
    """Four arms + shuffled, per-chain base table, strict30 file, meta.json and selected_epoch json for every run."""
    rng = np.random.default_rng(1)
    n, per = 120, 4
    ids = [f"c{i:03d}" for i in range(n)]
    unit = [f"u{i // per}" for i in range(n)]
    strata = ["novel", "<30%", ">=90%"]
    quality = rng.uniform(0.3, 0.8, n // per)[[i // per for i in range(n)]]
    base = [
        {
            "chain_id": c,
            "c30": u,
            "stratum": strata[(i // per) % 3],
            "unit_stratum": strata[(i // per) % 3],
            "tm_full_engine": f"{min(q + 0.1, 1):.4f}",
            "tm_full_template": f"{max(q - 0.2, 0):.4f}",
        }
        for i, (c, u, q) in enumerate(zip(ids, unit, quality, strict=True))
    ]
    tables = tmp / "results"
    write_csv(tables / f"per_chain_{split}.csv", base)
    # strict: units 0-9 pass except one member of unit u3
    srows = []
    for i, (c, u) in enumerate(zip(ids, unit, strict=True)):
        ok = (i // per) < 10 and c != "c013"
        srows.append({"chain_id": c, "c30": u, "le30_strict": str(ok)})
    passes = {u: all(_truth(r["le30_strict"]) for r in srows if r["c30"] == u) for u in set(unit)}
    for r in srows:
        r["unit_le30_strict"] = str(passes[r["c30"]])
    write_csv(tmp / f"strict30_{split}.csv", srows)
    pred = tmp / "pred"

    def run(
        key: str, folder: str, shift: float, noise: float, mode: str, epoch: int, prefix: str | None = None
    ):
        prefix = prefix or key
        e = rng.normal(0, noise, n)
        rows = [
            {"chain_id": c, "tm_full": f"{np.clip(q + shift + x, 0, 1):.4f}", "seconds": "0.1"}
            for c, q, x in zip(ids, quality, e, strict=True)
        ]
        write_csv(pred / folder / f"pred_{prefix}_{mode}_{split}.csv", rows)
        (pred / folder / f"pred_{prefix}_{mode}_{split}.meta.json").write_text(
            json.dumps(
                {"run_dir": f"/x/runs/{folder.removesuffix('_sel')}", "epoch": epoch, "peak_gpu_bytes": 123}
            )
        )

    run("P4-LLM", "P4-LLM", 0.0, 0.02, "real", epoch_files)
    run("P4-LLM", "P4-LLM", -0.3, 0.02, "shufseq", epoch_files)
    run("P4-LLM-R", "P4-LLM-R", -0.06, 0.02, "real", 6)
    run("P4-SCR", "P4-SCR-lr1e-4", -0.05, 0.02, "real", 6)
    run("P4-LLM-B", "P4-LLM-B_sel", b_shift, b_noise, "real", epoch_b, prefix="P4-LLM")
    sel = tmp / "sel"
    for runname, ep in (("P4-LLM", 6), ("P4-LLM-R", 6), ("P4-SCR-lr1e-4", 6), ("P4-LLM-B", 5)):
        (sel / runname).mkdir(parents=True)
        (sel / runname / f"selected_epoch_{runname}.json").write_text(
            json.dumps({"selected_epoch": ep, "run_dir": f"/x/runs/{runname}"})
        )
    return pred, tables, sel, tmp / f"strict30_{split}.csv"


def _truth(v):
    return pa._truth(v)


def call(tmp, pred, tables, sel, strict, **kw):
    return pa.analyze(
        pred,
        tables,
        tmp / "out",
        "1e-4",
        select_dir=sel,
        strict30_csv=strict,
        require_inputs=True,
        declared_epochs={"P4-LLM": 6, "P4-LLM-R": 6, "P4-SCR": 6, "P4-LLM-B": 5},
        **kw,
    )


def test_planned_comparison_detects_a_planted_effect_and_stays_out_of_holm(tmp_path):
    pred, tables, sel, strict = full(tmp_path, b_shift=0.05, b_noise=0.01)
    readings = call(tmp_path, pred, tables, sel, strict)
    assert [h for _, h in readings] == [True, True, True]
    rows = pa.read_rows(tmp_path / "out" / "p4_lmfold_b_vs_llm.csv")
    primary = [r for r in rows if r["subset"] == "le30 (primary)"][0]
    assert (
        0.03 < float(primary["diff"]) < 0.07 and float(primary["ci_low"]) > 0 and float(primary["p"]) < 0.05
    )
    assert primary["p_below_alpha"] == "True" and primary["n_chains"] == "80"
    others = [r for r in rows if r["subset"] != "le30 (primary)"]
    assert others and all(r["role"].startswith("descriptive") and r.get("p", "") == "" for r in others)
    assert {r["subset"] for r in rows} >= {"all", "strict30", "stratum novel"}
    tests = pa.read_rows(tmp_path / "out" / "p4_tests.csv")
    assert not any("P4-LLM-B" in r["test"] for r in tests)  # not in the Holm family
    assert {r["subset"] for r in tests} == {"le30", "strict30", "all"} and len(tests) == 9


def test_planned_comparison_null_is_not_significant(tmp_path):
    pred, tables, sel, strict = full(tmp_path, b_shift=0.0, b_noise=0.02)
    call(tmp_path, pred, tables, sel, strict)
    rows = pa.read_rows(tmp_path / "out" / "p4_lmfold_b_vs_llm.csv")
    primary = [r for r in rows if r["subset"] == "le30 (primary)"][0]
    assert float(primary["p"]) > 0.05 and primary["p_below_alpha"] == "False"
    assert float(primary["ci_low"]) < 0 < float(primary["ci_high"])


def test_strict_table_uses_the_every_member_rule(tmp_path):
    pred, tables, sel, strict = full(tmp_path, b_shift=0.0, b_noise=0.02)
    call(tmp_path, pred, tables, sel, strict)
    summary = pa.read_rows(tmp_path / "out" / "p4_summary.csv")
    n = {r["n_chains"] for r in summary if r["subset"] == "strict30" and r["model"] == "P4-LLM"}
    assert n == {"36"}  # units u0-u9 = 40 chains minus the 4 of u3, of which c013 fails
    readings = pa.read_rows(tmp_path / "out" / "p4_readings.csv")
    assert {r["subset"] for r in readings} == {"le30", "strict30"}


def test_epoch_check_passes_and_is_written(tmp_path):
    pred, tables, sel, strict = full(tmp_path, b_shift=0.0, b_noise=0.02)
    call(tmp_path, pred, tables, sel, strict)
    rows = pa.read_rows(tmp_path / "out" / "p4_epochs.csv")
    assert {(r["arm"], r["epoch_of_files"], r["epoch_selected"]) for r in rows} >= {
        ("P4-LLM", "6", "6"),
        ("P4-LLM-B", "5", "5"),
    }
    assert len(rows) == 5  # LLM real + shufseq, R, SCR, B
    assert pa.read_rows(tmp_path / "out" / "p4_cost.csv")[0]["peak_gpu_bytes"] == "123"


def test_epoch_mismatch_with_the_selection_is_refused(tmp_path):
    pred, tables, sel, strict = full(tmp_path, b_shift=0.0, b_noise=0.02, epoch_b=6)  # files at 6, selected 5
    with pytest.raises(SystemExit, match="EPOCH MISMATCH"):
        pa.analyze(
            pred, tables, tmp_path / "out", "1e-4", select_dir=sel, strict30_csv=strict, require_inputs=True
        )


def test_declared_epoch_that_differs_from_the_files_is_refused(tmp_path):
    pred, tables, sel, strict = full(tmp_path, b_shift=0.0, b_noise=0.02)
    with pytest.raises(SystemExit, match="declared epoch 4"):
        pa.analyze(
            pred,
            tables,
            tmp_path / "out",
            "1e-4",
            select_dir=sel,
            strict30_csv=strict,
            require_inputs=True,
            declared_epochs={"P4-LLM-B": 4},
        )


def test_missing_input_is_refused_when_required(tmp_path):
    pred, tables, sel, strict = full(tmp_path, b_shift=0.0, b_noise=0.02)
    (pred / "P4-LLM-R" / "pred_P4-LLM-R_real_test.csv").unlink()
    with pytest.raises(SystemExit, match="inputs missing"):
        call(tmp_path, pred, tables, sel, strict)


def test_validation_split_dry_run_reads_no_test_file(tmp_path):
    pred, tables, sel, strict = full(tmp_path, b_shift=0.0, b_noise=0.02, split="val")
    assert not list(tmp_path.rglob("*_test*"))
    pa.analyze(
        pred,
        tables,
        tmp_path / "out",
        "1e-4",
        split="val",
        select_dir=sel,
        strict30_csv=strict,
        require_inputs=True,
    )
    assert (tmp_path / "out" / "p4_lmfold_b_vs_llm.csv").exists()


def test_parse_arm_reads_folder_and_epoch():
    folders, epochs = pa.parse_arm(["P4-LLM-B=/a/b_sel:5", "P4-LLM=/c"])
    assert folders == {"P4-LLM-B": Path("/a/b_sel"), "P4-LLM": Path("/c")} and epochs == {"P4-LLM-B": 5}
    with pytest.raises(SystemExit):
        pa.parse_arm(["P4-X=/a"])


def test_part3_template_off_head_is_read_from_its_real_file_name(tmp_path):
    pred, tables, sel, strict = full(tmp_path, b_shift=0.0, b_noise=0.02)
    ids = [r["chain_id"] for r in pa.read_rows(tables / "per_chain_test.csv")]
    folder = tmp_path / "p3pred" / "S-ESM-T_pdb+afdb_off"
    write_csv(folder / "pred_S-ESM_off_test.csv", [{"chain_id": c, "tm_full": "0.5"} for c in ids])
    call(tmp_path, pred, tables, sel, strict, p3_pred=tmp_path / "p3pred")
    summary = pa.read_rows(tmp_path / "out" / "p4_summary.csv")
    assert any(r["model"].startswith("part-3 head S-ESM-T off") for r in summary)
