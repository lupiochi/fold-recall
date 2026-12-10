"""Part 3 (WP8 design A): the trainer and the predictor, end to end on CPU with synthetic chains. The frozen ESM-2 encoder
is replaced by a fake (no network), the template functions by a stub; nothing here needs a GPU or the cluster."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "steps"))
sys.path.insert(0, str(REPO / "src"))

import p3_predict  # noqa: E402
import p3_train  # noqa: E402
from test_fold3_llm import FakeEsmModel, FakeEsmTokenizer, FakeWordTokenizer, ToyLM, _stub_tfeat  # noqa: E402

from foldrecall import fold3_llm as fl  # noqa: E402
from foldrecall import fold3_model as fm  # noqa: E402

LETTERS = "ACDEFGHIKLMNPQRSTVWY"


def _chain(rng, length):
    seq = "".join(rng.choice(list(LETTERS), size=length))
    coords = np.cumsum(rng.normal(size=(length, 3)) * 1.9, axis=0).astype(np.float32)
    return seq, coords


def _write_split(folder: Path, split: str, rows: list[dict], coords: dict[str, np.ndarray]) -> None:
    cols = ["chain_id", "pdb_id", "release", "resolution", "length", "resolved", "c95", "c30", "seq"]
    with open(folder / f"chains_{split}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    np.savez(folder / f"coords_{split}.npz", **coords)


@pytest.fixture()
def data(tmp_path):
    """Eight training chains (PDB ids 1T0A..), three validation chains, hit tables that exercise the own-entry rule."""
    rng = np.random.default_rng(0)
    root = tmp_path / "p3"
    (root / "templates").mkdir(parents=True)
    train_rows, train_coords = [], {}
    for i in range(8):
        seq, xyz = _chain(rng, 40 + i)
        cid = f"train{i:05d}"
        train_rows.append(
            {
                "chain_id": cid,
                "pdb_id": f"1T{i}",
                "release": "2010-01-01",
                "resolution": 1.5,
                "length": len(seq),
                "resolved": len(seq),
                "c95": i,
                "c30": i,
                "seq": seq,
            }
        )
        train_coords[cid] = xyz
    _write_split(root, "train", train_rows, train_coords)
    val_rows, val_coords = [], {}
    for i in range(3):
        seq, xyz = _chain(rng, 44 + i)
        cid = f"val{i:05d}"
        val_rows.append(
            {
                "chain_id": cid,
                "pdb_id": f"2V{i}",
                "release": "2024-06-01",
                "resolution": 2.0,
                "length": len(seq),
                "resolved": len(seq),
                "c95": 100 + i,
                "c30": 100 + i,
                "seq": seq,
            }
        )
        val_coords[cid] = xyz
    _write_split(root, "val", val_rows, val_coords)
    with open(root / "strata_val.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["chain_id", "c30", "stratum", "unit_stratum", "length"])
        for r in val_rows:
            writer.writerow([r["chain_id"], r["c30"], "novel", "novel", r["length"]])
    hit_cols = ["chain_id", "target", "fident", "qcov", "evalue", "bits", "qstart", "tstart", "qaln", "taln"]

    def hit(query, target, identity):
        seq = dict((r["chain_id"], r["seq"]) for r in train_rows + val_rows)[query]
        return {
            "chain_id": query,
            "target": target,
            "fident": identity,
            "qcov": 0.9,
            "evalue": 1e-20,
            "bits": 200,
            "qstart": 1,
            "tstart": 1,
            "qaln": seq,
            "taln": seq,
        }

    with open(root / "hits_val.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=hit_cols)
        writer.writeheader()
        writer.writerow(hit("val00000", "train00000", 0.9))
    # the nodate training table names PDB entries; train00002's only hit is its own entry (must be excluded)
    with open(root / "templates" / "train_hits_nodate.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=hit_cols)
        writer.writeheader()
        writer.writerow(hit("train00001", "1T0", 0.7))
        writer.writerow(hit("train00002", "1T2", 0.95))
    np.savez(
        root / "templates" / "coords_train_unreduced_nodate.npz",
        **{"1T0": train_coords["train00000"], "1T2": train_coords["train00002"]},
    )
    return root


@pytest.fixture()
def fake_esm(monkeypatch, tmp_path):
    def load(model_id, device="cpu", cache_dir=None):
        return fl.ESM2Encoder(FakeEsmModel(), FakeEsmTokenizer(), "cpu", cache_dir)

    monkeypatch.setattr(fl.ESM2Encoder, "load", staticmethod(load))
    return tmp_path


@pytest.fixture()
def stub_tfeat(monkeypatch):
    import foldrecall

    stub = _stub_tfeat()
    monkeypatch.setitem(sys.modules, "foldrecall.fold3_tfeat", stub)
    monkeypatch.setattr(
        foldrecall, "fold3_tfeat", stub, raising=False
    )  # `from . import fold3_tfeat` reads the attribute


@pytest.fixture()
def fake_olmo(monkeypatch):
    """OLMo replaced by the causal toy (no LoRA, no download); the peft call of the predictor returns the model itself."""
    import types

    def load(
        model_id="x",
        init="pretrained",
        read_twice=False,
        device="cpu",
        lora=True,
        seed=0,
        grad_checkpoint=True,
    ):
        torch.manual_seed(seed)
        return fl.OlmoEncoder(ToyLM(dim=8), FakeWordTokenizer(), read_twice, device)

    monkeypatch.setattr(fl.OlmoEncoder, "load", staticmethod(load))
    stub = types.SimpleNamespace(PeftModel=types.SimpleNamespace(from_pretrained=lambda model, path: model))
    monkeypatch.setitem(sys.modules, "peft", stub)


def _train_args(data: Path, out: Path, *extra: str) -> list[str]:
    return [
        "--arm",
        "S-ESM",
        "--data-dir",
        str(data),
        "--out-dir",
        str(out),
        "--device",
        "cpu",
        "--feature-cache",
        str(out.parent / "feats"),
        "--max-val-chains",
        "3",
        *extra,
    ]


# ------------------------------------------------------------------------------------------ trainer
def test_trainer_runs_two_epochs_and_the_loss_is_recorded(data, fake_esm):
    out = fake_esm / "run"
    assert p3_train.main(_train_args(data, out, "--epochs", "2")) == 0
    summary = json.loads((out / "training_summary.json").read_text())
    assert summary["status"] == "done" and summary["arm"] == "S-ESM" and summary["seed"] == 20261209
    assert [e["epoch"] for e in summary["curve"]] == [1, 2]
    assert summary["recipe"]["lr_lora"] == 1e-4 and summary["recipe"]["lr_head"] == 5e-4
    assert (
        summary["lora"] is None
        and summary["code_sha256"]
        and "train_hits_nodate" in " ".join(summary["input_hashes"])
    )
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert len(log) == 2 and all(np.isfinite(r["loss"]) for r in log)
    assert (out / "epoch_01" / "head.pt").exists() and (out / "epoch_02" / "DONE").exists()
    assert summary["best_epoch"] in (1, 2)


def test_trainer_resumes_from_the_last_complete_epoch(data, fake_esm):
    out = fake_esm / "run"
    p3_train.main(_train_args(data, out, "--epochs", "1"))
    first = json.loads((out / "training_summary.json").read_text())["curve"][0]
    p3_train.main(_train_args(data, out, "--epochs", "2"))
    summary = json.loads((out / "training_summary.json").read_text())
    assert summary["curve"][0] == first  # epoch 1 was not repeated
    assert [e["epoch"] for e in summary["curve"]] == [1, 2]


def test_template_dropout_uses_the_nodate_table_and_excludes_the_own_entry(data, fake_esm, stub_tfeat):
    out = fake_esm / "run_drop"
    p3_train.main(_train_args(data, out, "--arm", "S0-ESM", "--template", "dropout", "--epochs", "1"))
    summary = json.loads((out / "training_summary.json").read_text())
    counts = summary["template_counts_train"]
    assert counts["hit"] == 1 and counts["own_entry_excluded"] == 1 and counts["no_hit"] == 6
    assert summary["template_counts_val"]["hit"] == 1
    assert "structure" in summary["s0_note"]


def test_p3_predict_reads_a_finished_run(data, fake_esm, stub_tfeat):
    out = fake_esm / "run_pred"
    p3_train.main(_train_args(data, out, "--template", "dropout", "--epochs", "1"))
    pred = fake_esm / "pred"
    for mode in ("real", "off", "shuffled"):
        rc = p3_predict.main(
            [
                "--run-dir",
                str(out),
                "--split",
                "val",
                "--template",
                mode,
                "--data-dir",
                str(data),
                "--out-dir",
                str(pred),
                "--workers",
                "2",
                "--device",
                "cpu",
                "--feature-cache",
                str(fake_esm / "feats"),
            ]
        )
        assert rc == 0
        rows = list(csv.DictReader(open(pred / f"pred_S-ESM_{mode}_val.csv")))
        assert len(rows) == 3
        assert set(rows[0]) == {
            "chain_id",
            "length",
            "tm_full",
            "tm_resolved",
            "lddt",
            "contact_precision",
            "stratum",
            "c30",
        }
        assert all(0.0 <= float(r["tm_full"]) <= 1.0 for r in rows)
        assert all(0.0 <= float(r["tm_resolved"]) <= 1.0 for r in rows)
        npz = np.load(pred / f"pred_S-ESM_{mode}_val.npz")
        assert sorted(npz.files) == sorted(r["chain_id"] for r in rows)
        assert npz[rows[0]["chain_id"]].shape == (int(rows[0]["length"]), 3)


def test_p3_predict_refuses_a_template_for_a_run_without_one(data, fake_esm, stub_tfeat):
    out = fake_esm / "run_none"
    p3_train.main(_train_args(data, out, "--epochs", "1"))
    with pytest.raises(SystemExit):
        p3_predict.main(
            [
                "--run-dir",
                str(out),
                "--split",
                "val",
                "--template",
                "real",
                "--data-dir",
                str(data),
                "--out-dir",
                str(fake_esm / "p"),
                "--device",
                "cpu",
                "--workers",
                "1",
            ]
        )


# ------------------------------------------------------------------------------------------ the step itself
def test_three_training_steps_on_synthetic_chains_lower_the_loss(data):
    rng = np.random.default_rng(3)
    chains = [{"chain_id": f"c{i}", "seq": "".join(rng.choice(list(LETTERS), size=30))} for i in range(4)]
    coords = fm.pad_coords(
        [{**c, "coords": np.cumsum(rng.normal(size=(30, 3)), axis=0).astype(np.float32)} for c in chains],
        list(range(4)),
    )
    feats = {c["chain_id"]: rng.normal(size=(30, 16)).astype(np.float16) for c in chains}
    encoder = p3_train.ChainEncoder(
        "esm", fl.FrozenFeatures(feats, {c["chain_id"]: c["seq"] for c in chains}), None
    )
    torch.manual_seed(0)
    head = fl.build_head(16)
    groups = [{"params": list(head.parameters()), "lr": 1e-3, "base": 1e-3, "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups)
    losses = []
    for step in range(3):
        loss, _ = p3_train.train_batch(
            head, encoder, optimizer, groups, chains, coords, None, np.zeros(4, bool), "cpu", step, 3, False
        )
        losses.append(loss)
    assert losses[-1] < losses[0]


def test_dropped_templates_are_all_none_and_zero():
    bins = [np.zeros((5, 5), np.int16), np.ones((5, 5), np.int16)]
    scal = [np.array([0.9, 0.8], np.float32), np.array([0.5, 0.5], np.float32)]
    tb, ts = p3_train.template_arrays(bins, scal, np.array([True, True]), 6, "cpu")
    assert (tb.numpy() == -1).all() and (ts.numpy() == 0).all()
    tb, ts = p3_train.template_arrays(bins, scal, np.array([False, True]), 6, "cpu")
    assert (tb[0, :5, :5].numpy() == 0).all() and (tb[0, 5:].numpy() == -1).all()
    assert (
        (tb[1] == -1).all()
        and ts[1].tolist() == [0.0, 0.0]
        and ts[0].tolist() == pytest.approx([0.9, 0.8], rel=1e-6)
    )


def test_argument_rules():
    base = ["--data-dir", "d", "--out-dir", "o"]
    with pytest.raises(SystemExit):
        p3_train.parse(["--arm", "S-ESM", "--read-twice", *base])  # read-twice is for the LLM arms
    with pytest.raises(SystemExit):
        p3_train.parse(["--arm", "S-LLM", "--epochs", "9", *base])  # at most 8 epochs
    args = p3_train.parse(["--arm", "S-LLM", "--read-twice", "--init", "random", *base])
    assert args.read_twice and args.init == "random" and args.template == "none"


# ------------------------------------------------------------------------------------------ causal shuffle test
def test_shuffled_copy_keeps_composition_is_reproducible_and_per_chain():
    chain = {"chain_id": "x", "seq": "MKTAYIAKQRQISFVKSHFSRQLE", "coords": np.zeros((24, 3), np.float32)}
    a = p3_predict.shuffled_copy(chain, 5, 0)
    b = p3_predict.shuffled_copy(chain, 5, 0)
    assert a["seq"] == b["seq"]  # the same permutation every time (every arm)
    assert sorted(a["seq"]) == sorted(chain["seq"]) and a["seq"] != chain["seq"]
    assert (
        p3_predict.shuffled_copy(chain, 6, 0)["seq"] != a["seq"]
    )  # another chain index, another permutation
    assert p3_predict.shuffled_copy(chain, 5, 1)["seq"] != a["seq"]  # another seed
    assert a["coords"] is chain["coords"]  # the true structure is kept


def test_shuffle_pass_runs_with_template_off_and_writes_the_columns(data, fake_esm, stub_tfeat, monkeypatch):
    out = fake_esm / "run_shuf"
    p3_train.main(_train_args(data, out, "--template", "dropout", "--epochs", "1"))
    pred = fake_esm / "pred_shuf"

    guard = {"on": True}
    original = fl.TemplateSource.inputs

    def no_template(*a, **k):  # the template path must not be reached
        if guard["on"]:
            raise AssertionError("the template source was used in a shuffle pass")
        return original(*a, **k)

    monkeypatch.setattr(fl.TemplateSource, "inputs", no_template)
    base = [
        "--run-dir",
        str(out),
        "--split",
        "val",
        "--data-dir",
        str(data),
        "--out-dir",
        str(pred),
        "--workers",
        "2",
        "--device",
        "cpu",
        "--feature-cache",
        str(fake_esm / "feats"),
    ]
    assert p3_predict.main([*base, "--shuffle-sequence"]) == 0  # no off pass yet: tm_full_vs_own is empty
    rows = list(csv.DictReader(open(pred / "pred_S-ESM_shufseq_val.csv")))
    assert len(rows) == 3
    assert {"tm_full_vs_true", "tm_resolved_vs_true", "tm_full_vs_own"} <= set(rows[0])
    assert all(r["tm_full_vs_own"] == "" for r in rows)
    assert all(r["tm_full_vs_true"] == r["tm_full"] for r in rows)

    guard["on"] = False
    assert p3_predict.main([*base, "--template", "off"]) == 0  # the own prediction (mode off)
    assert p3_predict.main([*base, "--shuffle-sequence"]) == 0
    rows = list(csv.DictReader(open(pred / "pred_S-ESM_shufseq_val.csv")))
    assert all(0.0 <= float(r["tm_full_vs_own"]) <= 1.0 for r in rows)
    meta = json.loads((pred / "pred_S-ESM_shufseq_val.meta.json").read_text())
    assert meta["shuffle_sequence"] is True and meta["template_mode"] == "off"


# ------------------------------------------------------------------------------------------ the bridge arm (Amendment 5)
def test_bridge_arm_trains_resumes_and_predicts_on_cpu(data, fake_esm, fake_olmo):
    out = fake_esm / "run_bridge"
    args = _train_args(data, out, "--arm", "S-LLME", "--read-twice")
    assert p3_train.main([*args, "--epochs", "1"]) == 0
    summary = json.loads((out / "training_summary.json").read_text())
    assert summary["encoder"] == "bridge" and summary["arm"] == "S-LLME" and summary["read_twice"] is True
    assert (
        summary["bridge"]["d_plm"] == 16
        and summary["bridge"]["d_llm"] == 8
        and summary["bridge"]["parameters"] > 0
    )
    assert summary["esm_id"] and summary["olmo_id"] and summary["lora"] is not None
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert log and all(np.isfinite(r["loss"]) for r in log)
    assert (out / "epoch_01" / "projector.pt").exists() and (out / "epoch_01" / "adapter" / "toy.pt").exists()
    assert p3_train.main([*args, "--epochs", "2"]) == 0  # resumes after epoch 1
    assert [e["epoch"] for e in json.loads((out / "training_summary.json").read_text())["curve"]] == [1, 2]
    pred = fake_esm / "pred_bridge"
    rc = p3_predict.main(
        [
            "--run-dir",
            str(out),
            "--split",
            "val",
            "--template",
            "off",
            "--data-dir",
            str(data),
            "--out-dir",
            str(pred),
            "--workers",
            "2",
            "--device",
            "cpu",
            "--feature-cache",
            str(fake_esm / "feats"),
        ]
    )
    assert rc == 0
    rows = list(csv.DictReader(open(pred / "pred_S-LLME_off_val.csv")))
    assert len(rows) == 3 and all(0.0 <= float(r["tm_full"]) <= 1.0 for r in rows)


def test_bridge_projector_is_trained_by_the_optimiser_step(data, fake_olmo):
    rng = np.random.default_rng(3)
    chains = [{"chain_id": f"c{i}", "seq": "".join(rng.choice(list(LETTERS), size=30))} for i in range(4)]
    coords = fm.pad_coords(
        [{**c, "coords": np.cumsum(rng.normal(size=(30, 3)), axis=0).astype(np.float32)} for c in chains],
        list(range(4)),
    )
    feats = {c["chain_id"]: rng.normal(size=(30, 16)).astype(np.float16) for c in chains}
    llm = fl.OlmoEncoder.load(read_twice=True)
    projector = fl.BridgeProjector(16, 8, fl.embedding_rms(llm.model))
    encoder = p3_train.ChainEncoder(
        "bridge", fl.FrozenFeatures(feats, {c["chain_id"]: c["seq"] for c in chains}), llm, projector
    )
    torch.manual_seed(0)
    head = fl.build_head(8)
    groups = [
        {
            "params": list(head.parameters()) + list(projector.parameters()),
            "lr": 1e-3,
            "base": 1e-3,
            "weight_decay": 0.0,
        }
    ]
    optimizer = torch.optim.AdamW(groups)
    before = [p.detach().clone() for p in projector.parameters()]
    losses = [
        p3_train.train_batch(
            head, encoder, optimizer, groups, chains, coords, None, np.zeros(4, bool), "cpu", s, 3, False
        )[0]
        for s in range(3)
    ]
    assert losses[-1] < losses[0]
    assert any(not torch.equal(a, b) for a, b in zip(before, projector.parameters(), strict=True))


# ------------------------------------------------------------------------------------------ the distractor arm (Amendment 5)
def test_distractor_arm_changes_the_template_inputs_and_is_recorded(data, fake_esm, stub_tfeat):
    plain, wrong = fake_esm / "run_plain", fake_esm / "run_distractor"
    p3_train.main(_train_args(data, plain, "--template", "dropout", "--epochs", "3"))
    p3_train.main(_train_args(data, wrong, "--template", "dropout", "--epochs", "3", "--distractor", "1.0"))
    sp = json.loads((plain / "training_summary.json").read_text())
    sw = json.loads((wrong / "training_summary.json").read_text())
    assert sp["distractor"] == 0.0 and sw["distractor"] == 1.0
    lp = [json.loads(x)["loss"] for x in (plain / "train_log.jsonl").read_text().splitlines()]
    lw = [json.loads(x)["loss"] for x in (wrong / "train_log.jsonl").read_text().splitlines()]
    assert len(lp) == len(lw) and not np.allclose(
        lp, lw
    )  # the wrong-content templates changed the training signal


def test_distractor_needs_the_template_channel():
    with pytest.raises(SystemExit):
        p3_train.parse(["--arm", "S-ESM", "--data-dir", "x", "--out-dir", "y", "--distractor", "0.25"])
    with pytest.raises(SystemExit):
        p3_train.parse(
            [
                "--arm",
                "S-ESM",
                "--data-dir",
                "x",
                "--out-dir",
                "y",
                "--template",
                "dropout",
                "--distractor",
                "1.5",
            ]
        )
