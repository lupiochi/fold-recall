"""Arm W offline: the wording, the item file, the requests and the batch round trip.

No test here reaches the network or reads a real key; the client is the hand-written stand-in of test_llm.
"""

import csv
import hashlib
import importlib.util
import json
import pathlib

import pytest
from test_llm import ANSWER, FABLE, FAKE_KEY, OPUS, SONNET, FakeClient, _errored, _succeeded

from foldrecall import llm, prompts, wildtype

WT = "MKVLAAGIVGLLRPDEFTWY" * 2  # 40 residues, as test_llm's sequence
VARIANT = WT[:22] + "P" + WT[23:]  # V23P
ITEMS = [(f"{i:012x}", WT[:i] + ("G" if WT[i] != "G" else "A") + WT[i + 1 :], WT) for i in range(1, 7)]
SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "steps" / "run_wildtype_arm.py"
REGISTERED_KINDS = {"main": "m", "probe": "p"}


@pytest.fixture(autouse=True)
def tables_untouched():
    """Whatever a test does, the frozen tables end as they were registered."""
    yield
    assert llm.KIND_TAGS == REGISTERED_KINDS and llm._TAG_KINDS == {"m": "main", "p": "probe"}


def requests_for(models=(OPUS,), items=ITEMS, replicate=1, max_tokens=8000):
    return [
        wildtype.build_request(item_id, seq, wt, model, replicate, max_tokens)
        for model in models
        for item_id, seq, wt in items
    ]


# ------------------------------------------------------------------------------------- the substitution


def test_the_substitution_is_computed_from_the_two_sequences():
    sub = wildtype.substitution(VARIANT, WT)
    assert sub == ("V", 23, "P") and sub.label == "V23P"
    assert WT[sub.pos - 1] == "V" and VARIANT[sub.pos - 1] == "P"
    assert wildtype.substitution("A" + WT[1:], WT).label == "M1A"
    assert wildtype.substitution(WT[:-1] + "A", WT).label == "Y40A"


@pytest.mark.parametrize(
    "seq, wt, why",
    [
        (WT, WT, "0 positions"),
        ("AA" + WT[2:], WT, "2 positions"),
        (WT + "A", WT, "length"),
        (VARIANT.lower(), WT, "20 amino-acid letters"),
        (WT[:5] + "X" + WT[6:], WT, "20 amino-acid letters"),
        (VARIANT, "", "20 amino-acid letters"),
        (None, WT, "20 amino-acid letters"),
    ],
)
def test_anything_but_one_substitution_is_refused(seq, wt, why):
    with pytest.raises(ValueError, match=why):
        wildtype.substitution(seq, wt)
    with pytest.raises(ValueError):
        wildtype.render(seq, wt)


# ------------------------------------------------------------------------------------------- the wording


def test_the_prompt_is_the_registered_one_with_one_block_added():
    text = wildtype.render(VARIANT, WT)
    main = prompts.render(VARIANT)
    head, tail = main.split(wildtype.MAIN_SENTENCE)
    assert text.startswith(head) and text.endswith(wildtype.MAIN_SENTENCE + tail)
    block = text[len(head) : len(text) - len(wildtype.MAIN_SENTENCE + tail)]
    assert block == (
        "This sequence is a variant. It is the wild-type sequence below with one amino-acid substitution, "
        "V23P: residue 23 is V in the wild type and P in the sequence above (residue numbers start at 1).\n\n"
        f"Wild-type sequence:\n{WT}\n\n"
        "Your three answers are about the variant, the first sequence, and not about the wild type.\n\n"
    )
    assert text.count(wildtype.MAIN_SENTENCE) == 1 and "{" not in block
    assert text.index(f"Sequence:\n{VARIANT}\n") < text.index(f"Wild-type sequence:\n{WT}\n")
    assert text.count(VARIANT) == 1 and text.count(WT) == 1


def test_the_block_says_nothing_about_the_outcome():
    block = wildtype._BLOCK.lower()
    for word in (
        "stable",
        "stabil",
        "destab",
        "unfold",
        "fold",
        "broken",
        "tolerated",
        "kcal",
        "measured",
        "designed",
        "natural",
        "pdb",
    ):
        assert word not in block


def test_the_no_tools_sentence_is_the_one_the_agent_arm_replaces():
    agent = pytest.importorskip("foldrecall.agent")
    assert wildtype.MAIN_SENTENCE == agent.MAIN_SENTENCE


def test_the_fingerprint_follows_the_wording(monkeypatch):
    first = wildtype.template_sha256()
    assert first != prompts.template_sha256("main") and first == wildtype.template_sha256()
    unfilled = prompts._TEMPLATE.replace(wildtype.MAIN_SENTENCE, wildtype._BLOCK + wildtype.MAIN_SENTENCE)
    assert first == hashlib.sha256(unfilled.encode()).hexdigest()
    monkeypatch.setattr(wildtype, "_BLOCK", wildtype._BLOCK.replace("variant", "mutant"))
    assert wildtype.template_sha256() != first


def test_a_registered_prompt_that_moved_is_an_error_not_a_silent_main_prompt(monkeypatch):
    monkeypatch.setattr(prompts, "_TEMPLATE", prompts._TEMPLATE.replace("no tools or databases", "nothing"))
    with pytest.raises(ValueError, match="no-tools sentence"):
        wildtype.render(VARIANT, WT)
    with pytest.raises(ValueError, match="no-tools sentence"):
        wildtype.template_sha256()
    monkeypatch.undo()
    monkeypatch.setattr(prompts, "_TEMPLATE", prompts._TEMPLATE.replace("\n\nAnswer from", " Answer from"))
    with pytest.raises(ValueError, match="paragraph break"):
        wildtype.render(VARIANT, WT)


# ------------------------------------------------------------------------------------------------ ids


def test_ids_start_with_w_and_come_back():
    custom_id = wildtype.make_custom_id("abc123def456", OPUS, 1)
    assert custom_id == "w_o55_r1_abc123def456"
    assert wildtype.parse_custom_id(custom_id) == llm.RequestKey("abc123def456", OPUS, 1, "wildtype")
    with pytest.raises(ValueError):
        llm.parse_custom_id(custom_id)  # unknown to the frozen client outside a call
    for bad in ("m_o55_r1_abc123def456", "w_x99_r1_abc", "w-o55", None):
        with pytest.raises(ValueError):
            wildtype.parse_custom_id(bad)
    with pytest.raises(KeyError):
        wildtype.make_custom_id("abc", "some-other-model", 1)
    with pytest.raises(ValueError):
        wildtype.make_custom_id("abc", OPUS, -1)


def test_the_letter_is_known_only_inside_the_block():
    with wildtype._kind_known():
        with wildtype._kind_known():
            assert llm.parse_custom_id("w_o55_r1_abc").kind == "wildtype"
        assert llm.KIND_TAGS["wildtype"] == "w"
    assert "wildtype" not in llm.KIND_TAGS and "w" not in llm._TAG_KINDS
    with pytest.raises(RuntimeError):
        with wildtype._kind_known():
            raise RuntimeError("a failure inside")
    assert "wildtype" not in llm.KIND_TAGS and "w" not in llm._TAG_KINDS


# ---------------------------------------------------------------------------------------------- items


def private_rows():
    rows = []
    for d, split in (("domA", "test"), ("domB", "test"), ("domC", "dev")):
        wt = WT if d != "domB" else WT[::-1]
        base = {"domain": d, "unit": d, "stratum": "natural", "split": split, "dg_wt": "3.0"}
        rows.append(
            {**base, "kind": "wt", "pair": "-1", "seq": wt, "mutation": "", "dg": "3.0", "item_id": f"{d}wt"}
        )
        rows.append(
            {
                **base,
                "kind": "shuffled",
                "pair": "-1",
                "seq": wt[1:] + wt[0],
                "mutation": "",
                "dg": "",
                "item_id": f"{d}sh",
            }
        )
        for pair, (broken_at, fine_at) in enumerate(((4, 9), (14, 19))):
            for kind, i, dg in (("broken", broken_at, "-0.5"), ("tolerated", fine_at, "3.1")):
                new = "P" if wt[i] != "P" else "G"
                rows.append(
                    {
                        **base,
                        "kind": kind,
                        "pair": str(pair),
                        "seq": wt[:i] + new + wt[i + 1 :],
                        "mutation": f"{wt[i]}{i + 1}{new}",
                        "dg": dg,
                        "item_id": f"{d}{kind[0]}{pair}",
                    }
                )
    return [{**row, "length": str(len(row["seq"]))} for row in rows]


def test_the_arm_file_holds_the_variants_of_the_test_split_and_four_columns():
    rows = wildtype.arm_items(private_rows())
    assert len(rows) == 8 and all(set(row) == set(wildtype.ARM_COLUMNS) for row in rows)
    assert [row["item_id"] for row in rows] == sorted(row["item_id"] for row in rows)
    assert not any(row["item_id"].startswith("domC") or row["item_id"].endswith(("wt", "sh")) for row in rows)
    for row in rows:
        wildtype.substitution(row["seq"], row["wt_seq"])
        assert row["length"] == 40
    # sorted by id, which is not the order of the table (broken, tolerated, broken, tolerated)
    assert [row["item_id"][4] for row in rows[:4]] == ["b", "b", "t", "t"]


def test_the_arm_file_is_refused_when_table_and_sequences_disagree():
    rows = private_rows()
    wrong = [dict(row, mutation="A1C") if row["item_id"] == "domAb0" else row for row in rows]
    with pytest.raises(ValueError, match="domAb0"):
        wildtype.arm_items(wrong)
    with pytest.raises(ValueError, match="no wild-type row"):
        wildtype.arm_items([row for row in rows if row["item_id"] != "domAwt"])
    with pytest.raises(ValueError, match="two wild-type rows"):
        wildtype.arm_items(rows + [next(row for row in rows if row["item_id"] == "domAwt")])
    with pytest.raises(ValueError, match="no variant rows"):
        wildtype.arm_items(rows, split="other")


def test_the_arm_file_round_trip_and_what_the_reader_refuses(tmp_path):
    path = tmp_path / "items_wildtype.csv"
    wildtype.write_items(wildtype.arm_items(private_rows()), path)
    assert path.read_text().splitlines()[0] == "item_id,seq,length,wt_seq"
    items = wildtype.read_items(path)
    assert len(items) == 8 and all(len(item) == 3 for item in items)

    def refused(text, why):
        bad = tmp_path / "bad.csv"
        bad.write_text(text)
        with pytest.raises(ValueError, match=why):
            wildtype.read_items(bad)

    head = "item_id,seq,length,wt_seq\n"
    refused(f"item_id,seq,length,wt_seq,kind\na,{VARIANT},40,{WT},broken\n", "private item file")
    refused(f"item_id,seq,length\na,{VARIANT},40\n", "expected exactly")
    refused(head, "no items")
    refused(head + f"a,{VARIANT},40,{WT}\na,{VARIANT},40,{WT}\n", "repeated")
    refused(head + f"a,{VARIANT},41,{WT}\n", "length")
    refused(head + f"a,{WT},40,{WT}\n", "line 2: .*0 positions")


# ------------------------------------------------------------------------------------------- requests


def test_a_request_has_the_shape_of_the_frozen_client_and_the_arm_prompt():
    request = wildtype.build_request("abc123def456", VARIANT, WT, FABLE, 1, 16000)
    assert request["custom_id"] == "w_f52_r1_abc123def456"
    assert request["params"] == {
        "model": FABLE,
        "max_tokens": 16000,
        "output_config": {"effort": "low"},
        "messages": [{"role": "user", "content": wildtype.render(VARIANT, WT)}],
    }
    main = llm.build_request("abc123def456", VARIANT, FABLE, 1, 16000, effort="low")
    assert set(request["params"]) == set(main["params"])
    assert wildtype.build_request("abc", VARIANT, WT, OPUS, 0, 100, effort="high")["params"][
        "output_config"
    ] == {"effort": "high"}
    with pytest.raises(KeyError):
        wildtype.build_request("abc", VARIANT, WT, "some-other-model", 1, 100)
    with pytest.raises(ValueError):
        wildtype.build_request("abc", VARIANT, WT, OPUS, 1, 100, effort="extreme")


def test_submit_writes_the_manifest_of_this_arm_then_sends_one_batch_per_model(tmp_path):
    client = FakeClient()
    requests = requests_for(models=(FABLE, OPUS, SONNET))
    manifest = wildtype.submit(client, requests, "armW", tmp_path, 5.0, 600, 3000)
    on_disk = json.loads((tmp_path / "armW" / "manifest.json").read_text())
    assert manifest == on_disk and manifest["state"] == "submitted"
    assert manifest["kinds"] == ["wildtype"] and manifest["effort"] == "low"
    assert manifest["prompt_version"] == {"wildtype": "v1"}
    assert manifest["prompt_sha256"] == {"wildtype": wildtype.template_sha256()}
    assert manifest["derived_from"] == {
        "kind": "main",
        "prompt_version": prompts.PROMPT_VERSION,
        "prompt_sha256": prompts.template_sha256("main"),
    }
    assert (manifest["n_requests"], manifest["n_items"], manifest["replicates"]) == (18, 6, [1])
    assert manifest["models"] == {FABLE: 6, OPUS: 6, SONNET: 6}
    assert [(b["model"], b["n_requests"], b["batch_id"]) for b in manifest["batches"]] == [
        (FABLE, 6, "msgbatch_001"),
        (OPUS, 6, "msgbatch_002"),
        (SONNET, 6, "msgbatch_003"),
    ]
    expected = 6 * sum((600 * p["input"] + 3000 * p["output"]) / 1e6 * 0.5 for p in llm.PRICES.values())
    assert manifest["estimate"]["cost_usd"] == pytest.approx(expected)
    assert client.options == [{"max_retries": 0}] and client.create_calls == 3
    lines = [json.loads(line) for line in (tmp_path / "armW" / "requests.jsonl").read_text().splitlines()]
    assert [{k: v for k, v in line.items() if k != "batch_index"} for line in lines] == requests
    sent = [request for batch in client.batches.values() for request in batch]
    assert sent == requests
    text = (tmp_path / "armW" / "requests.jsonl").read_text()
    assert manifest["requests_sha256"] == hashlib.sha256(text.encode()).hexdigest()


def test_nothing_is_sent_above_the_cap_twice_or_for_another_arm(tmp_path):
    client = FakeClient()
    requests = requests_for()
    with pytest.raises(llm.CapExceeded):
        wildtype.submit(client, requests, "armW", tmp_path, 0.01, 600, 3000)
    assert not (tmp_path / "armW").exists()
    main = [llm.build_request(item_id, seq, OPUS, 1, 8000) for item_id, seq, _ in ITEMS]
    with pytest.raises((llm.HarnessError, ValueError)):
        wildtype.submit(client, main, "armW", tmp_path, 5.0, 600, 3000)
    for bad_name, bad_cap in (("../x", 5.0), ("armW", 0), ("armW", float("nan")), ("armW", True)):
        with pytest.raises(llm.HarnessError):
            wildtype.submit(client, requests, bad_name, tmp_path, bad_cap, 600, 3000)
    with pytest.raises(llm.HarnessError):
        wildtype.submit(client, requests + requests[:1], "armW", tmp_path, 5.0, 600, 3000)
    assert client.create_calls == 0 and not (tmp_path / "armW").exists()
    wildtype.submit(client, requests, "armW", tmp_path, 5.0, 600, 3000)
    with pytest.raises(llm.ManifestExists):
        wildtype.submit(client, requests, "armW", tmp_path, 5.0, 600, 3000)
    assert client.create_calls == 1


def test_a_failed_send_is_recorded_without_the_key(tmp_path):
    client = FakeClient()
    client.fail_create_on = 2
    with pytest.raises(llm.HarnessError) as err:
        wildtype.submit(client, requests_for(models=(FABLE, OPUS, SONNET)), "armW", tmp_path, 5.0, 600, 3000)
    assert FAKE_KEY not in str(err.value) and "1 batch(es) were created" in str(err.value)
    assert err.value.__cause__ is None
    text = (tmp_path / "armW" / "manifest.json").read_text()
    manifest = json.loads(text)
    assert FAKE_KEY not in text and manifest["state"] == "failed" and manifest["error"]["batch_index"] == 1
    assert [b["batch_id"] for b in manifest["batches"]] == ["msgbatch_001", None, None]


def test_status_and_collect_read_the_manifest_and_the_answers_parse(tmp_path):
    client = FakeClient()
    requests = requests_for(models=(OPUS, SONNET))
    manifest = wildtype.submit(client, requests, "armW", tmp_path, 5.0, 600, 3000)
    assert llm.status(client, tmp_path / "armW")["all_ended"] is False
    out = tmp_path / "armW" / "responses.jsonl"
    assert wildtype.collect(client, manifest, out)["complete"] is False
    client.end_all()
    refused_id = requests[0]["custom_id"]
    client.responder = lambda request: (
        _errored() if request["custom_id"] == refused_id else _succeeded(request["params"]["model"])
    )
    totals = wildtype.collect(client, tmp_path / "armW", out)
    assert totals["complete"] and totals["n_records"] == 12 and totals["errored"] == 1
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert {record["kind"] for record in records} == {"wildtype"}
    assert {record["item_id"] for record in records} == {item_id for item_id, _, _ in ITEMS}
    assert all(record["problems"] == [] for record in records)
    good = [record for record in records if record["result_type"] == "succeeded"]
    assert len(good) == 11 and all(record["text"] == ANSWER for record in good)
    assert all(prompts.parse(record["text"], len(WT)).p_fold == 0.8 for record in good)
    assert "secret draft" not in out.read_text()
    # a manifest of another arm is not read as this one, and the frozen collect alone does not know the ids
    with pytest.raises(llm.HarnessError):
        wildtype.collect(client, {**manifest, "kinds": ["main"]}, tmp_path / "other.jsonl")
    plain = llm.collect(client, manifest, tmp_path / "plain.jsonl")
    assert plain["with_problems"] == 12


# ---------------------------------------------------------------------------------------------- script


def _cli():
    spec = importlib.util.spec_from_file_location("run_wildtype_arm_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _no_client(*args, **kwargs):
    raise AssertionError("the key file must not be touched here")


def _private_csv(tmp_path):
    rows = private_rows()
    path = tmp_path / "items_private.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_script_items_build_and_dry_run_never_touch_the_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(llm, "make_client", _no_client)
    cli = _cli()
    arm = tmp_path / "items_wildtype.csv"
    assert cli.main(["items", "--private", str(_private_csv(tmp_path)), "--out", str(arm)]) == 0
    assert "wrote 8 variants" in capsys.readouterr().out
    assert arm.read_text().splitlines()[0] == "item_id,seq,length,wt_seq" and "broken" not in arm.read_text()
    preview = tmp_path / "preview.jsonl"
    assert cli.main(["build", "--items", str(arm), "--out", str(preview)]) == 0
    lines = [json.loads(line) for line in preview.read_text().splitlines()]
    assert len(lines) == 24 and {line["params"]["max_tokens"] for line in lines} == {16000}
    assert {line["params"]["output_config"]["effort"] for line in lines} == {"low"}
    printed = capsys.readouterr().out
    assert (
        "requests: 24 | items: 8" in printed and "kind: wildtype" in printed and "nothing was sent" in printed
    )
    base = [
        "submit",
        "--items",
        str(arm),
        "--name",
        "trial",
        "--run-dir",
        str(tmp_path / "runs"),
        "--replicate",
        "0",
        "--limit",
        "2",
        "--est-tokens-in",
        "600",
        "--est-tokens-out",
        "3000",
    ]
    assert cli.main(base + ["--cap-usd", "1"]) == 0
    assert "DRY RUN" in capsys.readouterr().out and not (tmp_path / "runs").exists()
    assert cli.main(base + ["--cap-usd", "0.05", "--yes"]) == 2
    assert "REFUSED" in capsys.readouterr().out and not (tmp_path / "runs").exists()
    assert cli.main(["build", "--items", str(_private_csv(tmp_path)), "--out", str(preview)]) == 1
    assert "private item file" in capsys.readouterr().err


def test_script_submit_status_and_collect(tmp_path, monkeypatch, capsys):
    cli = _cli()
    arm = tmp_path / "items_wildtype.csv"
    cli.main(["items", "--private", str(_private_csv(tmp_path)), "--out", str(arm)])
    client = FakeClient()
    monkeypatch.setattr(llm, "make_client", lambda key_file: client)
    base = [
        "submit",
        "--items",
        str(arm),
        "--name",
        "trial",
        "--run-dir",
        str(tmp_path / "runs"),
        "--replicate",
        "0",
        "--limit",
        "2",
        "--models",
        f"{OPUS},{SONNET}",
        "--est-tokens-in",
        "600",
        "--est-tokens-out",
        "3000",
        "--cap-usd",
        "1",
        "--yes",
    ]
    assert cli.main(base) == 0
    run = tmp_path / "runs" / "trial"
    manifest = json.loads((run / "manifest.json").read_text())
    assert (manifest["n_requests"], manifest["replicates"], manifest["kinds"]) == (4, [0], ["wildtype"])
    assert cli.main(base) == 1 and "already exists" in capsys.readouterr().err and client.create_calls == 2
    assert cli.main(["status", "--manifest", str(run)]) == 0
    assert cli.main(["collect", "--manifest", str(run)]) == 3
    client.end_all()
    assert cli.main(["collect", "--manifest", str(run)]) == 0
    records = [json.loads(line) for line in (run / "responses.jsonl").read_text().splitlines()]
    assert len(records) == 4 and {record["kind"] for record in records} == {"wildtype"}
    assert {record["replicate"] for record in records} == {0}


# -------------------------------------------------------------------------------------------- analysis

ANALYSIS_SCRIPT = SCRIPT.with_name("analyze_wildtype_arm.py")


def _analysis():
    spec = importlib.util.spec_from_file_location("analyze_wildtype_arm_under_test", ANALYSIS_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _answer(p_fold):
    return "Reasoning.\n" + json.dumps({"p_fold": p_fold, "ss": "H" * len(WT), "contacts": [[3, 30, 0.9]]})


def _record(item_id, model, p_fold, replicate=1, **changes):
    record = {
        "custom_id": wildtype.make_custom_id(item_id, model, replicate),
        "result_type": "succeeded",
        "stop_reason": "end_turn",
        "refused": False,
        "truncated": False,
        "cost_usd": 0.01,
        "usage": {"input_tokens": 700, "output_tokens": 800, "thinking_tokens": 300},
        "text": _answer(p_fold),
    }
    return {**record, **changes}


def _write(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def _pairs():
    import pandas as pd

    from foldrecall import analysis

    items = pd.DataFrame(private_rows())
    pairs = analysis.pair_table(items[items["split"] == "test"]).reset_index(drop=True)
    return pairs.assign(unit_corrected=pairs["unit"], provenance="natural")


def test_answers_of_the_arm_go_through_the_registered_parser(tmp_path):
    lengths = {"aaa": len(WT), "bbb": len(WT), "ccc": len(WT)}
    records = [
        _record("aaa", OPUS, 0.9),
        _record("bbb", OPUS, 0.2, truncated=True, stop_reason="max_tokens"),
        _record("ccc", OPUS, 0.4, result_type="errored", text=""),
        _record("aaa", SONNET, 0.7),
    ]
    path = _write(tmp_path / "responses.jsonl", records)
    before = path.read_text()
    frame = wildtype.load_responses(path, lengths)
    assert path.read_text() == before and set(frame["kind"]) == {"wildtype"} and len(frame) == 4
    table = frame.set_index(["model", "item_id"])
    assert table.loc[(OPUS, "aaa"), "p_fold"] == 0.9 and table.loc[(SONNET, "aaa"), "p_fold"] == 0.7
    assert table.loc[(OPUS, "aaa"), "ok"] and table.loc[(OPUS, "aaa"), "answered"]
    for missing in ("bbb", "ccc"):  # truncated and errored: rows, without a p_fold
        assert not table.loc[(OPUS, missing), "answered"] and table.loc[(OPUS, missing), "p_fold"] != 0.2
        assert table.loc[(OPUS, missing), "p_fold"] != table.loc[(OPUS, missing), "p_fold"]  # NaN
    # a file of another arm, and an item answered twice, are refused
    main = {**records[0], "custom_id": llm.make_custom_id("aaa", OPUS, 1)}
    with pytest.raises(ValueError, match="not an arm-W custom_id"):
        wildtype.load_responses(_write(tmp_path / "main.jsonl", [main]), lengths)
    with pytest.raises(ValueError, match="appears twice"):
        wildtype.load_responses(_write(tmp_path / "twice.jsonl", [records[0], records[0]]), lengths)


def test_the_analysis_pairs_the_arm_with_arm_l_on_the_same_pairs(tmp_path):
    import numpy as np
    import pandas as pd

    module = _analysis()
    pairs = _pairs()
    assert len(pairs) == 4 and pairs["unit"].nunique() == 2
    lengths = {item: len(WT) for item in [*pairs["id_tol"], *pairs["id_brk"]]}
    right = dict.fromkeys(pairs["id_tol"], 0.9) | dict.fromkeys(pairs["id_brk"], 0.1)
    wrong = dict.fromkeys(pairs["id_tol"], 0.1) | dict.fromkeys(pairs["id_brk"], 0.9)
    records = [_record(item, OPUS, p) for item, p in right.items()]
    records += [_record(item, SONNET, p) for item, p in wrong.items() if item != pairs["id_brk"][0]]
    records += [_record(item, OPUS, 0.5, replicate=0) for item in right]  # a trial; not this replicate
    resp = wildtype.load_responses(_write(tmp_path / "responses.jsonl", records), lengths)
    resp = resp[resp["replicate"] == 1]
    arm_l = pd.DataFrame({"pair_id": pairs["pair_id"], f"score_{OPUS}": 1.0, f"score_{SONNET}": 0.5})
    arm_l = arm_l.set_index("pair_id").sample(frac=1.0, random_state=0)  # row order must not matter
    rule = pd.Series(right)
    base = pd.DataFrame({"esm2_llr_wt": rule, "kd_delta": -rule, "blosum62": 0.0 * rule})
    burial = pd.Series(0.5, index=pairs["pair_id"])
    acc, diff, counts, pair_scores = module.analyse(resp, pairs, arm_l, base, burial)

    def one(table, **where):
        rows = table
        for column, value in where.items():
            rows = rows[rows[column] == value]
        assert len(rows) == 1
        return rows.iloc[0]

    opus = one(acc, model=OPUS, units="corrected", subset="all")
    assert opus["mean"] == 1.0 and opus["n_pairs"] == 4 and opus["n_units"] == 2 and opus["n_missing"] == 0
    sonnet = one(acc, model=SONNET, units="registered", subset="all")
    assert sonnet["n_missing"] == 1 and sonnet["ties"] == 1 and sonnet["mean"] == pytest.approx(0.125)
    assert np.isnan(one(acc, model=OPUS, units="corrected", subset="natural")["p_vs_chance"])
    assert one(counts, model=SONNET)["absent"] == 1 and one(counts, model=OPUS)["absent"] == 0
    assert one(counts, model=OPUS)["records"] == 8 and one(counts, model=OPUS)["usable_p_fold"] == 8
    # the same pair scores as arm L give a difference of exactly 0; the registered test is the only one with a p
    same = one(diff, model=OPUS, units="corrected", reference=module.REFERENCE_ARM)
    assert same["diff"] == 0.0 and same["p"] == 1.0 and same["p_holm"] == 1.0 and same["tested"]
    lower = one(diff, model=SONNET, units="corrected", reference=module.REFERENCE_ARM)
    assert (
        lower["diff"] == pytest.approx(-0.375)
        and lower["units_W_lower"] == 2
        and lower["units_W_higher"] == 0
    )
    assert lower["p_holm"] >= lower["p"]
    described = diff[~diff["tested"]]
    assert set(described["reference"]) == {*module.RULES, module.BURIAL}
    assert described["p"].isna().all() and described["p_holm"].isna().all()
    assert one(diff, model=OPUS, units="corrected", reference="esm2_llr_wt")["diff"] == 0.0  # rule all right
    assert one(diff, model=OPUS, units="corrected", reference="kd_delta")["diff"] == 1.0  # rule all wrong
    assert one(diff, model=OPUS, units="corrected", reference="blosum62")["diff"] == 0.5  # rule all ties
    assert (pair_scores[f"score_W_{OPUS}"] == 1.0).all() and (pair_scores[f"score_L_{SONNET}"] == 0.5).all()
    # arm L scores that do not cover the pairs are an error, not a silent re-alignment
    with pytest.raises(KeyError):
        module.analyse(resp, pairs, arm_l.iloc[:2], base, burial)
    twice = pd.concat([resp, resp[resp["model"] == OPUS].head(1)])
    with pytest.raises(ValueError, match="more than one answer"):
        module.analyse(twice, pairs, arm_l, base, burial)
