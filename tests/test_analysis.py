import numpy as np
import pandas as pd

from foldrecall import analysis


def _items():
    rows = []
    for d, unit in (("A.pdb", "u1"), ("B.pdb", "u2"), ("C.pdb", "u2")):
        for pair in (0, 1):
            for kind in ("broken", "tolerated"):
                rows.append(
                    {
                        "domain": d,
                        "pair": pair,
                        "kind": kind,
                        "unit": unit,
                        "stratum": "natural",
                        "split": "test",
                        "item_id": f"{d}-{kind}-{pair}",
                    }
                )
        rows.append(
            {
                "domain": d,
                "pair": -1,
                "kind": "wt",
                "unit": unit,
                "stratum": "natural",
                "split": "test",
                "item_id": f"{d}-wt",
            }
        )
    return pd.DataFrame(rows)


def test_pair_table_has_one_row_per_pair():
    p = analysis.pair_table(_items())
    assert len(p) == 6 and p["pair_id"].is_unique
    assert set(p.columns) >= {"id_tol", "id_brk", "unit", "stratum", "split", "pair_id"}
    assert (p["id_tol"].str.contains("tolerated")).all() and (p["id_brk"].str.contains("broken")).all()


def test_missing_scores_count_as_chance_and_are_counted():
    p = analysis.pair_table(_items())
    s = {i: 0.2 for i in _items()["item_id"] if "broken" in i}
    s.update({i: 0.9 for i in _items()["item_id"] if "tolerated" in i})
    s = pd.Series(s)
    assert analysis.score_pairs(p, s).tolist() == [1.0] * 6
    s2 = s.copy()
    s2[p.loc[0, "id_tol"]] = np.nan
    sc = analysis.score_pairs(p, s2)
    assert sc[0] == 0.5 and sc[1:].tolist() == [1.0] * 5
    assert analysis.n_missing(p, s2) == 1


def test_ties_score_half_and_accuracy_row_is_unit_weighted():
    p = analysis.pair_table(_items())
    s = pd.Series({i: 0.5 for i in _items()["item_id"]})
    sc = analysis.score_pairs(p, s)
    assert sc.tolist() == [0.5] * 6
    row = analysis.accuracy_row(p, sc)
    assert row["mean"] == 0.5 and row["ties"] == 6 and row["n_units"] == 2 and row["n_pairs"] == 6


def _record(item_id, model, text, stop_reason="end_turn", truncated=False):
    from foldrecall import llm

    return {
        "custom_id": llm.make_custom_id(item_id, model, 1, "main"),
        "result_type": "succeeded",
        "stop_reason": stop_reason,
        "refused": False,
        "truncated": truncated,
        "text": text,
        "usage": {"input_tokens": 100, "output_tokens": 50},
        "cost_usd": 0.001,
    }


def test_a_truncated_answer_is_missing_even_with_a_parsable_p_fold(tmp_path):
    import json

    answer = 'Reasoning.\n{"p_fold": 0.8, "ss": "' + "H" * 40 + '", "contacts": [[3, 30, 0.9]]}'
    path = tmp_path / "responses.jsonl"
    recs = [
        _record("aaaaaaaaaaaa", "claude-opus-5-5", answer),
        _record("bbbbbbbbbbbb", "claude-opus-5-5", answer, stop_reason="max_tokens", truncated=True),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    t = analysis.load_responses(str(path), {"aaaaaaaaaaaa": 40, "bbbbbbbbbbbb": 40}).set_index("item_id")
    assert t.loc["aaaaaaaaaaaa", "answered"] and t.loc["aaaaaaaaaaaa", "p_fold"] == 0.8
    cut = t.loc["bbbbbbbbbbbb"]
    assert cut["truncated"] and not cut["answered"] and not cut["p_ok"] and np.isnan(cut["p_fold"])
    assert not isinstance(cut["ss"], str) and list(cut["contacts"]) == []
    # and it scores 0.5 in a pair, counted as missing (PROTOCOL.md section 6)
    pairs = pd.DataFrame({"id_tol": ["aaaaaaaaaaaa"], "id_brk": ["bbbbbbbbbbbb"]})
    assert (
        analysis.score_pairs(pairs, t["p_fold"]).tolist() == [0.5]
        and analysis.n_missing(pairs, t["p_fold"]) == 1
    )


def test_p_text_states_the_monte_carlo_floor_as_a_bound():
    floor = 1 / 200001
    assert analysis.p_text(floor, "monte_carlo") == "<=5e-6"
    assert analysis.p_text(4.9999750001249995e-06, "monte_carlo") == "<=5e-6"
    assert analysis.p_text(1.4999925000374999e-05, "monte_carlo") == "1.5e-05"
    assert analysis.p_text(0.0625, "exact") == "0.062"
    assert analysis.p_text(1 / 1024, "exact") == "0.00098"  # an exact p can be that small: no floor
    assert analysis.p_text(float("nan"), "") == "not tested"
    assert analysis.p_text(1 / 1001, "monte_carlo", n_mc=1000) == "<=1e-3"
