"""Build site/data.js for the project page from the demo files and the result tables. No model, no network.

Usage: make_site_data.py <out.js> [--repo https://github.com/OWNER/fold-recall]

Reads demo/episode_*.json, demo/tool_cache_demo.json and the CSV tables of results/tables/, relative to the
repository root. Every number on the page comes from these files; the prose carries none.
"""

import argparse
import csv
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
MODELS = {"claude-fable-5-2": "Fable 5.2", "claude-opus-5-5": "Opus 5.5", "claude-sonnet-5-5": "Sonnet 5.5"}
REFS = [
    ("esm2_pll", "ESM-2 pseudo-likelihood", "variant only"),
    ("esmfold_plddt", "ESMFold mean pLDDT", "variant only"),
    ("kd_delta", "Hydropathy change", "needs the wild type"),
    ("esm2_llr_wt", "ESM-2 likelihood ratio", "needs the wild type"),
]
PANELS = (
    ("all", "all, registered units", "All domains", "100 domains"),
    ("corrected", "natural", "Natural proteins", "45 domains"),
    ("corrected", "design", "De novo designs", "44 domains"),
)


def read_csv(name: str) -> list[dict[str, str]]:
    with open(TABLES / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows, **want):
    hit = [r for r in rows if all(r[k] == v for k, v in want.items())]
    if len(hit) != 1:
        raise SystemExit(f"expected one row for {want}, found {len(hit)}")
    return hit[0]


def point(r) -> dict:
    return {
        "mean": float(r["mean"]),
        "lo": float(r["ci_low"]),
        "hi": float(r["ci_high"]),
        "n_pairs": int(r["n_pairs"]),
        "n_units": int(r["n_units"]),
    }


def results() -> list[dict]:
    strata, refs = read_csv("strata_accuracy.csv"), read_csv("strata_reference_accuracy.csv")
    panels = []
    for labelling, subset, title, note in PANELS:
        rows = []
        for model, name in MODELS.items():
            for arm, effort in (("M", "high"), ("L", "low")):
                r = pick(strata, arm=arm, which="rep1", scorer=model, labelling=labelling, subset=subset)
                rows.append(
                    {
                        "id": f"{model}-{effort}",
                        "group": "claude",
                        "model": model,
                        "label": f"{name}, effort {effort}",
                        "effort": effort,
                        **point(r),
                    }
                )
        for key, name, note_ref in REFS:
            r = pick(refs, arm="reference", scorer=key, labelling=labelling, subset=subset)
            rows.append(
                {"id": key, "group": "reference", "model": key, "label": name, "note": note_ref, **point(r)}
            )
        panels.append({"key": subset.split(",")[0], "title": title, "note": note, "rows": rows})
    return panels


def tool_arm() -> dict:
    acc = pick(read_csv("armT_accuracy.csv"), model="claude-opus-5-5", subset="all")
    diff = pick(read_csv("armT_differences.csv"), model="claude-opus-5-5", reference="arm_M_same_model")
    esm = pick(read_csv("armT_differences.csv"), model="claude-opus-5-5", reference="esm2_pll")
    sonnet = pick(read_csv("armT_accuracy.csv"), model="claude-sonnet-5-5", subset="all")
    return {
        "n_pairs": int(acc["n_pairs"]),
        "n_units": int(acc["n_units"]),
        "opus_with_tools": float(acc["mean"]),
        "opus_with_tools_lo": float(acc["ci_low"]),
        "opus_with_tools_hi": float(acc["ci_high"]),
        "opus_without_tools": float(diff["acc_reference"]),
        "difference": float(diff["diff"]),
        "difference_lo": float(diff["ci_low"]),
        "difference_hi": float(diff["ci_high"]),
        "esm2_alone": float(esm["acc_reference"]),
        "sonnet_with_tools": float(sonnet["mean"]),
    }


def wildtype_arm() -> dict:
    """Arm W (the wild type and the substitution are given) against arm L of the same model, corrected units."""
    acc, diff = read_csv("armW_low_accuracy.csv"), read_csv("armW_low_differences.csv")
    rows = []
    for model, name in MODELS.items():
        w = pick(acc, model=model, units="corrected", subset="all")
        d = pick(diff, model=model, units="corrected", reference="arm_L_same_model")
        rows.append(
            {
                "model": model,
                "label": name,
                "variant_only": float(d["acc_reference"]),
                **point(w),
                "difference": float(d["diff"]),
                "difference_lo": float(d["ci_low"]),
                "difference_hi": float(d["ci_high"]),
                "p_holm": float(d["p_holm"]),
            }
        )
    first = next(iter(MODELS))
    refs = [
        (key, label, note)
        for key, label, note in (
            ("esm2_llr_wt", "ESM-2 likelihood ratio", "needs the wild type"),
            ("burial_rule", "Burial rule", "needs the structure"),
            ("kd_delta", "Hydropathy change", "needs the wild type"),
        )
    ]
    references = [
        {
            "label": label,
            "note": note,
            "mean": float(pick(diff, model=first, units="corrected", reference=key)["acc_reference"]),
        }
        for key, label, note in refs
    ]
    return {
        "n_pairs": rows[0]["n_pairs"],
        "n_units": rows[0]["n_units"],
        "rows": rows,
        "references": references,
    }


def rules() -> list[dict]:
    """Section 4: simple rules and the models on the same 200 pairs (96 corrected units; exploratory tables B1 and B2)."""
    b1, b2 = read_csv("b1_accuracy.csv"), read_csv("b2_accuracy.csv")
    spec = [
        (
            b2,
            {"section": "accuracy", "method": "burial_rule"},
            "Burial rule",
            "the more buried mutated position is broken; needs the structure",
        ),
        (b2, {"section": "accuracy", "method": "esm2_pll"}, "ESM-2 pseudo-likelihood", "variant only"),
        (
            b2,
            {"section": "accuracy", "method": "all6"},
            "Mean of the six Claude answers",
            "three models, two effort levels",
        ),
        (b2, {"section": "accuracy", "method": "fable_L"}, "Fable 5.2, effort low", "best single answer set"),
        (b2, {"section": "accuracy", "method": "opus_M"}, "Opus 5.5, effort high", ""),
        (
            b1,
            {"method": "logistic_louo"},
            "Position and local hydropathy rule",
            "learned on the other domains, no protein knowledge",
        ),
        (b1, {"method": "end_distance"}, "Distance from the nearer chain end", "direction fixed in advance"),
    ]
    return [{"label": label, "note": note, **point(pick(table, **want))} for table, want, label, note in spec]


def neg(x: float, digits: int) -> str:
    """A number with a true minus sign, for the page."""
    return f"{x:.{digits}f}".replace("-", "\u2212")


def readable_tool_result(name: str, raw: str) -> str:
    d = json.loads(raw)
    cal = d["calibration"]
    if name == "fold_confidence":
        seg = d["low_confidence_segments"]
        low = "none" if not seg else json.dumps(seg, separators=(",", ":"))
        return (
            f"ESMFold mean pLDDT {d['mean_plddt']:.1f} (folded reference {cal['folded_domains']['median']:.1f}, "
            f"shuffled {cal['shuffled']['median']:.1f}); low-confidence segments: {low}"
        )
    worst = ", ".join(f"{p['residue']}{p['pos']} {neg(p['logprob'], 1)}" for p in d["lowest_positions"][:3])
    return (
        f"ESM-2 mean log-likelihood {neg(d['mean_pll'], 2)} per residue (folded reference domains "
        f"{neg(cal['folded_domains']['median'], 2)}, shuffled {neg(cal['shuffled']['median'], 2)}); "
        f"least likely residues: {worst}"
    )


def episode(label: str, cache: dict) -> dict:
    ep = json.loads((ROOT / "demo" / f"episode_{label}.json").read_text(encoding="utf-8"))
    seq, truth = ep["sequence"], ep["truth"]
    m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", truth["mutation"])
    wt, pos, new = m.group(1), int(m.group(2)), m.group(3)
    if seq[pos - 1] != new:
        raise SystemExit(f"{label}: residue {pos} of the recorded sequence is {seq[pos - 1]}, not {new}")
    entry = next((v for v in cache["entries"].values() if v["sequence"] == seq), None)
    if entry is None:
        raise SystemExit(f"{label}: sequence not in the demo tool table")
    first, last = ep["replies"][0], ep["replies"][-1]
    calls = [
        {"name": b["name"], "sequence": b["input"]["sequence"]}
        for b in first["content"]
        if b["type"] == "tool_use"
    ]
    results_by_name = {r["name"]: r["result"] for r in ep["recorded_tool_results"]}
    answer = "".join(b["text"] for b in last["content"] if b["type"] == "text")
    cut = answer.rfind("\n{")
    prose, tail = (answer[:cut], answer[cut + 1 :]) if cut > 0 else (answer, "{}")
    p_fold = json.loads(tail)["p_fold"]
    return {
        "mutation": truth["mutation"],
        "pos": pos,
        "wt": wt,
        "new": new,
        "label": truth["label"],
        "dg": truth["dg"],
        "dg_wild_type": truth["dg_wild_type"],
        "domain": truth["domain"].removesuffix(".pdb"),
        "sequence": seq,
        "logprob": entry["logprobs"],
        "plddt": entry["plddt"],
        "mean_plddt": entry["mean_plddt"],
        "mean_pll": entry["mean_pll"],
        "model": ep["model"],
        "cost_usd": ep["recorded_cost_usd"],
        "calls": [
            {**c, "result": readable_tool_result(c["name"], results_by_name[c["name"]])} for c in calls
        ],
        "tokens_turn1": first["usage"]["output_tokens"],
        "tokens_turn2": last["usage"]["output_tokens"],
        "answer": prose.strip(),
        "p_fold": p_fold,
    }


OPEN_MODELS = (
    ("q06", "Qwen3-0.6B", "chat"),
    ("q17", "Qwen3-1.7B", "chat"),
    ("q4", "Qwen3-4B", "chat"),
    ("q8", "Qwen3-8B", "chat"),
    ("q14", "Qwen3-14B", "chat"),
    ("q8b", "Qwen3-8B-Base", "base"),
    ("ol7b", "OLMo-2-7B Base", "base"),
    ("ol7i", "OLMo-2-7B Instruct", "chat"),
    ("ol13i", "OLMo-2-13B Instruct", "chat"),
)
LADDER_STEPS = (
    ("rag@0.50 - none", "Related sequences, at most 50% identical to the query"),
    ("rag@0.90 - none", "Related sequences, at most 90% identical"),
    ("rag@1.00 - none", "Related sequences, up to the parent itself"),
    ("wildtype - none", "The wild type, with the substitution named"),
)


def band(r) -> dict:
    return {"mean": float(r["mean"]), "lo": float(r["ci_low"]), "hi": float(r["ci_high"])}


def open_arm() -> dict:
    """Arm O (open-weight models, nothing added), corrected units: the yes/no answer in the form fixed for the model
    (chat form for chat models, plain text for base models), the likelihood of the sequence itself, and the share of
    test domains whose wild type scores above its own shuffle on each. `flagged` = Yes and No together hold less than
    half of the next-token probability on most variants, so the answer accuracy is shown and not read."""
    acc, aware, low = (
        read_csv("o1_open_accuracy.csv"),
        read_csv("o1_open_awareness.csv"),
        read_csv("o1_open_low_mass.csv"),
    )
    rows = []
    for tag, label, kind in OPEN_MODELS:
        answer = "Y_chat" if kind == "chat" else "Y_plain"
        rows.append(
            {
                "model": tag,
                "label": label,
                "answer_readout": answer,
                "answer": point(pick(acc, model=tag, readout=answer, units="corrected", subset="all")),
                "likelihood": point(
                    pick(acc, model=tag, readout="S_contiguous", units="corrected", subset="all")
                ),
                "aware_answer": band(pick(aware, model=tag, readout=answer)),
                "aware_likelihood": band(pick(aware, model=tag, readout="S_contiguous")),
                "flagged": pick(low, model=tag, readout=answer)["flagged"] == "True",
            }
        )
    return {"n_pairs": rows[0]["answer"]["n_pairs"], "n_units": rows[0]["answer"]["n_units"], "rows": rows}


def ladder_arm() -> dict:
    """Arm G (outside information added to the question), corrected units. `registered` are the four tests fixed in
    advance for Qwen3-8B (Holm over the four); `wildtype` is the last rung for every chat model (descriptive);
    `decoy_q8` is the unrelated-rows control at the same cap as the parent rung."""
    diff, low = read_csv("g1_ladder_differences.csv"), read_csv("g1_ladder_low_mass.csv")
    registered = []
    for comparison, label in LADDER_STEPS:
        d = pick(diff, model="q8", comparison=comparison, units="corrected", tested="True")
        registered.append(
            {
                "label": label,
                "n_pairs": int(d["n_pairs"]),
                "n_units": int(d["n_units"]),
                "without": float(d["acc_b"]),
                "with": float(d["acc_a"]),
                "difference": float(d["diff"]),
                "lo": float(d["ci_low"]),
                "hi": float(d["ci_high"]),
                "p_holm": float(d["p_holm"]),
            }
        )
    wild = []
    for tag, label, kind in OPEN_MODELS:
        if kind != "chat":
            continue
        d = pick(diff, model=tag, comparison="wildtype - none", units="corrected")
        flagged = any(pick(low, model=tag, condition=c)["flagged"] == "True" for c in ("none", "wildtype"))
        wild.append(
            {
                "model": tag,
                "label": label,
                "alone": float(d["acc_b"]),
                "given": float(d["acc_a"]),
                "difference": float(d["diff"]),
                "lo": float(d["ci_low"]),
                "hi": float(d["ci_high"]),
                "registered": d["tested"] == "True",
                "flagged": flagged,
            }
        )
    decoy = pick(diff, model="q8", comparison="distractor@1.00 - none", units="corrected")
    n_pairs = int(pick(diff, model="q8", comparison="wildtype - none", units="corrected")["n_pairs"])
    return {
        "registered": registered,
        "wildtype": wild,
        "n_pairs": n_pairs,
        "decoy_q8": {
            "difference": float(decoy["diff"]),
            "lo": float(decoy["ci_low"]),
            "hi": float(decoy["ci_high"]),
            "n_pairs": int(decoy["n_pairs"]),
        },
    }


PART2_ROWS = (
    ("ol7b", "Y_plain", "OLMo-2-7B, untrained"),
    ("F1", "Y_plain", "F1: trained on the clean pool, true labels"),
    ("F0", "Y_plain", "F0: the same, labels swapped at random"),
    ("F3", "Y_plain", "F3: trained on the wider pool, true labels"),
    ("variant_hydropathy_sum", "exploratory reference", "Rule, no model: hydropathy of the variant"),
)
PART2_TESTS = (
    ("T1", "F1 minus the untrained model"),
    ("T2", "F1 minus F0, the scrambled-label control"),
    ("T3", "F3 minus F1, on the pairs whose domain has relatives in F3's pool"),
)


def part2_arm() -> dict:
    """Part 2 (arm F), corrected units: pair accuracy of the untrained model, the three trained arms and, as an
    exploratory reference, a rule that needs no model; the three registered comparisons (Holm over the three) and the
    registered masking test for F1."""
    # p2_comp_* holds the registered rows plus the exploratory hydropathy rule and the composition control on
    # residue-shuffled variants.
    acc, tests, masking = (
        read_csv("p2_comp_accuracy.csv"),
        read_csv("p2_comp_tests.csv"),
        read_csv("p2_comp_masking.csv"),
    )
    shuf_acc, shuf_change = (
        read_csv("p2_comp_composition_accuracy.csv"),
        read_csv("p2_comp_composition_change.csv"),
    )
    claude, claude_plain = read_csv("p2_claude_mask_masking.csv"), read_csv("p2_claude_mask_unmasked.csv")
    rows = [
        {
            "model": model,
            "label": label,
            **point(pick(acc, model=model, readout=readout, units="corrected", subset="all")),
        }
        for model, readout, label in PART2_ROWS
    ]
    registered = []
    for name, label in PART2_TESTS:
        t = pick(tests, comparison=name, units="corrected")
        registered.append(
            {
                "label": label,
                "n_pairs": int(t["n_pairs"]),
                "difference": float(t["diff"]),
                "lo": float(t["ci_low"]),
                "hi": float(t["ci_high"]),
                "p_holm": float(t["p_holm"]),
            }
        )
    m = pick(masking, model="F1", units="corrected")
    composition = []
    for model, label in (("F1", "F1"), ("F0", "F0"), ("F3", "F3"), ("ol7b", "Untrained")):
        a = pick(shuf_acc, model=model, units="corrected", subset="all")
        c = pick(shuf_change, model=model, units="corrected")
        composition.append(
            {
                "label": label,
                "real": float(c["acc_b"]),
                "shuffled": point(a),
                "change": float(c["diff"]),
                "lo": float(c["ci_low"]),
                "hi": float(c["ci_high"]),
            }
        )
    k = pick(claude, units="corrected")
    plain = {r["kind"]: float(r["unmasked"]) for r in claude_plain}
    return {
        "rows": rows,
        "registered": registered,
        "composition": composition,
        "masking": {
            "difference": float(m["diff"]),
            "lo": float(m["ci_low"]),
            "hi": float(m["ci_high"]),
            "p": float(m["p"]),
            "n_units": int(m["n_units"]),
        },
        "claude_masking": {
            "difference": float(k["diff"]),
            "lo": float(k["ci_low"]),
            "hi": float(k["ci_high"]),
            "p": float(k["p"]),
            "n_units": int(k["n_units"]),
            "unmasked_gap": plain["tolerated"] - plain["broken"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repo", default="")
    a = ap.parse_args()
    cache = json.loads((ROOT / "demo" / "tool_cache_demo.json").read_text(encoding="utf-8"))
    broken, tolerated = episode("broken", cache), episode("tolerated", cache)
    if broken["domain"] != tolerated["domain"] or broken["new"] != tolerated["new"]:
        raise SystemExit("the two episodes are not a matched pair")
    data = {
        "repo": a.repo.rstrip("/"),
        "pair": {"broken": broken, "tolerated": tolerated},
        "reference_scale": cache["calibration"],
        "results": results(),
        "tool_arm": tool_arm(),
        "rules": rules(),
        "wildtype_arm": wildtype_arm(),
        "open_arm": open_arm(),
        "ladder_arm": ladder_arm(),
        "part2_arm": part2_arm(),
    }
    pathlib.Path(a.out).write_text(
        "window.FOLDRECALL = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
