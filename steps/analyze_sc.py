"""Analysis SC (PROTOCOL.md 9 Dec 19:57, "REGISTRATION of analysis SC"): structural claims in the recorded answers.

Exploratory and post hoc. No model call: only the recorded answers of part 1 (arm M effort high replicate 1 is the
base; arm L, arm R replicate 2 and the open-weight verbal answers for SC5). The rules and statistics are the
registered ones, in `foldrecall.structclaims` (pure functions) and `foldrecall.stats` (unit bootstrap 10,000 draws seed 0,
sign-flip test, Holm); the unit is the corrected homology unit of `openarm.test_pairs`.

  SC1 (primary)  own-contact rule: c(p) = sum of the stated probabilities of the contacts with an end within 2
                 residues of p; the larger c is called broken. A domain whose wild-type answer has no valid contact
                 list scores 0.5 on its pairs and is counted. Sensitivity: windows 0 and 1, unweighted counts.
                 (i) rule vs 0.5; (ii) rule minus the model's own p_fold pair accuracy, Holm over the 3 models.
                 References: the same rule on the AlphaFold contact map, the burial rule and ESM-2 (existing numbers).
  SC2            own-secondary-structure rule (H/E structured, C not); reference: DSSP of the AlphaFold model.
  SC3            Spearman correlation over corrected units of unit mean p_fold pair score and unit mean P@L/5 of the
                 wild-type answers (Q3 descriptive); unit bootstrap interval, permutation p (10,000), Holm over models.
  SC4            d(p) = c(p) from a variant answer minus c(p) from the wild-type answer (window 2); pair statistic
                 d(broken) - d(tolerated); a pair without a valid list in any of its three answers is dropped and counted.
  SC5            SC1 on arm L, arm R (replicate 2) and the open-weight verbal answers; no tests.

A sanity gate runs first: the model's own p_fold pair accuracy on arm M and the wild-type Q3 / P@L/5 are recomputed and
must reproduce the existing tables (b2_pairs.csv, armM_high_structure_wt_rows_corrected.csv); otherwise the script stops.

Usage: analyze_sc.py --out <new folder> [--runs $FOLDRECALL_RUNS] [--data $FOLDRECALL_DATA] [--results <folder of b2_pairs.csv>]
Needs Biopython (structure files). CPU only, single thread.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"                       # run_py.sh asks for 4; this analysis is light and the node is shared

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from foldrecall import analysis, openarm, prompts, stats, structure  # noqa: E402
from foldrecall import structclaims as sc  # noqa: E402

MUTATION = re.compile(r"^([A-Z])(\d+)([A-Z])$")
WINDOW = 2
VARIANTS = (("primary_w2_weighted", 2, True), ("w0_weighted", 0, True), ("w1_weighted", 1, True),
            ("w2_unweighted", 2, False))
ARM_M, ARM_L, ARM_R = "armM_r1", "armL_r1", "armR_r2"
SIGN_FLIP_MC = 200000


def tag(model: str) -> str:
    for t in ("fable", "opus", "sonnet"):
        if t in model:
            return t
    raise ValueError(f"unknown model name {model!r}")


# ------------------------------------------------------------------------------------------------ inputs
def parse_mutation(text: str) -> tuple[str, int, str]:
    m = MUTATION.match(text)
    if not m:
        raise ValueError(f"cannot parse mutation {text!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def build_pairs(items: pd.DataFrame, clusters: pd.Series) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """The 200 test pairs with corrected units, the mutated positions (1-based) and the wild-type item of the domain."""
    pairs = openarm.test_pairs(items, clusters)
    test = items[items["split"] == "test"]
    wt_item = test[test["kind"] == "wt"].set_index("domain")["item_id"].to_dict()
    wt_seq = test[test["kind"] == "wt"].set_index("domain")["seq"].to_dict()
    mut = test.set_index("item_id")["mutation"].to_dict()
    seq = test.set_index("item_id")["seq"].to_dict()
    pb, pt = [], []
    for _, p in pairs.iterrows():
        w = wt_seq[p["domain"]]
        for col, store in (("id_brk", pb), ("id_tol", pt)):
            aa, pos, new = parse_mutation(mut[p[col]])
            assert w[pos - 1] == aa and seq[p[col]] == w[:pos - 1] + new + w[pos:], p[col]   # 1-based, exact substitution
            store.append(pos)
    pairs = pairs.assign(pos_brk=pb, pos_tol=pt, id_wt=pairs["domain"].map(wt_item))
    return pairs, wt_item, wt_seq


def answer_dicts(frame: pd.DataFrame) -> dict[str, dict]:
    """item_id -> parsed answer (answered, contacts, ss, ss_ok, p_fold). One row per item or it is an error."""
    if frame["item_id"].duplicated().any():
        raise ValueError("an item occurs twice in one answer set")
    cols = ["answered", "contacts", "ss", "ss_ok", "p_fold"]
    return {r["item_id"]: {c: r[c] for c in cols} for r in frame.to_dict("records")}


def load_api_arm(path: pathlib.Path, lengths: dict[str, int], replicate: int) -> dict[str, dict[str, dict]]:
    resp = analysis.load_responses(str(path), lengths)
    resp = resp[(resp["kind"] == "main") & (resp["replicate"] == replicate)]
    return {m: answer_dicts(g) for m, g in resp.groupby("model")}


def load_open_v(path: pathlib.Path, lengths: dict[str, int]) -> tuple[str, dict[str, dict]]:
    """One open-weight V file read-only (openmodels.read_records would cut a last line without newline). Parsed with the
    registered parser exactly as openarm.verbal_table does; a truncated or empty answer is not parsed."""
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tags = {r["tag"] for r in recs}
    if len(tags) != 1 or {r["readout"] for r in recs} != {"V"}:
        raise ValueError(f"{path} is not one V run of one model")
    rows = []
    for r in recs:
        text = r.get("text") or ""
        answered = r.get("result_type") == "succeeded" and not r.get("truncated") and bool(text.strip())
        parsed = prompts.parse(text, lengths[r["item_id"]]) if answered else None
        rows.append({"item_id": r["item_id"], "answered": bool(answered),
                     "contacts": parsed.contacts if parsed else [],
                     "ss": parsed.ss if parsed and parsed.ss_ok else None,
                     "ss_ok": bool(parsed and parsed.ss_ok),
                     "p_fold": parsed.p_fold if parsed and parsed.p_ok else float("nan")})
    return tags.pop(), answer_dicts(pd.DataFrame(rows))


def load_reference(domains, wt_seq: dict[str, str], root: pathlib.Path) -> dict[str, dict | None]:
    """AlphaFold model of each wild type: DSSP string, contact map (wild-type numbering), length and offset."""
    ref: dict[str, dict | None] = {}
    for dom in domains:
        try:
            bb = structure.load_backbone(structure.find_structure(dom, root), wt_seq[dom])
            ref[dom] = {"ss": structure.secondary_structure(bb), "contacts": structure.contact_map(bb),
                        "length": len(bb), "offset": bb.wt_offset, "bb": bb, "match": bb.match}
        except Exception as err:       # kept visible: a domain without a reference is unscorable, never dropped silently
            print(f"  reference structure failed for {dom}: {type(err).__name__}: {err}")
            ref[dom] = None
    return ref


# ---------------------------------------------------------------------------------------------- statistics
def accuracy(scores: np.ndarray, units: np.ndarray, missing: np.ndarray | None = None, test: bool = True) -> dict:
    """n, unit-weighted accuracy, unit bootstrap interval (10,000, seed 0), exact/MC sign-flip p against 0.5, ties."""
    scores = np.asarray(scores, dtype=float)
    s = stats.summary_row(scores, units)
    per_unit, _ = stats.unit_means(scores, units)
    miss = np.zeros(len(scores), bool) if missing is None else np.asarray(missing, bool)
    out = {"n_pairs": s["n_pairs"], "n_units": s["n_units"], "accuracy": s["mean"], "ci_low": s["ci_low"],
           "ci_high": s["ci_high"], "n_missing_pairs": int(miss.sum()),
           "n_ties": int(((scores == 0.5) & ~miss).sum()),
           "tie_rate": float(((scores == 0.5) & ~miss).sum() / max(1, (~miss).sum()))}
    if test:
        sf = stats.sign_flip_test(per_unit - 0.5, n_mc=SIGN_FLIP_MC, seed=0)
        out.update(p_vs_chance=sf.p, p_method=sf.method)
    return out


def paired(a: np.ndarray, b: np.ndarray, pairs: pd.DataFrame, prefix: str = "diff") -> dict:
    d = stats.paired_difference(a, b, pairs["unit_corrected"].to_numpy(), ids_a=pairs["pair_id"].to_numpy(),
                                ids_b=pairs["pair_id"].to_numpy())
    return {f"{prefix}": d.diff, f"{prefix}_ci_low": d.ci_low, f"{prefix}_ci_high": d.ci_high, f"{prefix}_p": d.p,
            f"{prefix}_p_method": d.p_method}


# ------------------------------------------------------------------------------------------------- SC rules
def contact_rule_scores(pairs: pd.DataFrame, answers: dict[str, dict], window: int,
                        weighted: bool) -> tuple[np.ndarray, np.ndarray]:
    """SC1 pair scores of one answer set and which pairs had no valid wild-type list (scored 0.5)."""
    scores = np.full(len(pairs), 0.5)
    missing = np.zeros(len(pairs), bool)
    for k, p in enumerate(pairs.itertuples()):
        row = answers.get(p.id_wt)
        lst = row["contacts"] if row is not None and row["answered"] else None
        if not sc.has_list(lst):
            missing[k] = True
            continue
        scores[k] = sc.contact_pair_score(lst, p.pos_brk, p.pos_tol, window, weighted)
    return scores, missing


def reference_contact_scores(pairs: pd.DataFrame, ref: dict, window: int) -> tuple[np.ndarray, np.ndarray]:
    """The same rule on the AlphaFold contact map (C-beta, < 8 A, separation >= 12, counts with weight 1)."""
    scores = np.full(len(pairs), 0.5)
    missing = np.zeros(len(pairs), bool)
    for k, p in enumerate(pairs.itertuples()):
        r = ref.get(p.domain)
        covered = r is not None and all(r["offset"] < x <= r["offset"] + r["length"] for x in (p.pos_brk, p.pos_tol))
        if not covered:
            missing[k] = True
            continue
        scores[k] = sc.contact_pair_score(sc.reference_contacts(r["contacts"]), p.pos_brk, p.pos_tol, window, False)
    return scores, missing


def ss_rule_scores(pairs: pd.DataFrame, answers: dict[str, dict], lengths: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    scores = np.full(len(pairs), 0.5)
    missing = np.zeros(len(pairs), bool)
    for k, p in enumerate(pairs.itertuples()):
        row = answers.get(p.id_wt)
        ss = row["ss"] if row is not None and row["answered"] and row["ss_ok"] else None
        s, ok = sc.ss_pair_score(ss, p.pos_brk, p.pos_tol, length=lengths[p.id_wt])
        scores[k], missing[k] = s, not ok
    return scores, missing


def reference_ss_scores(pairs: pd.DataFrame, ref: dict) -> tuple[np.ndarray, np.ndarray]:
    scores = np.full(len(pairs), 0.5)
    missing = np.zeros(len(pairs), bool)
    for k, p in enumerate(pairs.itertuples()):
        r = ref.get(p.domain)
        s, ok = (0.5, False) if r is None else sc.ss_pair_score(r["ss"], p.pos_brk, p.pos_tol, offset=r["offset"])
        scores[k], missing[k] = s, not ok
    return scores, missing


def p_l5(row: dict | None, r: dict | None) -> float:
    """P@L/5 as in analyze_structure.py: denominator L/5 of the structure; an answered wild type without a valid long-range
    contact scores 0; no answer at all is missing."""
    if r is None or row is None or not row["answered"]:
        return float("nan")
    return structure.precision_at_l5(row["contacts"], r["contacts"], r["length"], min_sep=12)


def q3_value(row: dict | None, r: dict | None) -> float:
    if r is None or row is None or not row["ss_ok"] or len(row["ss"]) != len(r["ss"]):
        return float("nan")
    return structure.q3(row["ss"], r["ss"])


# ------------------------------------------------------------------------------------------------- the gates
def sanity_gate(pairs, arm_m, ref, wt_item, b2: pd.DataFrame, rows_table: pd.DataFrame, out: pathlib.Path) -> None:
    """Own p_fold pair accuracy and wild-type Q3 / P@L/5 recomputed from the raw answers must equal the existing tables."""
    units = pairs["unit_corrected"].to_numpy()
    b2 = b2.loc[pairs["pair_id"]]                  # b2_pairs.csv indexed by pair_id
    rows, bad = [], []
    for model, ans in arm_m.items():
        t = tag(model)
        series = pd.Series({i: a["p_fold"] for i, a in ans.items()})
        mine = analysis.score_pairs(pairs, series)
        theirs = b2[f"score_{t}_M"].to_numpy(dtype=float)
        n_diff = int((mine != theirs).sum())
        _, acc_mine = stats.unit_means(mine, units)
        _, acc_theirs = stats.unit_means(theirs, units)
        # wild-type structure rows
        old = rows_table[rows_table["model"] == model].set_index("domain")
        q_diff = p_diff = 0
        for dom, item in wt_item.items():
            q_new, p_new = q3_value(ans.get(item), ref[dom]), p_l5(ans.get(item), ref[dom])
            for new, col in ((q_new, "q3"), (p_new, "p_l5")):
                o = old.loc[dom, col] if dom in old.index else float("nan")
                same = (np.isnan(new) and np.isnan(o)) or (not np.isnan(new) and not np.isnan(o) and abs(new - o) < 1e-9)
                if not same:
                    q_diff += col == "q3"
                    p_diff += col == "p_l5"
        rows.append({"model": model, "pfold_pair_accuracy_recomputed": acc_mine, "pfold_pair_accuracy_existing": acc_theirs,
                     "pairs_differing": n_diff, "wt_q3_rows_differing": int(q_diff), "wt_p_l5_rows_differing": int(p_diff)})
        if n_diff or q_diff or p_diff:
            bad.append(model)
    gate = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\nSANITY GATE (recomputed from the raw answers vs the existing tables)")
    print(gate.round(6).to_string(index=False))
    gate.to_csv(out / "sc_gate.csv", index=False)
    if bad:
        raise SystemExit(f"SANITY GATE FAILED for {bad}: the recomputation does not reproduce the existing tables; stopped")
    print("gate passed: pair scores and wild-type Q3 / P@L/5 reproduce the existing tables exactly")


# -------------------------------------------------------------------------------------------------- main
def run(args: argparse.Namespace) -> int:
    runs = pathlib.Path(args.runs)
    data = pathlib.Path(args.data)
    results = pathlib.Path(args.results) if args.results else runs / "results"
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=False)       # a new folder: nothing is overwritten
    print(f"analysis SC  {datetime.now():%F %T}  {platform.node()}  python {sys.version.split()[0]}  numpy {np.__version__}  "
          f"pandas {pd.__version__}\nout: {out}")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 200)

    items = pd.read_csv(runs / "items_v3" / "items_private.csv")
    public = pd.read_csv(runs / "items_v3" / "items_public.csv")
    lengths = dict(zip(public["item_id"], public["length"], strict=True))
    clusters = pd.read_csv(data / "Single_DMS_list.csv", usecols=["name", "WT_cluster"], dtype=str).set_index("name")["WT_cluster"]
    pairs, wt_item, wt_seq = build_pairs(items, clusters)
    strata = pd.read_csv(results / "strata_provenance.csv").set_index("domain")
    assert (pairs["unit_corrected"] == pairs["domain"].map(strata["unit_corrected"])).all(), "units differ from the strata table"
    units = pairs["unit_corrected"].to_numpy()
    print(f"{len(pairs)} pairs, {pairs['domain'].nunique()} domains, {pairs['unit_corrected'].nunique()} corrected units")
    b2 = pd.read_csv(results / "b2_pairs.csv")
    assert set(b2["pair_id"]) == set(pairs["pair_id"]), "b2_pairs.csv has other pairs"
    b2 = b2.set_index("pair_id").loc[pairs["pair_id"]]

    ref = load_reference(sorted(wt_item), wt_seq, data / "AlphaFold_model_PDBs")
    print("reference structures:", pd.Series([r["match"] if r else "FAILED" for r in ref.values()]).value_counts().to_dict())

    arm_m = load_api_arm(runs / "api" / ARM_M / "responses.jsonl", lengths, 1)
    arm_l = load_api_arm(runs / "api" / ARM_L / "responses.jsonl", lengths, 1)
    arm_r = load_api_arm(runs / "api" / ARM_R / "responses.jsonl", lengths, 2)
    models = sorted(arm_m)
    print("models:", models)

    sanity_gate(pairs, arm_m, ref, wt_item, b2, pd.read_csv(results / "armM_high_structure_wt_rows_corrected.csv"), out)

    own = {m: analysis.score_pairs(pairs, pd.Series({i: a["p_fold"] for i, a in arm_m[m].items()})) for m in models}
    own_missing = {m: analysis.n_missing(pairs, pd.Series({i: a["p_fold"] for i, a in arm_m[m].items()})) for m in models}

    # ---------------------------------------------------------------- index-base check and a hand-checkable example
    chk = []
    for m in models:
        for shift in (-1, 0, 1):
            vals = []
            for dom, item in wt_item.items():
                row, r = arm_m[m].get(item), ref[dom]
                if r is None or row is None or not row["answered"]:
                    continue
                moved = [(i + shift, j + shift, q) for i, j, q in row["contacts"]]
                vals.append(structure.precision_at_l5(moved, r["contacts"], r["length"], min_sep=12))
            chk.append({"model": m, "index_shift": shift, "p_l5_mean": float(np.mean(vals)), "n": len(vals)})
    chk = pd.DataFrame(chk)
    print("\nINDEX-BASE CHECK: P@L/5 of arm M wild-type contacts when every index is shifted (0 = as stated; 1-based expected best)")
    print(chk.round(4).to_string(index=False))
    chk.to_csv(out / "sc_index_check.csv", index=False)
    dom0 = next(d for d in sorted(wt_item) if ref[d] is not None)
    r0 = ref[dom0]
    print(f"\nHAND-CHECKABLE EXAMPLE, domain {dom0}, length {len(wt_seq[dom0])}, structure offset {r0['offset']}:")
    for m in models:
        for i, j, q in arm_m[m][wt_item[dom0]]["contacts"][:3]:
            a, b = i - 1 - r0["offset"], j - 1 - r0["offset"]
            dist = float(np.linalg.norm(r0["bb"].CB[a] - r0["bb"].CB[b]))
            print(f"  {tag(m)}: contact ({i}, {j}, p={q}): residues {wt_seq[dom0][i - 1]}{i} - {wt_seq[dom0][j - 1]}{j}, "
                  f"CB-CB {dist:.1f} A, in AlphaFold map: {(i, j) in r0['contacts']}")

    # ----------------------------------------------------------------------------------------------- SC1
    rows, per_pair = [], []
    for m in models:
        n_dom_missing = sum(not sc.has_list(arm_m[m][wt_item[d]]["contacts"] if wt_item[d] in arm_m[m] and arm_m[m][wt_item[d]]["answered"] else None)
                            for d in wt_item)
        n_unans = sum(not (wt_item[d] in arm_m[m] and arm_m[m][wt_item[d]]["answered"]) for d in wt_item)
        for name, window, weighted in VARIANTS:
            s, miss = contact_rule_scores(pairs, arm_m[m], window, weighted)
            row = {"sc": "SC1", "model": m, "rule": "own_contact", "variant": name, "window": window, "weighted": weighted,
                   "n_domains": len(wt_item), "n_domains_no_valid_list": n_dom_missing, "n_domains_unanswered": n_unans,
                   **accuracy(s, units, miss), "own_pfold_accuracy": stats.unit_means(own[m], units)[1],
                   "own_pfold_n_missing_pairs": own_missing[m], **paired(s, own[m], pairs),
                   "tested_in_family": name == "primary_w2_weighted"}
            rows.append(row)
            per_pair.append(pd.DataFrame({"model": m, "variant": name, "pair_id": pairs["pair_id"], "unit": units,
                                          "score": s, "missing": miss}))
        per_pair.append(pd.DataFrame({"model": m, "variant": "own_pfold", "pair_id": pairs["pair_id"], "unit": units,
                                      "score": own[m], "missing": False}))
    sc1 = pd.DataFrame(rows)
    prim = sc1["variant"] == "primary_w2_weighted"
    sc1["diff_p_holm"] = np.nan
    sc1.loc[prim, "diff_p_holm"] = stats.holm(sc1.loc[prim, "diff_p"].to_numpy())
    sc1["reading"] = ""
    for idx in sc1.index[prim]:
        r = sc1.loc[idx]
        sc1.loc[idx, "reading"] = sc.reading_sc1(r["ci_low"], r["ci_high"], r["diff"], r["diff_p_holm"])
    refrows = []
    for window in (2, 1, 0):
        s, miss = reference_contact_scores(pairs, ref, window)
        refrows.append({"sc": "SC1", "model": "reference", "rule": "alphafold_contact_map", "variant": f"w{window}_count",
                        "window": window, "weighted": False, **accuracy(s, units, miss)})
        per_pair.append(pd.DataFrame({"model": "reference", "variant": f"alphafold_w{window}", "pair_id": pairs["pair_id"],
                                      "unit": units, "score": s, "missing": miss}))
    for col, name in (("score_burial_rule", "burial_rule"), ("score_esm2_pll", "esm2_pll")):
        s = b2[col].to_numpy(dtype=float)
        refrows.append({"sc": "SC1", "model": "reference", "rule": name, "variant": "existing", **accuracy(s, units)})
        per_pair.append(pd.DataFrame({"model": "reference", "variant": name, "pair_id": pairs["pair_id"], "unit": units,
                                      "score": s, "missing": False}))
    sc1 = pd.concat([sc1, pd.DataFrame(refrows)], ignore_index=True)
    sc1.to_csv(out / "sc_1_contact_rule.csv", index=False)
    pd.concat(per_pair).to_csv(out / "sc_1_pair_scores.csv", index=False)
    show = ["model", "rule", "variant", "n_pairs", "n_units", "n_domains_no_valid_list", "n_missing_pairs", "tie_rate", "accuracy", "ci_low",
            "ci_high", "p_vs_chance", "own_pfold_accuracy", "diff", "diff_ci_low", "diff_ci_high", "diff_p", "diff_p_holm"]
    print("\nSC1 own-contact rule")
    print(sc1[[c for c in show if c in sc1]].round(4).to_string(index=False))
    primary = sc1["variant"] == "primary_w2_weighted"
    print(sc1.loc[primary, ["model", "reading"]].to_string(index=False))

    # ----------------------------------------------------------------------------------------------- SC2
    rows = []
    for m in models:
        s, miss = ss_rule_scores(pairs, arm_m[m], lengths)
        n_inv = sum(not (wt_item[d] in arm_m[m] and arm_m[m][wt_item[d]]["answered"] and arm_m[m][wt_item[d]]["ss_ok"])
                    for d in wt_item)
        rows.append({"sc": "SC2", "model": m, "rule": "own_ss", "n_domains": len(wt_item), "n_domains_invalid_string": n_inv,
                     **accuracy(s, units, miss), "own_pfold_accuracy": stats.unit_means(own[m], units)[1],
                     **paired(s, own[m], pairs)})
    s, miss = reference_ss_scores(pairs, ref)
    rows.append({"sc": "SC2", "model": "reference", "rule": "dssp_alphafold", **accuracy(s, units, miss)})
    sc2 = pd.DataFrame(rows)
    sc2.to_csv(out / "sc_2_ss_rule.csv", index=False)
    print("\nSC2 own-secondary-structure rule (p vs chance and the difference to own p_fold are descriptive: not registered)")
    print(sc2[[c for c in ("model", "n_pairs", "n_units", "n_domains_invalid_string", "n_missing_pairs", "tie_rate", "accuracy", "ci_low",
                           "ci_high", "p_vs_chance", "diff", "diff_ci_low", "diff_ci_high") if c in sc2]].round(4).to_string(index=False))

    # ----------------------------------------------------------------------------------------------- SC3
    dom_unit = pairs.drop_duplicates("domain").set_index("domain")["unit_corrected"]
    pair_unit_mean = pd.DataFrame({"unit": units}).assign(**{m: own[m] for m in models}).groupby("unit").mean()
    rows, unit_rows = [], []
    for m in models:
        wt = pd.DataFrame([{"domain": d, "unit": dom_unit[d], "p_l5": p_l5(arm_m[m].get(wt_item[d]), ref[d]),
                            "q3": q3_value(arm_m[m].get(wt_item[d]), ref[d])} for d in wt_item])
        for metric in ("p_l5", "q3"):
            um = wt.dropna(subset=[metric]).groupby("unit")[metric].mean()
            both = pd.concat([pair_unit_mean[m].rename("pair_score"), um.rename(metric)], axis=1, join="inner")
            n_dropped = pair_unit_mean.shape[0] - len(both)
            x, y = both["pair_score"].to_numpy(), both[metric].to_numpy()
            lo, hi, n_bad = sc.spearman_bootstrap(x, y, 10000, 0)
            rows.append({"sc": "SC3", "model": m, "metric": metric, "n_units": len(both), "n_units_dropped": n_dropped,
                         "rho": sc.spearman(x, y), "ci_low": lo, "ci_high": hi, "n_boot_undefined": n_bad,
                         "p_perm": sc.spearman_permutation_p(x, y, 10000, 0), "registered": metric == "p_l5"})
            unit_rows.append(both.reset_index().assign(model=m, metric=metric).rename(columns={metric: "wt_value"}))
    sc3 = pd.DataFrame(rows)
    sc3["p_holm"] = np.nan
    pm = sc3["metric"] == "p_l5"
    sc3.loc[pm, "p_holm"] = stats.holm(sc3.loc[pm, "p_perm"].to_numpy())
    sc3.to_csv(out / "sc_3_link.csv", index=False)
    pd.concat(unit_rows).to_csv(out / "sc_3_unit_values.csv", index=False)
    print("\nSC3 Spearman over corrected units: unit mean p_fold pair score vs unit mean wild-type P@L/5 (Holm) and Q3 (descriptive)")
    print(sc3.round(4).to_string(index=False))

    # ----------------------------------------------------------------------------------------------- SC4
    rows, vrows, pair_rows = [], [], []
    for m in models:
        a = arm_m[m]
        recs = []
        for p in pairs.itertuples():
            lists = {}
            for key, item in (("wt", p.id_wt), ("brk", p.id_brk), ("tol", p.id_tol)):
                row = a.get(item)
                lists[key] = row["contacts"] if row is not None and row["answered"] else None
            valid = all(sc.has_list(v) for v in lists.values())
            d_b = sc.site_reaction(lists["brk"], lists["wt"], p.pos_brk, WINDOW, True) if valid else np.nan
            d_t = sc.site_reaction(lists["tol"], lists["wt"], p.pos_tol, WINDOW, True) if valid else np.nan
            recs.append({"model": m, "pair_id": p.pair_id, "unit": p.unit_corrected, "valid": valid, "d_broken": d_b,
                         "d_tolerated": d_t, "stat": sc.pair_reaction(d_b, d_t) if valid else np.nan})
        t = pd.DataFrame(recs)
        pair_rows.append(t)
        ok = t[t["valid"]]
        summ = stats.summary_row(ok["stat"].to_numpy(), ok["unit"].to_numpy())
        per_unit, _ = stats.unit_means(ok["stat"].to_numpy(), ok["unit"].to_numpy())
        sf = stats.sign_flip_test(per_unit, n_mc=SIGN_FLIP_MC, seed=0)
        rows.append({"sc": "SC4", "model": m, "n_pairs_total": len(t), "n_pairs_dropped": int((~t["valid"]).sum()),
                     "n_pairs": summ["n_pairs"], "n_units": summ["n_units"], "mean_unit_weighted": summ["mean"],
                     "mean_pairs": float(ok["stat"].mean()), "ci_low": summ["ci_low"], "ci_high": summ["ci_high"],
                     "d_broken_mean": float(ok["d_broken"].mean()), "d_tolerated_mean": float(ok["d_tolerated"].mean()),
                     "p": sf.p, "p_method": sf.method})
        # descriptive: structure of the variant answers against the wild-type reference
        for metric, fn in (("q3", q3_value), ("p_l5", p_l5)):
            vals = {}
            for kind, col in (("broken", "id_brk"), ("tolerated", "id_tol")):
                vals[kind] = np.array([fn(a.get(getattr(p, col)), ref[p.domain]) for p in pairs.itertuples()])
                good = np.isfinite(vals[kind])
                s = stats.summary_row(vals[kind][good], units[good])
                vrows.append({"model": m, "metric": metric, "group": kind, "n_answers": int(good.sum()), "n_units": s["n_units"],
                              "mean": s["mean"], "ci_low": s["ci_low"], "ci_high": s["ci_high"]})
            both = np.isfinite(vals["broken"]) & np.isfinite(vals["tolerated"])
            sub = pairs[both]
            d = stats.paired_difference(vals["broken"][both], vals["tolerated"][both], units[both],
                                        ids_a=sub["pair_id"].to_numpy(), ids_b=sub["pair_id"].to_numpy())
            vrows.append({"model": m, "metric": metric, "group": "broken_minus_tolerated", "n_answers": int(both.sum()),
                          "n_units": d.n_units, "mean": d.diff, "ci_low": d.ci_low, "ci_high": d.ci_high, "p_descriptive": d.p})
    sc4 = pd.DataFrame(rows)
    sc4["p_holm"] = stats.holm(sc4["p"].to_numpy())
    sc4.to_csv(out / "sc_4_site_reaction.csv", index=False)
    pd.concat(pair_rows).to_csv(out / "sc_4_pair_values.csv", index=False)
    sc4b = pd.DataFrame(vrows)
    sc4b.to_csv(out / "sc_4_variant_structure.csv", index=False)
    print("\nSC4 site reaction d(broken) - d(tolerated), window 2, weighted (negative = fewer contacts stated around the broken site)")
    print(sc4.round(4).to_string(index=False))
    print("\nSC4 descriptive: Q3 and P@L/5 of the variant answers against the AlphaFold wild type")
    print(sc4b.round(4).to_string(index=False))

    # ----------------------------------------------------------------------------------------------- SC5
    rows = []

    def sc5(source: str, model: str, answers: dict[str, dict], sub: pd.DataFrame) -> None:
        sub_units = sub["unit_corrected"].to_numpy()
        doms = sorted(sub["domain"].unique())
        wts = [answers.get(wt_item[d]) for d in doms]
        n_ans = sum(w is not None and w["answered"] for w in wts)
        n_valid = sum(w is not None and w["answered"] and sc.has_list(w["contacts"]) for w in wts)
        lens = [len(w["contacts"]) for w in wts if w is not None and w["answered"]]
        s, miss = contact_rule_scores(sub, answers, WINDOW, True)
        rows.append({"sc": "SC5", "source": source, "model": model, "n_domains": len(doms), "n_wt_answered": n_ans,
                     "n_wt_valid_list": n_valid, "valid_list_rate": n_valid / len(doms), "n_domains_no_valid_list": len(doms) - n_valid,
                     "list_length_median": float(np.median(lens)) if lens else np.nan,
                     **accuracy(s, sub_units, miss, test=False)})

    for m in models:
        sc5("armL_effort_low_r1", m, arm_l[m], pairs)
    r_domains = {d for m in arm_r for d in wt_item if wt_item[d] in arm_r[m]}
    sub_r = pairs[pairs["domain"].isin(r_domains)].reset_index(drop=True)
    for m in sorted(arm_r):
        sc5("armR_r2", m, arm_r[m], sub_r)
    for path in sorted((runs / "open_v1").glob("*_V.jsonl")):
        t, answers = load_open_v(path, lengths)
        sc5("open_v1", t, answers, pairs)
    sc5_df = pd.DataFrame(rows)
    sc5_df.to_csv(out / "sc_5_descriptive.csv", index=False)
    print(f"\nSC5 descriptive (arm R: {len(r_domains)} domains, {len(sub_r)} pairs)")
    print(sc5_df[["source", "model", "n_domains", "n_wt_answered", "n_wt_valid_list", "valid_list_rate", "list_length_median",
                  "n_pairs", "n_units", "n_missing_pairs", "tie_rate", "accuracy", "ci_low", "ci_high"]].round(4).to_string(index=False))

    # per wild-type list summary, every source (one row per answer set and domain)
    wl = []
    for source, arm in ((ARM_M, arm_m), (ARM_L, arm_l), (ARM_R, arm_r)):
        for m, a in arm.items():
            for d, item in wt_item.items():
                if item in a:
                    row = a[item]
                    wl.append({"source": source, "model": m, "domain": d, "answered": row["answered"],
                               "n_valid_contacts": len(row["contacts"]), "ss_ok": row["ss_ok"]})
    pd.DataFrame(wl).to_csv(out / "sc_wt_lists.csv", index=False)
    print(f"\nwrote {len(list(out.glob('*.csv')))} csv files to {out}  {datetime.now():%F %T}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="a NEW folder for the tables")
    ap.add_argument("--runs", default=os.environ.get("FOLDRECALL_RUNS", ""))
    ap.add_argument("--data", default=os.environ.get("FOLDRECALL_DATA", ""))
    ap.add_argument("--results", default="", help="folder of b2_pairs.csv, strata_provenance.csv and the wild-type structure rows "
                                                  "(default: <runs>/results)")
    args = ap.parse_args(argv)
    if not args.runs or not args.data:
        ap.error("FOLDRECALL_RUNS and FOLDRECALL_DATA (or --runs and --data) are required")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
