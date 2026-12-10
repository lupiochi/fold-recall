"""Prose keys: every number that appears in running text, with its source. Used by both renderers."""

import json as _json

from data import (
    REPO,
    STRATA,
    STRATUM_KEY,
    SUBSETS,
    VAL_ALL_56,
    VAL_LE30,
    armW_diff,
    b2,
    ci,
    f,
    num,
    p2_acc,
    p2_cmask,
    p2_comp_acc,
    p2_comp_chg,
    p2_mask,
    p2_tests,
    p3_tests,
    p4_b,
    p4_cost,
    p4_summary,
    p4_tests,
    pick,
    s4,
    sc1,
    sc3,
    sc4,
)

K = {}  # key -> (string value, source)
ORDER = []


def put(key, val, src):
    K[key] = (val, src)


F4 = "results/tables/p4_final/p4_summary.csv"
FT = "results/tables/p4_final/p4_tests.csv"
FB = "results/tables/p4_final/p4_lmfold_b_vs_llm.csv"

for key, model in (
    ("llm", "P4-LLM"),
    ("r", "P4-LLM-R"),
    ("scr", "P4-SCR-lr1e-4"),
    ("b", "P4-LLM-B"),
    ("esmf", "ESMFold"),
    ("head", "part-3 head S-ESM-T off (pdb+afdb)"),
    ("tmpl", "template-only"),
):
    row = s4("le30", model)
    put(key, num(row["mean"]), f"{F4}: subset 'le30 (primary)', model '{model}', column mean")
    put(key + "_ci", ci(row["ci_low"], row["ci_high"]), f"{F4}: same row, columns ci_low, ci_high")
    put(key + "_lo", num(row["ci_low"]), f"{F4}: same row, column ci_low")
    put(key + "_hi", num(row["ci_high"]), f"{F4}: same row, column ci_high")

t = {r["test"][:2]: r for r in p4_tests if r["subset"] == "le30"}
for k, name in (("P1", "p1"), ("P2", "p2"), ("P3", "p3")):
    r = t[k]
    put(name, num(r["diff"], 3, True), f"{FT}: subset le30, test {k}, column diff")
    put(name + "_ci", ci(r["ci_low"], r["ci_high"]), f"{FT}: subset le30, test {k}, columns ci_low, ci_high")
    put(name + "_lo", num(r["ci_low"]), f"{FT}: subset le30, test {k}, column ci_low")
    put(name + "_hi", num(r["ci_high"]), f"{FT}: subset le30, test {k}, column ci_high")
    put(name + "_a", num(r["mean_a"]), f"{FT}: subset le30, test {k}, column mean_a")
    put(name + "_b", num(r["mean_b"]), f"{FT}: subset le30, test {k}, column mean_b")
put(
    "p1_rel",
    f"{100 * f(t['P1']['diff']) / f(t['P1']['mean_b']):.0f}%",
    f"derived: P1 diff / P1 mean_b ({FT}, le30) = 0.040348 / 0.55848",
)
put(
    "p2_rel",
    f"{100 * f(t['P2']['diff']) / f(t['P2']['mean_b']):.0f}%",
    f"derived: P2 diff / P2 mean_b ({FT}, le30) = 0.085127 / 0.5137",
)
put(
    "p_floor",
    "5e-6",
    f"{FT}: column p, every row (the smallest value 200,000 sign-flips can give; PROTOCOL.md line 1591)",
)

rb = pick(p4_b, subset="le30 (primary)")
put("bvl", num(rb["diff"], 3, True), f"{FB}: row le30 (primary), column diff")
put("bvl_ci", ci(rb["ci_low"], rb["ci_high"], 3, True), f"{FB}: row le30 (primary), columns ci_low, ci_high")
put("bvl_p", num(rb["p"], 2), f"{FB}: row le30 (primary), column p")

for sub, nm in (("le30", "le30"), ("strict", "str"), ("all", "all")):
    r = s4(sub, "P4-LLM")
    put(f"n_{nm}_chains", f"{int(r['n_pairs']):,}", f"{F4}: subset {SUBSETS[sub]}, column n_pairs (chains)")
    put(f"n_{nm}_units", f"{int(r['n_units']):,}", f"{F4}: subset {SUBSETS[sub]}, column n_units")

rr = pick(p4_summary, subset="le30 (primary)", model="P4-LLM minus ESMFold (reported, not tested)")
put(
    "gap_esmf",
    num(rr["mean"], 3),
    f"{F4}: subset le30, model 'P4-LLM minus ESMFold (reported, not tested)', column mean",
)
put("gap_esmf_ci", ci(rr["ci_low"], rr["ci_high"]), f"{F4}: same row, columns ci_low, ci_high")

# validation curve numbers (PROTOCOL.md lines 1556-1559 and 1524, 1563)
gaps = [VAL_LE30["P4-LLM"][i] - VAL_LE30["P4-LLM-R"][i] for i in range(6)]
for i, g in enumerate(gaps, 1):
    put(
        f"vg{i}",
        f"{g:.3f}",
        f"derived: PROTOCOL.md line 1556 minus line 1557, epoch {i} (P4-LLM minus P4-LLM-R, 82 le30 validation chains)",
    )
put(
    "va5",
    f"{VAL_ALL_56['P4-LLM'][0] - VAL_ALL_56['P4-LLM-R'][0]:.3f}",
    "derived: PROTOCOL.md line 1524, 0.7205 minus 0.6801 (all 310 validation chains, epoch 5)",
)
put(
    "va6",
    f"{VAL_ALL_56['P4-LLM'][1] - VAL_ALL_56['P4-LLM-R'][1]:.3f}",
    "derived: PROTOCOL.md line 1563, 0.7323 minus 0.6940 (all 310 validation chains, epoch 6)",
)
put(
    "va1_rounded",
    "0.25",
    "PROTOCOL.md line 1624, limit (5): 'shrank from 0.25 (epoch 1) to 0.04 (epoch 6)' (rounded in the protocol; the per-epoch all-validation values are not in the repository)",
)

# strata
SID = {"novel": "novel", "<30%": "lt30", "30-50%": "s3050", "50-90%": "s5090", ">=90%": "ge90"}
for s in STRATA:
    r = pick(p4_summary, subset=STRATUM_KEY[s], model="P4-LLM")
    put(f"st_{SID[s]}_chains", f"{int(r['n_pairs']):,}", f"{F4}: subset '{STRATUM_KEY[s]}', column n_pairs")
    put(f"st_{SID[s]}_units", f"{int(r['n_units']):,}", f"{F4}: subset '{STRATUM_KEY[s]}', column n_units")
for mdl, nm in (("template-only", "tmpl"), ("ESMFold", "esmf")):
    for s in ("novel", "<30%", ">=90%"):
        r = pick(p4_summary, subset=STRATUM_KEY[s], model=mdl)
        put(f"{nm}_{SID[s]}", num(r["mean"]), f"{F4}: subset '{STRATUM_KEY[s]}', model '{mdl}', column mean")
put(
    "share_ge90",
    "70.6%",
    "PROTOCOL.md line 1444 (Amendment 6b): 1,534 of 2,173 test chains (70.6%) have a training relative at 90% identity or more",
)

# cost
for arm, nm in (("P4-LLM", "llm"), ("P4-SCR", "scr")):
    r = pick(p4_cost, arm=arm)
    put(
        f"mem_{nm}",
        f"{f(r['peak_gpu_bytes']) / 1e9:.1f}",
        f"results/tables/p4_final/p4_cost.csv: arm {arm}, column peak_gpu_bytes / 1e9 (derived)",
    )


# ---------------------------------------------------------------- part 1 and arm W
def b2r(label):
    return pick([r for r in b2 if r["section"] == "accuracy"], method=label)


FB2 = "results/tables/b2_accuracy.csv"
for key, label in (
    ("esm2", "esm2_pll"),
    ("esmfp", "esmfold_plddt"),
    ("burial", "burial_rule"),
    ("wthyd", "wt_hydrophobic"),
):
    r = b2r(label)
    put(key, num(r["mean"]), f"{FB2}: section accuracy, method {label}, column mean (96 corrected units)")
    put(key + "_ci", ci(r["ci_low"], r["ci_high"]), f"{FB2}: same row, columns ci_low, ci_high")

claude_vals = [f(b2r(m)["mean"]) for m in ("fable_M", "fable_L", "opus_M", "opus_L", "sonnet_M", "sonnet_L")]
put(
    "cl_lo",
    num(min(claude_vals), 2),
    f"{FB2}: minimum of the mean column over methods fable_M, fable_L, opus_M, opus_L, sonnet_M, sonnet_L",
)
put("cl_hi", num(max(claude_vals), 2), f"{FB2}: maximum of the same six rows")
FW = "results/tables/armW_low_differences.csv"
wd = {
    m: pick(armW_diff, model=m, units="corrected", reference="arm_L_same_model")
    for m in ("claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5")
}
put(
    "w_lo",
    num(min(f(r["acc_W"]) for r in wd.values())),
    f"{FW}: units corrected, reference arm_L_same_model, minimum of acc_W over the three models",
)
put("w_hi", num(max(f(r["acc_W"]) for r in wd.values())), f"{FW}: same rows, maximum of acc_W")
put("wd_lo", num(min(f(r["diff"]) for r in wd.values()), 2, True), f"{FW}: same rows, minimum of diff")
put("wd_hi", num(max(f(r["diff"]) for r in wd.values()), 2, True), f"{FW}: same rows, maximum of diff")
put(
    "esm2_llr",
    num(
        pick(armW_diff, model="claude-fable-5-2", units="corrected", reference="esm2_llr_wt")["acc_reference"]
    ),
    f"{FW}: model claude-fable-5-2, units corrected, reference esm2_llr_wt, column acc_reference",
)

# ---------------------------------------------------------------- part 2
FP = "results/tables/p2_arm_f_accuracy.csv"
for key, mdl in (("f_base", "ol7b"), ("f1", "F1"), ("f0", "F0"), ("f3", "F3")):
    r = pick(p2_acc, model=mdl, units="corrected", subset="all")
    put(key, num(r["mean"]), f"{FP}: model {mdl}, units corrected, subset all, column mean")
    put(key + "_ci", ci(r["ci_low"], r["ci_high"]), f"{FP}: same row, columns ci_low, ci_high")
t1 = pick(p2_tests, comparison="T1", units="corrected")
t2 = pick(p2_tests, comparison="T2", units="corrected")
FPT = "results/tables/p2_arm_f_tests.csv"
put("f_t1", num(t1["diff"], 3, True), f"{FPT}: comparison T1, units corrected, column diff")
put("f_t1_ci", ci(t1["ci_low"], t1["ci_high"], 3), f"{FPT}: same row, columns ci_low, ci_high")
put("f_t2", num(t2["diff"], 3, True), f"{FPT}: comparison T2, units corrected, column diff")
put("f_t2_ci", ci(t2["ci_low"], t2["ci_high"], 3), f"{FPT}: same row, columns ci_low, ci_high")
x1 = pick(p2_tests, comparison="X1", units="corrected")
put(
    "f_hyd",
    num(x1["acc_b"]),
    f"{FPT}: comparison X1, units corrected, column acc_b (variant hydropathy-sum rule)",
)
put(
    "f_hyd_diff",
    num(x1["diff"], 3, True),
    f"{FPT}: comparison X1, units corrected, column diff (F1 minus rule)",
)
put("f_hyd_diff_ci", ci(x1["ci_low"], x1["ci_high"], 3, True), f"{FPT}: same row, columns ci_low, ci_high")
mk = pick(p2_mask, model="F1", units="corrected")
put(
    "f_mask",
    num(mk["diff"], 2, True),
    "results/tables/p2_arm_f_masking.csv: model F1, units corrected, column diff",
)
put("f_mask_ci", ci(mk["ci_low"], mk["ci_high"], 2, True), "same row, columns ci_low, ci_high")
put("f_mask_p", num(mk["p"], 2), "same row, column p")
cm = pick(p2_cmask, units="corrected")
put(
    "c_mask",
    num(cm["diff"], 3, True),
    "results/tables/p2_claude_mask_masking.csv: units corrected, column diff",
)
put("c_mask_ci", ci(cm["ci_low"], cm["ci_high"], 3, True), "same row, columns ci_low, ci_high")
put("c_mask_p", num(cm["p"], 2), "same row, column p")
fs = pick(p2_comp_acc, model="F1", on="shuffles (mean of 3)", units="corrected", subset="all")
put(
    "f1_shuf",
    num(fs["mean"]),
    "results/tables/p2_comp_composition_accuracy.csv: model F1, units corrected, subset all, column mean",
)
put("f1_shuf_ci", ci(fs["ci_low"], fs["ci_high"]), "same row, columns ci_low, ci_high")
fc = pick(p2_comp_chg, model="F1", units="corrected")
put(
    "f1_shuf_chg",
    num(fc["diff"], 3, True),
    "results/tables/p2_comp_composition_change.csv: model F1, units corrected, column diff",
)
put("f1_shuf_chg_ci", ci(fc["ci_low"], fc["ci_high"], 3, True), "same row, columns ci_low, ci_high")

# ---------------------------------------------------------------- SC
FS = "results/tables/sc_1_contact_rule.csv"
SCM = ["claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5"]
w2 = {m: pick(sc1, model=m, variant="primary_w2_weighted") for m in SCM}
w0 = {m: pick(sc1, model=m, variant="w0_weighted") for m in SCM}
ref0 = pick(sc1, model="reference", rule="alphafold_contact_map", variant="w0_count")
put(
    "sc_w0_af",
    num(ref0["accuracy"]),
    f"{FS}: model reference, rule alphafold_contact_map, variant w0_count, column accuracy",
)
put(
    "sc_w0_lo",
    num(min(f(r["accuracy"]) for r in w0.values())),
    f"{FS}: variant w0_weighted, minimum accuracy over the three models",
)
put(
    "sc_w0_hi",
    num(max(f(r["accuracy"]) for r in w0.values())),
    f"{FS}: variant w0_weighted, maximum accuracy over the three models",
)
put(
    "sc_w0d_lo",
    num(min(f(r["diff"]) for r in w0.values()), 2, True),
    f"{FS}: variant w0_weighted, minimum of diff",
)
put(
    "sc_w0d_hi",
    num(max(f(r["diff"]) for r in w0.values()), 2, True),
    f"{FS}: variant w0_weighted, maximum of diff",
)
put(
    "sc_w2d_lo",
    num(min(f(r["diff"]) for r in w2.values()), 3, True),
    f"{FS}: variant primary_w2_weighted, minimum of diff",
)
put(
    "sc_w2d_hi",
    num(max(f(r["diff"]) for r in w2.values()), 3, True),
    f"{FS}: variant primary_w2_weighted, maximum of diff",
)
put(
    "sc_holm_lo",
    num(min(f(r["diff_p_holm"]) for r in w2.values()), 2),
    f"{FS}: variant primary_w2_weighted, minimum of diff_p_holm",
)
put(
    "sc_holm_hi",
    num(max(f(r["diff_p_holm"]) for r in w2.values()), 2),
    f"{FS}: variant primary_w2_weighted, maximum of diff_p_holm",
)

# ---------------------------------------------------------------- facts quoted from PROTOCOL.md or counted
PL = "PROTOCOL.md"
facts = {
    "train_chains": ("39,763", f"{PL} line 1414 (6,391 PDB + 33,372 AFDB = 39,763 training chains)"),
    "pdb_train": ("6,391", f"{PL} line 1414"),
    "afdb_train": ("33,372", f"{PL} line 1414"),
    "afdb_big": ("100,551", f"{PL} line 1462 (100,834 chains minus 283 excluded accessions)"),
    "val_chains": ("310", f"{PL} line 1415 (validation: 310 chains, 2024)"),
    "val_le30": ("82", f"{PL} line 1457 (82 validation chains in the le30 subset)"),
    "steps": ("14,916", f"{PL} line 1429 (14,916 steps for 6 epochs, 2,486 per epoch)"),
    "trainable": ("182.0 M", f"{PL} line 1425 (182.0 M trainable parameters)"),
    "rumi_chains": ("1.6 million", f"{PL} line 1461 (RumiFold trains on about 1.6 million assemblies)"),
    "tests_n": (
        "925",
        "counted with a shell command: lines starting 'def test_' over tests/test_*.py (derived; the suite was not run for this page)",
    ),
    "ci_passed": (
        "1,138",
        "GitHub Actions, ci workflow, 10 Dec 2026, run before the public release: tests passed in each test job",
    ),
    "ci_skipped": ("3", "same run: tests skipped in each job (tmtools and MMseqs2 are not installed there)"),
    "tests_files": ("60", "counted: number of tests/test_*.py files (derived)"),
    "ag_direct": ("-0.0252 [-0.0312, -0.0195]", f"{PL} line 1349 (agent minus router, DIRECT)"),
    "ag_reason": ("-0.0185 [-0.0238, -0.0135]", f"{PL} line 1349 (agent minus router, REASON)"),
    "d1_wrong": ("0.565", f"{PL} line 1398 (S-ESM-D with a wrong-content template)"),
    "d1_plain": ("0.218", f"{PL} line 1398 (S-ESM-T with a wrong-content template)"),
    "d1_diff": ("+0.347 [0.328, 0.367]", f"{PL} line 1398 (D1)"),
    "eng_wtrel": ("0.839 [0.781, 0.891]", f"{PL} line 1358 (ESMFold, WT-relative displacement)"),
    "eng_shuf": ("0.498 [0.427, 0.569]", f"{PL} line 1358 (ESMFold, shuffled-residue accuracy)"),
    "open_lo": ("0.402", f"{PL} line 528 (arm O, lowest read-out)"),
    "open_hi": ("0.603", f"{PL} line 528 (arm O, highest read-out, Qwen3-8B Y_chat)"),
    "corpus_found": (
        "16",
        f"{PL} line 396 (16 of the 100 test wild types found at 16 letters in the OLMo 2 pretraining corpus)",
    ),
    "pairs": ("200", "results/tables/b2_accuracy.csv column n_pairs"),
    "units1": ("96", "results/tables/b2_accuracy.csv column n_units (corrected units)"),
    "f_pairs": ("5,212", f"{PL} line 708 (F1 trained on 5,212 pairs)"),
    "corpus_tokens": ("4.58 trillion", f"{PL} line 348 (olmo-mix-1124, 4.58 x 10^12 tokens)"),
    "b_val_gap": ("0.0075", f"{PL} line 1569 (P4-LLM-B 0.5695 against P4-LLM 0.5620 on le30 validation)"),
    "eps_selected": (
        "6",
        f"{PL} lines 1556-1559, column Selected (6 for P4-LLM, P4-LLM-R, P4-SCR; 5 for P4-LLM-B)",
    ),
}
for k, (v, s) in facts.items():
    put(k, v, s)

gs = [
    f(pick(p4_summary, subset=STRATUM_KEY[s], model="P4-LLM")["mean"])
    - f(pick(p4_summary, subset=STRATUM_KEY[s], model="P4-LLM-R")["mean"])
    for s in STRATA
]
put(
    "st_gap_lo",
    f"{min(gs):.3f}",
    f"derived: smallest over strata of (P4-LLM mean minus P4-LLM-R mean), {F4}, subsets 'stratum ...'",
)
put("st_gap_hi", f"{max(gs):.3f}", f"derived: largest over strata of the same difference, {F4}")
put("allp", num(s4("all", "P4-LLM")["mean"]), f"{F4}: subset all, model P4-LLM, column mean")
put(
    "allgap_esmf",
    num(pick(p4_summary, subset="all", model="P4-LLM minus ESMFold (reported, not tested)")["mean"]),
    f"{F4}: subset all, model 'P4-LLM minus ESMFold (reported, not tested)', column mean",
)
put("allesm", num(s4("all", "ESMFold")["mean"]), f"{F4}: subset all, model ESMFold, column mean")
put(
    "tmpl_all", num(s4("all", "template-only")["mean"]), f"{F4}: subset all, model template-only, column mean"
)
for m, nm in zip(SCM, ("f", "o", "s"), strict=True):
    r = pick(sc4, model=m)
    put(
        f"sc4_{nm}",
        num(r["mean_unit_weighted"], 2),
        f"results/tables/sc_4_site_reaction.csv: model {m}, column mean_unit_weighted",
    )
    put(
        f"sc4_{nm}_ci",
        ci(r["ci_low"], r["ci_high"], 2),
        f"results/tables/sc_4_site_reaction.csv: model {m}, columns ci_low, ci_high",
    )
sc3p = [f(r["rho"]) for r in sc3 if r["metric"] == "p_l5"]
put(
    "sc3_lo",
    num(min(sc3p), 2),
    "results/tables/sc_3_link.csv: rows metric p_l5, minimum of rho over the three models",
)
put(
    "sc3_hi",
    num(max(sc3p), 2, True),
    "results/tables/sc_3_link.csv: rows metric p_l5, maximum of rho over the three models",
)
u1 = pick(p3_tests, subset="all", test="U1 system - engine")
put(
    "u1", num(u1["diff"], 3, True), "results/p3/tests.csv: subset all, test 'U1 system - engine', column diff"
)
put("u1_ci", ci(u1["ci_low"], u1["ci_high"], 3), "results/p3/tests.csv: same row, columns ci_low, ci_high")
put(
    "shuf",
    num(t["P3"]["mean_b"]),
    f"{FT}: subset le30, test P3, column mean_b (P4-LLM on the residue-shuffled sequence)",
)

# ---------------------------------------------------------------- project page (site/index.html): chart, tiles, agent trace

_SUBKEY = {"le30": "le30 (primary)", "strict": "strict30", "all": "all"}
_TESTSUB = {"le30": "le30", "strict": "strict30", "all": "all"}
_PG_ARMS = (("llm", "P4-LLM"), ("r", "P4-LLM-R"), ("scr", "P4-SCR-lr1e-4"), ("esmf", "ESMFold"))
for _sub in ("le30", "strict", "all"):
    for _nm, _model in _PG_ARMS:
        _row = pick(p4_summary, subset=_SUBKEY[_sub], model=_model)
        _src = f"{F4}: subset '{_SUBKEY[_sub]}', model '{_model}'"
        put(f"pg_{_sub}_{_nm}", num(_row["mean"]), f"{_src}, column mean")
        put(f"pg_{_sub}_{_nm}_lo", num(_row["ci_low"]), f"{_src}, column ci_low")
        put(f"pg_{_sub}_{_nm}_hi", num(_row["ci_high"]), f"{_src}, column ci_high")
    _tt = {r["test"][:2]: r for r in p4_tests if r["subset"] == _TESTSUB[_sub]}
    _tsrc = f"{FT}: subset {_TESTSUB[_sub]}"
    put(
        f"pg_{_sub}_shuf",
        num(_tt["P3"]["mean_b"]),
        f"{_tsrc}, test P3, column mean_b (P4-LLM on the residue-shuffled sequence; the table has no interval for this mean)",
    )
    put(f"pg_{_sub}_p1", num(_tt["P1"]["diff"], 3, True), f"{_tsrc}, test P1, column diff")
    put(
        f"pg_{_sub}_p1_rel",
        f"{100 * f(_tt['P1']['diff']) / f(_tt['P1']['mean_b']):.0f}%",
        f"derived: P1 diff / P1 mean_b ({FT}, subset {_TESTSUB[_sub]})",
    )
    put(f"pg_{_sub}_p2", num(_tt["P2"]["diff"], 3, True), f"{_tsrc}, test P2, column diff")
    put(f"pg_{_sub}_p3", num(_tt["P3"]["diff"], 3, True), f"{_tsrc}, test P3, column diff")
    put(
        f"pg_{_sub}_p3_ci",
        ci(_tt["P3"]["ci_low"], _tt["P3"]["ci_high"]),
        f"{_tsrc}, test P3, columns ci_low, ci_high (paired difference real minus shuffled)",
    )

# the recorded agent episode shown on the page (site/data.js, pair.broken; recorded from demo/tool_cache_demo.json)
_dj = _json.loads(
    (REPO / "site" / "data.js").read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";")
)
_EP = _dj["pair"]["broken"]
_TOL = _dj["pair"]["tolerated"]
_DJ = "site/data.js (recorded episode demo/episode_broken.json)"
put("ag_len", str(len(_EP["sequence"])), f"{_DJ}: pair.broken.sequence, length")
put("ag_mut", _EP["mutation"], f"{_DJ}: pair.broken.mutation")
put("ag_t1", f"{_EP['tokens_turn1']:,}", f"{_DJ}: pair.broken.tokens_turn1")
put("ag_t2", f"{_EP['tokens_turn2']:,}", f"{_DJ}: pair.broken.tokens_turn2")
put("ag_cost", f"${_EP['cost_usd']:.3f}", f"{_DJ}: pair.broken.cost_usd")
put("ag_pfold", f"{_EP['p_fold']:.2f}", f"{_DJ}: pair.broken.p_fold")
put(
    "ag_pfold_tol",
    f"{_TOL['p_fold']:.2f}",
    f"{_DJ.replace('broken', 'tolerated')}: pair.tolerated.p_fold (variant {_TOL['mutation']}, same domain)",
)
put("ag_dg", num(_EP["dg"], 2), f"{_DJ}: pair.broken.dg (kcal/mol)")
put("ag_dg_wt", num(_EP["dg_wild_type"], 2, True), f"{_DJ}: pair.broken.dg_wild_type (kcal/mol)")
put("ag_turns_max", "6", "src/foldrecall/agent.py, class Limits: max_turns default 6 (model calls per item)")
put("ag_cap", "$1.00", "demo/run_demo.py line 69: Limits(per_item_cap_usd=1.0)")
