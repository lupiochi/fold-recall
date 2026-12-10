"""Figures and tables (each with an HTML and a TeX form) built from the repository tables."""

import keys
from data import (
    COL,
    MARK,
    SHORT,
    STRATA,
    STRATUM_KEY,
    VAL_ALL_56,
    VAL_LE30,
    armW_acc,
    armW_diff,
    ci,
    f,
    num,
    p2_acc,
    p3_tests,
    p4_b,
    p4_summary,
    p4_tests,
    pick,
    s4,
)
from figs import (
    dot_ci_svg,
    dot_ci_tex,
    line_chart_svg,
    line_chart_tex,
)
from keys import b2r

N = {}  # block id -> description of where its numbers come from (for NUMBERS.md)
BLOCKS = {}


def table(id_, caption, header, rows, align, note="", wide=False, src="", colw=None):
    BLOCKS[id_] = dict(
        kind="table",
        id=id_,
        caption=caption,
        header=header,
        rows=rows,
        align=align,
        note=note,
        wide=wide,
        colw=colw,
    )
    N[id_] = src


def figure(id_, caption, svg, tex, tab, src, alt):
    BLOCKS[id_] = dict(kind="figure", id=id_, caption=caption, svg=svg, tex=tex, tab=tab, alt=alt)
    N[id_] = src


def pm(r, d=3):
    return f"{num(r['mean'], d)} {ci(r['ci_low'], r['ci_high'], d)}"


# ------------------------------------------------------------------------------------------ arms (static)
table(
    "arms",
    "The four arms of part 4 and the controls beside them. All arms read only the sequence, through the same frozen ESM-2 vectors, and train on the same recipe except where the last column says otherwise.",
    ["Arm", "Trunk", "What it tests", "Differs from P4-LLM in"],
    [
        ["P4-LLM", "OLMo-2-1124-7B, pretrained, LoRA r64", "the reference", "nothing"],
        [
            "P4-LLM-R",
            "the same network, base weights randomly initialised from the seed",
            "does text pretraining help",
            "initial weights only",
        ],
        [
            "P4-SCR",
            "12-layer transformer, width 1024, trained from scratch on the same vectors",
            "does an LLM trunk beat any trunk",
            "trunk; learning rate chosen on validation from 1e-4, 3e-4, 1e-3 (1e-4 won)",
        ],
        [
            "P4-LLM-B",
            "as P4-LLM",
            "does a larger pool help at equal compute",
            "6,391 PDB chains plus 100,551 AFDB chains instead of 33,372; same 14,916 steps",
        ],
        [
            "P4-LLM, shuffled input",
            "as P4-LLM",
            "does the model read residue order",
            "residues shuffled at prediction time only",
        ],
    ],
    "lllp",
    wide=True,
    colw=[None, "4.1cm", "3.3cm", "4.9cm"],
    src="PROTOCOL.md lines 1412-1416 (Amendment 6: arms, 39,763 training chains, recipe), 1461-1467 (Amendment 6a: pool of 100,551 AFDB chains, 14,916 steps), 1556-1563 (rate 1e-4 chosen)",
)

# ------------------------------------------------------------------------------------------ test means
rows = []
hdr = ["Subset (chains / units)", "P4-LLM", "P4-LLM-R", "P4-SCR", "P4-LLM-B", "ESM-2 head, no LLM", "ESMFold"]
for sub in ("le30", "strict", "all"):
    r0 = s4(sub, "P4-LLM")
    cells = [
        f"{'le30 (primary)' if sub == 'le30' else 'strict 30%' if sub == 'strict' else 'all test chains'} ({int(r0['n_pairs']):,} / {int(r0['n_units'])})"
    ]
    for m in (
        "P4-LLM",
        "P4-LLM-R",
        "P4-SCR-lr1e-4",
        "P4-LLM-B",
        "part-3 head S-ESM-T off (pdb+afdb)",
        "ESMFold",
    ):
        cells.append(pm(s4(sub, m)))
    rows.append(cells)
table(
    "test_means",
    "Full-length TM-score on the test chains: unit-weighted mean and 95% bootstrap interval over 30%-identity units. One seed per arm; the intervals are over test units, not over training runs.",
    hdr,
    rows,
    "lrrrrrr",
    wide=True,
    note="le30: no detectable training relative above 30% identity by the part-3 rule; strict 30%: no hit of 30 or more aligned residues at 30% identity or more against the PDB training chains or any leakage-filtered AFDB candidate, counted only if every chain of the unit passes.",
    src="results/tables/p4_final/p4_summary.csv: rows subset in {le30 (primary), strict30, all}, model in {P4-LLM, P4-LLM-R, P4-SCR-lr1e-4, P4-LLM-B, part-3 head S-ESM-T off (pdb+afdb), ESMFold}; columns mean, ci_low, ci_high; chain and unit counts from n_pairs, n_units",
)

# ------------------------------------------------------------------------------------------ tests
rows = []
for sub in ("le30", "strict30"):
    for r in [x for x in p4_tests if x["subset"] == ("le30" if sub == "le30" else "strict30")]:
        nm = {
            "P1": "P1  pretrained minus random init",
            "P2": "P2  pretrained minus from-scratch trunk",
            "P3": "P3  real minus shuffled sequence",
        }[r["test"][:2]]
        rel = 100 * f(r["diff"]) / f(r["mean_b"])
        rows.append(
            [
                ("le30" if sub == "le30" else "strict 30%"),
                nm,
                num(r["mean_a"]),
                num(r["mean_b"]),
                num(r["diff"], 3, True),
                f"{rel:.0f}%",
                ci(r["ci_low"], r["ci_high"]),
            ]
        )
rb = pick(p4_b, subset="le30 (primary)")
rows.append(
    [
        "le30",
        "6a  P4-LLM-B minus P4-LLM (one planned test)",
        num(rb["mean_a"]),
        num(rb["mean_b"]),
        num(rb["diff"], 3, True),
        f"{100 * f(rb['diff']) / f(rb['mean_b']):.1f}%",
        ci(rb["ci_low"], rb["ci_high"], 3, True),
    ]
)
table(
    "tests",
    "The registered tests of part 4. Unit means, bootstrap interval over units; two-sided sign-flip over units. Every p of P1 to P3 sits at the floor of 200,000 sign-flips (p at most 5e-6, Holm at most 1.5e-5). The last row is a separate test of one, p = 0.28: not decided.",
    ["Subset", "Test", "a", "b", "a minus b", "relative to b", "95% interval"],
    rows,
    "llrrrrr",
    wide=True,
    src="results/tables/p4_final/p4_tests.csv: all rows with subset le30 and strict30 (columns mean_a, mean_b, diff, ci_low, ci_high); relative size = diff / mean_b (derived); last row results/tables/p4_final/p4_lmfold_b_vs_llm.csv row 'le30 (primary)'",
)

# ------------------------------------------------------------------------------------------ short report: main table and paired differences
_main_rows = []
for _lab, _m in (
    ("P4-LLM (pretrained OLMo-2 7B, LoRA)", "P4-LLM"),
    ("P4-LLM-R (same network, random initial weights)", "P4-LLM-R"),
    ("P4-SCR (12-layer trunk from scratch)", "P4-SCR-lr1e-4"),
    ("P4-LLM-B (3x larger AFDB pool)", "P4-LLM-B"),
    ("ESM-2 head, no LLM (reference, descriptive)", "part-3 head S-ESM-T off (pdb+afdb)"),
    ("ESMFold (reference)", "ESMFold"),
):
    _r = s4("le30", _m)
    _main_rows.append([_lab, num(_r["mean"]), ci(_r["ci_low"], _r["ci_high"])])
table(
    "main",
    "Full-length TM-score on the le30 test chains (339 chains, 170 units): unit-weighted mean and 95% bootstrap interval over units. One seed per arm; the intervals are over test units, not over training runs. The two references are not arms of the controlled comparison; the ESM-2 head has a different training recipe.",
    ["Model", "TM-score", "95% interval"],
    _main_rows,
    "lrr",
    src="results/tables/p4_final/p4_summary.csv, subset 'le30 (primary)', models P4-LLM, P4-LLM-R, P4-SCR-lr1e-4, P4-LLM-B, part-3 head S-ESM-T off (pdb+afdb), ESMFold; columns mean, ci_low, ci_high",
)

_pair_rows = []
for r in [x for x in p4_tests if x["subset"] == "le30"]:
    nm = {
        "P1": "Pretrained minus random initial weights",
        "P2": "Pretrained minus from-scratch trunk",
        "P3": "Real minus shuffled residues",
    }[r["test"][:2]]
    _pair_rows.append(
        [
            nm,
            num(r["mean_a"]),
            num(r["mean_b"]),
            num(r["diff"], 3, True),
            f"{100 * f(r['diff']) / f(r['mean_b']):.0f}%",
            ci(r["ci_low"], r["ci_high"]),
        ]
    )
table(
    "pairs",
    "The three registered paired differences on le30. Bootstrap interval over units; the sign-flip p of each sits at the floor of 200,000 draws (at most 5e-6). Relative size is the difference divided by the second mean.",
    ["Difference (a minus b)", "a", "b", "a minus b", "relative to b", "95% interval"],
    _pair_rows,
    "lrrrrr",
    src="results/tables/p4_final/p4_tests.csv: rows with subset le30 (columns mean_a, mean_b, diff, ci_low, ci_high); relative size = diff / mean_b (derived)",
)

# ------------------------------------------------------------------------------------------ strata
rows = []
for s in STRATA:
    r0 = pick(p4_summary, subset=STRATUM_KEY[s], model="P4-LLM")
    cells = [f"{s} ({int(r0['n_pairs']):,} / {int(r0['n_units'])})"]
    for m in ("P4-LLM", "P4-LLM-R", "P4-SCR-lr1e-4", "ESMFold", "template-only"):
        r = pick(p4_summary, subset=STRATUM_KEY[s], model=m)
        cells.append(num(r["mean"]))
    rows.append(cells)
rowsi = []
for s in STRATA:
    cells = [s]
    for m in ("P4-LLM", "P4-LLM-R", "P4-SCR-lr1e-4", "ESMFold", "template-only"):
        r = pick(p4_summary, subset=STRATUM_KEY[s], model=m)
        cells.append(ci(r["ci_low"], r["ci_high"]))
    rowsi.append(cells)

# ------------------------------------------------------------------------------------------ FIGURES
# fig 1: validation curves
xs = ["1", "2", "3", "4", "5", "6"]
ser = []
for a in ("P4-LLM", "P4-LLM-B", "P4-LLM-R", "P4-SCR-lr1e-4"):
    ser.append(dict(name=SHORT[a], color=COL[a], marker=MARK[a], values=VAL_LE30[a]))
svg1 = line_chart_svg(
    "Validation TM-score per epoch",
    "Mean full-length TM-score on 82 validation chains with no detectable training relative above 30% identity, per epoch, for four arms. All arms rise; P4-LLM and P4-LLM-B stay above P4-LLM-R and P4-SCR at every epoch, and the gap to P4-LLM-R narrows.",
    xs,
    ser,
    (0.15, 0.62),
    [0.2, 0.3, 0.4, 0.5, 0.6],
    "mean TM-score (82 validation chains)",
    ydec=1,
    height=340,
    xtitle="epoch",
)
tex1 = line_chart_tex(
    xs,
    ser,
    (0.15, 0.62),
    [0.2, 0.3, 0.4, 0.5, 0.6],
    "mean TM-score (82 validation chains)",
    ydec=1,
    height="4.8cm",
)
tab1 = dict(
    header=["Epoch"] + [SHORT[a] for a in ("P4-LLM", "P4-LLM-B", "P4-LLM-R", "P4-SCR-lr1e-4")],
    rows=[
        [str(i + 1)] + [f"{VAL_LE30[a][i]:.4f}" for a in ("P4-LLM", "P4-LLM-B", "P4-LLM-R", "P4-SCR-lr1e-4")]
        for i in range(6)
    ],
    align="rrrrr",
)
figure(
    "curves",
    "Validation learning curves. Mean full-length TM-score on the 82 validation chains with no detectable training relative above 30% identity (chain means), one seed per arm. P4-LLM and P4-LLM-B stay close together.",
    svg1,
    tex1,
    tab1,
    "PROTOCOL.md lines 1556-1559 (epoch-selection table, validation le30, chain means, epochs 1 to 6)",
    "line chart of validation TM-score per epoch",
)

# fig 2: gap
gap = [VAL_LE30["P4-LLM"][i] - VAL_LE30["P4-LLM-R"][i] for i in range(6)]
ser2 = [
    dict(
        name="P4-LLM minus P4-LLM-R",
        color="#333333",
        marker="circle",
        values=gap,
        point_labels=True,
        label_last=False,
        plabel_dec=3,
    )
]
svg2 = line_chart_svg(
    "Pretrained minus random-initialised, validation",
    "Difference in mean validation TM-score between P4-LLM and P4-LLM-R per epoch, falling from 0.187 at epoch 1 to 0.034 at epoch 6.",
    xs,
    ser2,
    (0.0, 0.22),
    [0.0, 0.05, 0.10, 0.15, 0.20],
    "TM-score difference",
    ydec=2,
    height=300,
    right=30,
    xtitle="epoch",
)
tex2 = line_chart_tex(
    xs, ser2, (0.0, 0.22), [0.0, 0.05, 0.10, 0.15, 0.20], "TM-score difference", ydec=2, height="5.2cm"
)
tab2 = dict(
    header=["Epoch", "le30, 82 chains", "all 310 chains"],
    rows=[
        [
            str(i + 1),
            f"{gap[i]:.3f}",
            (
                f"{VAL_ALL_56['P4-LLM'][0] - VAL_ALL_56['P4-LLM-R'][0]:.3f}"
                if i == 4
                else f"{VAL_ALL_56['P4-LLM'][1] - VAL_ALL_56['P4-LLM-R'][1]:.3f}"
                if i == 5
                else ("about 0.25 (rounded in the protocol)" if i == 0 else "not recorded here")
            ),
        ]
        for i in range(6)
    ],
    align="rrl",
)
figure(
    "gap",
    "The pretrained model's lead over the random-initialised one on validation, per epoch. Differences of the validation means of the two arms. The protocol also states the lead on all 310 validation chains: about 0.25 at epoch 1 and 0.04 at epoch 6; only epochs 5 and 6 are recorded to four decimals.",
    svg2,
    tex2,
    tab2,
    "derived: PROTOCOL.md line 1556 minus line 1557 per epoch; all-310 column from PROTOCOL.md lines 1524, 1563 and 1624",
    "line chart of the lead per epoch",
)

# fig 3: test by arm with CI
rows3 = []
for a in ("P4-LLM", "P4-LLM-B", "P4-LLM-R", "P4-SCR-lr1e-4"):
    r = s4("le30", a)
    rows3.append(
        dict(
            label=SHORT[a],
            mean=f(r["mean"]),
            lo=f(r["ci_low"]),
            hi=f(r["ci_high"]),
            color=COL[a],
            marker=MARK[a],
        )
    )
esm = s4("le30", "ESMFold")
hd = s4("le30", "part-3 head S-ESM-T off (pdb+afdb)")
refs3 = [
    dict(x=f(esm["mean"]), label=f"ESMFold {num(esm['mean'])}", dash="5 4", anchor="middle"),
    dict(x=f(hd["mean"]), label=f"ESM-2 head, no LLM {num(hd['mean'])}", dash="2 3", anchor="middle"),
]
svg3, _ = dot_ci_svg(
    "Test TM-score by arm",
    "Mean full-length TM-score with 95% intervals on the 170 le30 test units for four arms, with ESMFold and the ESM-2 head as reference lines. The four arms lie between 0.51 and 0.60; ESMFold is at 0.85.",
    rows3,
    (0.40, 0.90),
    [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "full-length TM-score, le30 test units",
    refs=refs3,
    left=110,
)
tex3 = dot_ci_tex(
    rows3, (0.40, 0.90), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "full-length TM-score, le30 test units", refs=refs3
)
tab3 = dict(
    header=["Arm or reference", "Mean", "95% interval"],
    rows=[[r["label"], num(r["mean"]), ci(r["lo"], r["hi"])] for r in rows3]
    + [
        ["ESM-2 head, no LLM (part 3, descriptive)", num(hd["mean"]), ci(hd["ci_low"], hd["ci_high"])],
        ["ESMFold (reference)", num(esm["mean"]), ci(esm["ci_low"], esm["ci_high"])],
    ],
    align="lrr",
)
figure(
    "test",
    "Test TM-score on the le30 subset (339 chains, 170 units): mean and 95% interval over units, one seed per arm. Vertical lines mark two references that are not arms of the controlled comparison.",
    svg3,
    tex3,
    tab3,
    "results/tables/p4_final/p4_summary.csv, subset 'le30 (primary)', models P4-LLM, P4-LLM-B, P4-LLM-R, P4-SCR-lr1e-4, ESMFold, 'part-3 head S-ESM-T off (pdb+afdb)'; columns mean, ci_low, ci_high",
    "dot chart of test TM-score with intervals",
)

# fig 4: strata
xl4 = ["novel", "<30%", "30-50%", "50-90%", ">=90%"]
xs4 = [f"{int(pick(p4_summary, subset=STRATUM_KEY[s], model='P4-LLM')['n_units'])} units" for s in STRATA]
ser4 = []
for a in ("P4-LLM", "P4-LLM-R", "P4-SCR-lr1e-4"):
    ser4.append(
        dict(
            name=SHORT[a],
            color=COL[a],
            marker=MARK[a],
            values=[f(pick(p4_summary, subset=STRATUM_KEY[s], model=a)["mean"]) for s in STRATA],
        )
    )
ser4.append(
    dict(
        name="ESMFold",
        color="#444444",
        marker=None,
        dash="6 4",
        values=[f(pick(p4_summary, subset=STRATUM_KEY[s], model="ESMFold")["mean"]) for s in STRATA],
    )
)
ser4.append(
    dict(
        name="template-only copy",
        color="#888888",
        marker=None,
        dash="2 3",
        values=[f(pick(p4_summary, subset=STRATUM_KEY[s], model="template-only")["mean"]) for s in STRATA],
    )
)
svg4 = line_chart_svg(
    "TM-score by relatedness stratum",
    "Mean test TM-score per relatedness stratum, from chains with no detectable training relative to chains with a relative at 90% identity or more, for three arms, ESMFold and a template-only copy baseline. The gap between P4-LLM and P4-LLM-R is small in every stratum; ESMFold is above all arms; the copy baseline is zero with no relative and highest at 90% or more.",
    xl4,
    ser4,
    (0.0, 1.0),
    [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "mean TM-score",
    ydec=1,
    height=380,
    right=130,
    xsub=xs4,
    xtitle="best training relative, by identity (chains with no hit are 'novel')",
)
tex4 = line_chart_tex(
    xl4, ser4, (0.0, 1.0), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], "mean TM-score", ydec=1, height="5.4cm"
)
tab4 = dict(
    header=["Stratum (chains / units)", "P4-LLM", "P4-LLM-R", "P4-SCR", "ESMFold", "template-only"],
    rows=[[r[0]] + [f"{r[k]} {rowsi[i][k]}" for k in range(1, 6)] for i, r in enumerate(rows)],
    align="lrrrrr",
    wide=True,
)
figure(
    "strata",
    "Test TM-score by relatedness to the training set (best hit, E at most 1e-3). Strata are defined per chain, so the two lowest strata hold 257 + 90 = 347 chains while the le30 subset, defined per unit, holds 339. Unit means; intervals are in the table.",
    svg4,
    tex4,
    tab4,
    "results/tables/p4_final/p4_summary.csv: subsets 'stratum novel', 'stratum <30%', 'stratum 30-50%', 'stratum 50-90%', 'stratum >=90%', models P4-LLM, P4-LLM-R, P4-SCR-lr1e-4, ESMFold, template-only; columns mean, ci_low, ci_high, n_pairs, n_units",
    "line chart of test TM-score by stratum",
)

# ------------------------------------------------------------------------------------------ part 1 figure + table
cl_models = [
    ("Fable 5.2", "claude-fable-5-2", "fable_L"),
    ("Opus 5.5", "claude-opus-5-5", "opus_L"),
    ("Sonnet 5.5", "claude-sonnet-5-5", "sonnet_L"),
]
rows5 = []
for nm, mid, lk in cl_models:
    L = b2r(lk)
    W = pick(armW_acc, model=mid, units="corrected", subset="all")
    rows5.append(
        dict(
            label=f"{nm}, variant only",
            mean=f(L["mean"]),
            lo=f(L["ci_low"]),
            hi=f(L["ci_high"]),
            color="#333333",
            marker="circle",
            hollow=True,
        )
    )
    rows5.append(
        dict(
            label=f"{nm}, wild type given",
            mean=f(W["mean"]),
            lo=f(W["ci_low"]),
            hi=f(W["ci_high"]),
            color="#333333",
            marker="circle",
        )
    )
e2 = b2r("esm2_pll")
bu = b2r("burial_rule")
refs5 = [
    dict(x=0.5, label="chance", dash="2 3", anchor="middle"),
    dict(x=f(e2["mean"]), label=f"ESM-2 650M {num(e2['mean'])}", dash="5 4", anchor="end"),
    dict(x=f(bu["mean"]), label=f"burial rule {num(bu['mean'])}", dash="5 4", anchor="middle", dy=14),
]
svg5, _ = dot_ci_svg(
    "Pair accuracy with and without the wild type",
    "Pair accuracy of three Claude models on 200 matched pairs (96 units) without and with the wild type and the substitution given in the prompt. Without, accuracy is 0.61 to 0.74; with, 0.95. Reference lines: chance 0.5, ESM-2 650M 0.906, burial rule 0.943.",
    rows5,
    (0.40, 1.0),
    [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "pair accuracy (96 units)",
    refs=refs5,
    left=190,
)
tex5 = dot_ci_tex(
    rows5, (0.40, 1.0), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "pair accuracy (96 units)", refs=refs5
)
tab5rows = []
for nm, mid, lk in cl_models:
    M = b2r(lk.replace("_L", "_M"))
    L = b2r(lk)
    W = pick(armW_acc, model=mid, units="corrected", subset="all")
    D = pick(armW_diff, model=mid, units="corrected", reference="arm_L_same_model")
    tab5rows.append(
        [nm, pm(M), pm(L), pm(W), f"{num(D['diff'], 3, True)} {ci(D['ci_low'], D['ci_high'], 3, True)}"]
    )
tab5rows.append(["ESM-2 650M pseudo-likelihood (variant only)", pm(e2), "", "", ""])
tab5rows.append(["ESMFold mean pLDDT (variant only)", pm(b2r("esmfold_plddt")), "", "", ""])
tab5rows.append(["burial rule (needs the structure)", pm(bu), "", "", ""])
tab5 = dict(
    header=[
        "Model or rule",
        "variant only, effort high",
        "variant only, effort low",
        "wild type given, effort low",
        "given minus not given (effort low)",
    ],
    rows=tab5rows,
    align="lrrrr",
    wide=True,
)
figure(
    "part1",
    "Pair accuracy on 200 matched pairs (96 units after correcting for shared proteins): each Claude model without the wild type (open circle) and with it and the substitution named (filled circle), effort low. Chance is 0.5.",
    svg5,
    tex5,
    tab5,
    "results/tables/b2_accuracy.csv (methods fable_L, opus_L, sonnet_L, fable_M, opus_M, sonnet_M, esm2_pll, esmfold_plddt, burial_rule; section accuracy) and results/tables/armW_low_accuracy.csv (units corrected, subset all) and results/tables/armW_low_differences.csv (units corrected, reference arm_L_same_model)",
    "dot chart of pair accuracy",
)


# ------------------------------------------------------------------------------------------ part 2 table
def p2row(label, r):
    return [label, pm(r)]


p2rows = [
    p2row("OLMo 2 7B, untrained", pick(p2_acc, model="ol7b", units="corrected", subset="all")),
    p2row("F1: trained on matched pairs", pick(p2_acc, model="F1", units="corrected", subset="all")),
    p2row("F0: same, labels swapped at random", pick(p2_acc, model="F0", units="corrected", subset="all")),
    p2row("F3: trained on a wider pool", pick(p2_acc, model="F3", units="corrected", subset="all")),
    [
        "F1 scored on residue-shuffled variants (mean of 3)",
        f"{keys.K['f1_shuf'][0]} {keys.K['f1_shuf_ci'][0]}",
    ],
    ["variant hydropathy sum, no model (exploratory)", keys.K["f_hyd"][0]],
]
table(
    "part2",
    "Part 2: an open model trained to read a substitution. Pair accuracy on the 200 test pairs (96 units), one run per arm. The hydropathy rule has no interval in the repository tables.",
    ["Arm", "Pair accuracy (95% interval)"],
    p2rows,
    "lr",
    src="results/tables/p2_arm_f_accuracy.csv (model ol7b, F1, F0, F3; units corrected, subset all); results/tables/p2_comp_composition_accuracy.csv (model F1, on 'shuffles (mean of 3)', units corrected, subset all); results/tables/p2_arm_f_tests.csv (comparison X1, units corrected, column acc_b)",
)

# ------------------------------------------------------------------------------------------ SC table
FSC = "results/tables/sc_1_contact_rule.csv"
scrows = []
for nm, mid in zip(("Fable 5.2", "Opus 5.5", "Sonnet 5.5"), keys.SCM, strict=True):
    a = keys.w2[mid]
    z = keys.w0[mid]
    scrows.append(
        [
            nm,
            f"{num(a['accuracy'])} {ci(a['ci_low'], a['ci_high'])}",
            num(a["own_pfold_accuracy"]),
            f"{num(a['diff'], 3, True)} {ci(a['diff_ci_low'], a['diff_ci_high'], 3, True)}",
            num(a["diff_p_holm"], 2),
            f"{num(z['accuracy'])} {ci(z['ci_low'], z['ci_high'])}",
            f"{num(z['diff'], 3, True)} {ci(z['diff_ci_low'], z['diff_ci_high'], 3, True)}",
        ]
    )
r0 = keys.ref0
scrows.append(
    [
        "Same rule on the AlphaFold wild-type contact map",
        "",
        "",
        "",
        "",
        f"{num(r0['accuracy'])} {ci(r0['ci_low'], r0['ci_high'])}",
        "",
    ]
)
scrows.append(
    ["Burial rule; ESM-2 650M (references)", "", "", "", "", f"{num(bu['mean'])}; {num(e2['mean'])}", ""]
)
table(
    "sc",
    'Analysis SC, exploratory and post hoc: does the structure a model states for the wild type separate broken from tolerated variants? The rule is told which positions were mutated and the model was not. Primary (registered, reading "not decided" for all three models): contacts within 2 residues of the site. Sensitivity (not registered as primary, p not adjusted): contacts at the site itself. 200 pairs, 96 units.',
    [
        "Model",
        "Primary: rule accuracy",
        "own p_fold accuracy",
        "difference (95% interval)",
        "Holm p",
        "At-residue rule accuracy",
        "At-residue difference",
    ],
    scrows,
    "lrrrrrr",
    wide=True,
    src="results/tables/sc_1_contact_rule.csv: rows variant primary_w2_weighted and w0_weighted for the three models (columns accuracy, ci_low, ci_high, own_pfold_accuracy, diff, diff_ci_low, diff_ci_high, diff_p_holm, reading); reference rows rule alphafold_contact_map variant w0_count; results/tables/b2_accuracy.csv methods burial_rule, esm2_pll",
)

# ------------------------------------------------------------------------------------------ part 3 table
u1 = pick(p3_tests, subset="all", test="U1 system - engine")
u1h = pick(p3_tests, subset="with_hit", test="U1 system - engine")
tmpl_s = {s: pick(p4_summary, subset=STRATUM_KEY[s], model="template-only") for s in STRATA}
esm_s = {s: pick(p4_summary, subset=STRATUM_KEY[s], model="ESMFold") for s in STRATA}
p3rows = []
for s in STRATA:
    r0 = pick(p4_summary, subset=STRATUM_KEY[s], model="P4-LLM")
    p3rows.append([f"{s} ({int(r0['n_pairs']):,} chains)", num(tmpl_s[s]["mean"]), num(esm_s[s]["mean"])])
table(
    "part3",
    "Part 3: how much of a structure score is copying. A baseline with no learning, which places the structure of the best training hit by its alignment (zero when there is no hit), against ESMFold, by relatedness to the training set. Unit means, test chains.",
    ["Stratum", "template-only copy", "ESMFold"],
    p3rows,
    "lrr",
    src="results/tables/p4_final/p4_summary.csv: subsets 'stratum novel' ... 'stratum >=90%', models template-only and ESMFold, column mean; chain counts from n_pairs",
)

# ------------------------------------------------------------------------------------------ hashes
table(
    "hashes",
    "Frozen code folders and their recorded hashes (sha256 over the sorted list of per-file sha256 values, as stated in PROTOCOL.md). Folder names are labels of read-only copies; the training arms of part 4 ran from the first three, the single test analysis from the last.",
    ["Folder", "Used for", "Files", "Recorded hash"],
    [
        ["d020", "P4-LLM, P4-LLM-R, P4-SCR training", "203", "c24b9e11de268fcd (src, scripts, cluster)"],
        ["d022", "P4-LLM-B training", "207", "191fbec2d8e11698 (src, scripts, cluster)"],
        [
            "d024",
            "analysis SC; base of d027",
            "210",
            "07009cd06c8a2fcd5cd1a3aaa28b04f6fac229958839fae5efc8012087188da2",
        ],
        [
            "d027",
            "the single test analysis of part 4",
            "211",
            "manifest 75ed1398d596bece04a54e72daa3559eed1b118fc0f11129f3f7889d146f1390; p4_analyze.py 5d6344d8965268325d96a96784b9f9d4dc74fe4666696c08f24ba624d4d99d54",
        ],
    ],
    "llrl",
    wide=True,
    colw=[None, "3.8cm", "0.9cm", "7.4cm"],
    src="PROTOCOL.md line 1424 (d020), line 1467 (d022), line 1490 (d024), line 1575 (d027)",
)
