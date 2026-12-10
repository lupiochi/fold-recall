"""Figures for the paper. Reads only result tables; no model is run. Run with the plotting environment.

Usage: make_figures.py <results_dir> <baselines_dir> <out_dir>
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

res, base, out = (pathlib.Path(a) for a in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "savefig.dpi": 220,
        "axes.grid": False,
    }
)
COL = {"claude-fable-5-2": "#0072B2", "claude-opus-5-5": "#D55E00", "claude-sonnet-5-5": "#009E73"}
NAME = {"claude-fable-5-2": "Fable 5.2", "claude-opus-5-5": "Opus 5.5", "claude-sonnet-5-5": "Sonnet 5.5"}
GREY = "#4D4D4D"


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


strata = pd.read_csv(res / "strata_accuracy.csv")
strata_refs = pd.read_csv(res / "strata_reference_accuracy.csv")

# Figure 1: pair accuracy, all methods
# Panel = (labelling, subset, title). "All domains" is the registered analysis (100 units); the two provenance
# panels resample the corrected homology units inside each stratum (the registered names are not provenance).
PANELS = (
    ("all", "all, registered units", "All domains\n(100 domains)"),
    ("corrected", "natural", "Natural proteins\n(45 domains)"),
    ("corrected", "design", "De novo designs\n(44 domains)"),
)
rows = []
for m in COL:
    rows.append((f"{NAME[m]}, effort high", "llm_high", m, "M"))
    rows.append((f"{NAME[m]}, effort low", "llm_low", m, "L"))
ref_rows = [
    ("ESM-2 pseudo-likelihood\n(variant only)", "esm2_pll"),
    ("ESMFold mean pLDDT\n(variant only)", "esmfold_plddt"),
    ("Hydropathy change\n(needs wild type)", "kd_delta"),
    ("ESM-2 likelihood ratio\n(needs wild type)", "esm2_llr_wt"),
]


def stratum_row(table, arm, scorer, labelling, subset):
    sel = table[
        (table["arm"] == arm)
        & (table["scorer"] == scorer)
        & (table["labelling"] == labelling)
        & (table["subset"] == subset)
    ]
    if arm in ("M", "L"):
        sel = sel[sel["which"] == "rep1"]
    if len(sel) != 1:
        raise SystemExit(f"expected one row for {arm}/{scorer}/{labelling}/{subset}, found {len(sel)}")
    return sel.iloc[0]


fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.9), sharey=True)
for ax, (labelling, subset, label) in zip(axes, PANELS, strict=True):
    y = 0
    ticks, labels = [], []
    for lab, kind, m, arm in rows:
        r = stratum_row(strata, arm, m, labelling, subset)
        c = COL[m]
        ax.errorbar(
            r["mean"],
            y,
            xerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
            fmt="o" if kind == "llm_high" else "o",
            mfc=c if kind == "llm_high" else "white",
            mec=c,
            color=c,
            ms=4.5,
            lw=1.1,
            capsize=0,
        )
        ticks.append(y)
        labels.append(lab)
        y -= 1
    y -= 0.6
    for lab, key in ref_rows:
        r = stratum_row(strata_refs, "reference", key, labelling, subset)
        ax.errorbar(
            r["mean"],
            y,
            xerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
            fmt="s",
            mfc=GREY,
            mec=GREY,
            color=GREY,
            ms=4,
            lw=1.1,
            capsize=0,
        )
        ticks.append(y)
        labels.append(lab)
        y -= 1
    ax.axvline(0.5, color="#999999", lw=0.8, ls=(0, (3, 3)))
    ax.set_xlim(0.4, 1.02)
    ax.set_xlabel("Pair accuracy")
    ax.text(0.5, 0.99, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0.5, 0.7, 0.9])
axes[0].set_yticks(ticks)
axes[0].set_yticklabels(labels)
axes[0].tick_params(axis="y", length=0)
for ax in axes[1:]:
    ax.tick_params(axis="y", length=0, labelleft=False)
fig.subplots_adjust(wspace=0.08)
save(fig, "fig_main_accuracy")

# Figure 2: raw p_fold of tolerated vs broken
pf = pd.read_csv(res / "pfold_high.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharex=True, sharey=True)
rng = np.random.default_rng(0)
for ax, m in zip(axes, COL, strict=True):
    g = pf[pf["model"] == m].dropna(subset=["p_tol", "p_brk"])
    ok, tie = g["p_tol"] > g["p_brk"], g["p_tol"] == g["p_brk"]
    jit = lambda v: v + rng.normal(0, 0.006, len(v))  # noqa: E731
    ax.scatter(jit(g.loc[ok, "p_brk"]), jit(g.loc[ok, "p_tol"]), s=9, c=COL[m], alpha=0.65, lw=0)
    ax.scatter(jit(g.loc[tie, "p_brk"]), jit(g.loc[tie, "p_tol"]), s=9, c="#999999", alpha=0.65, lw=0)
    bad = ~(ok | tie)
    ax.scatter(
        jit(g.loc[bad, "p_brk"]), jit(g.loc[bad, "p_tol"]), s=9, c="white", edgecolors=COL[m], linewidths=0.6
    )
    ax.plot([0, 1], [0, 1], color="#999999", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("p_fold, broken variant")
    ax.text(0.03, 0.96, NAME[m], transform=ax.transAxes, va="top", color=COL[m], fontsize=9)
axes[0].set_ylabel("p_fold, tolerated variant")
fig.subplots_adjust(wspace=0.08)
save(fig, "fig_pfold_pairs")

# Figure 3: effort and recognition
eff = pd.read_csv(res / "armM_high_vs_low.csv")
spl = pd.read_csv(res / "armP_recognition_split.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axes[0]
for i, m in enumerate(COL):
    r = eff[eff["model"] == m].iloc[0]
    ax.errorbar(
        r["diff"],
        -i,
        xerr=[[r["diff"] - r["ci_low"]], [r["ci_high"] - r["diff"]]],
        fmt="o",
        color=COL[m],
        ms=5,
        lw=1.2,
    )
ax.axvline(0, color="#999999", lw=0.8)
ax.set_yticks([0, -1, -2])
ax.set_yticklabels([NAME[m] for m in COL])
ax.set_xlabel("Accuracy at high effort minus low effort")
ax.tick_params(axis="y", length=0)
ax = axes[1]
for i, m in enumerate(["claude-fable-5-2", "claude-opus-5-5"]):
    r = spl[spl["model"] == m].iloc[0]
    ax.plot([r["acc_not"], r["acc_recognised"]], [-i, -i], color=COL[m], lw=1.2)
    ax.plot(r["acc_not"], -i, "o", mfc="white", mec=COL[m], ms=5.5)
    ax.plot(r["acc_recognised"], -i, "o", color=COL[m], ms=5.5)
    ax.text(
        0.99,
        -i + 0.28,
        f"recognised {int(r['n_recognised'])} of {int(r['n_recognised'] + r['n_not'])}",
        ha="right",
        fontsize=7.5,
        color=GREY,
        transform=ax.get_yaxis_transform() if False else ax.transData,
    )
ax.set_yticks([0, -1])
ax.set_yticklabels(["Fable 5.2", "Opus 5.5"])
ax.set_xlim(0.5, 1.0)
ax.set_ylim(-1.6, 0.6)
ax.set_xlabel("Accuracy on natural domains\n(open: not recognised, filled: recognised)")
ax.tick_params(axis="y", length=0)
fig.subplots_adjust(wspace=0.5)
save(fig, "fig_effort_recognition")

# Figure 4: structure outcomes
wt = pd.read_csv(res / "armM_high_structure_wt.csv")
chg = pd.read_csv(res / "armM_high_structure_change.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
for ax, col, lab in (
    (axes[0], "q3", "Secondary structure\n(Q3, 3 states)"),
    (axes[1], "p_l5", "Long-range contacts\n(precision at L/5)"),
):
    for i, m in enumerate(COL):
        r = wt[(wt["model"] == m) & (wt["subset"] == "all")].iloc[0]
        ax.errorbar(
            r[f"{col}_mean"],
            -i,
            xerr=[[r[f"{col}_mean"] - r[f"{col}_ci_low"]], [r[f"{col}_ci_high"] - r[f"{col}_mean"]]],
            fmt="o",
            color=COL[m],
            ms=5,
            lw=1.2,
        )
        ax.plot(r[f"{col}_random"], -i, "|", color="#777777", ms=9)
    ax.set_yticks([0, -1, -2])
    ax.set_yticklabels([NAME[m] for m in COL] if ax is axes[0] else [])
    ax.set_xlabel(lab)
    ax.tick_params(axis="y", length=0)
ax = axes[2]
for i, m in enumerate(COL):
    r = chg[chg["model"] == m].iloc[0]
    ax.plot([r["change_tolerated"], r["change_broken"]], [-i, -i], color=COL[m], lw=1.2)
    ax.plot(r["change_tolerated"], -i, "o", mfc="white", mec=COL[m], ms=5.5)
    ax.plot(r["change_broken"], -i, "o", color=COL[m], ms=5.5)
ax.set_yticks([0, -1, -2])
ax.set_yticklabels([])
ax.set_xlabel("Residues whose predicted state\nchanges (open: tolerated,\nfilled: broken variant)")
ax.tick_params(axis="y", length=0)
axes[0].text(
    0.5,
    0.97,
    "grey bar: random guess",
    transform=axes[0].transAxes,
    fontsize=6.5,
    color="#555555",
    va="top",
    ha="center",
)
fig.subplots_adjust(wspace=0.14, bottom=0.30)
save(fig, "fig_structure")
# Figure 5: test-retest
racc = pd.read_csv(res / "armR_retest_accuracy.csv")
ragr = pd.read_csv(res / "armR_retest_agreement.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
MARK = {"rep1": ("o", "first answer"), "rep2": ("s", "second answer"), "avg": ("D", "mean of the two")}
for i, m in enumerate(COL):
    for j, which in enumerate(("rep1", "rep2", "avg")):
        r = racc[(racc["model"] == m) & (racc["which"] == which)].iloc[0]
        y = -i - 0.22 * (j - 1)
        mk = MARK[which][0]
        ax.errorbar(
            r["mean"],
            y,
            xerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
            fmt=mk,
            mfc=COL[m] if which != "rep2" else "white",
            mec=COL[m],
            color=COL[m],
            ms=4.2,
            lw=1.0,
        )
ax.axvline(0.5, color="#999999", lw=0.8, ls=(0, (3, 3)))
ax.set_yticks([0, -1, -2])
ax.set_yticklabels([NAME[m] for m in COL])
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.45, 1.0)
ax.set_xlabel(
    "Pair accuracy on the 56 retested domains\n(circle: first answer, open square: second, diamond: mean)"
)
ax = axes[1]
for i, m in enumerate(COL):
    r = ragr[ragr["model"] == m].iloc[0]
    ax.errorbar(
        r["pair_outcome_same"],
        -i,
        xerr=[
            [r["pair_outcome_same"] - r["pair_same_ci_low"]],
            [r["pair_same_ci_high"] - r["pair_outcome_same"]],
        ],
        fmt="o",
        color=COL[m],
        ms=5,
        lw=1.1,
    )
ax.set_yticks([0, -1, -2])
ax.set_yticklabels([])
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.2, 1.0)
ax.set_xlabel("Pairs with the same outcome\nin both answers")
fig.subplots_adjust(wspace=0.12, bottom=0.30)
save(fig, "fig_retest")
# Figure 6: the agent with tools
from foldrecall import stats  # noqa: E402

tps = pd.read_csv(res / "armT_pair_scores.csv")
mps = pd.read_csv(res / "armM_high_pair_scores.csv").set_index("pair_id").loc[tps["pair_id"]]
beh = pd.read_csv(res / "armT_behaviour.csv").set_index("model")


def ci(scores, units):
    r = stats.summary_row(np.asarray(scores, float), np.asarray(units))
    return r["mean"], r["ci_low"], r["ci_high"]


fig, ax = plt.subplots(figsize=(7.2, 2.7))
rows_t = []
for m in ("claude-opus-5-5", "claude-sonnet-5-5"):
    rows_t.append((f"{NAME[m]}, no tools", m, False, ci(mps[f"score_{m}"], tps["unit"])))
    rows_t.append(
        (
            f"{NAME[m]}, with tools\n(tool used on {100 * beh.loc[m, 'used_a_tool']:.0f}% of items)",
            m,
            True,
            ci(tps[f"score_{m}"], tps["unit"]),
        )
    )
y, ticks, labels = 0, [], []
for lab, m, with_tools, (mean, lo, hi) in rows_t:
    ax.errorbar(
        mean,
        y,
        xerr=[[mean - lo], [hi - mean]],
        fmt="o",
        mfc=COL[m] if with_tools else "white",
        mec=COL[m],
        color=COL[m],
        ms=5,
        lw=1.2,
    )
    ticks.append(y)
    labels.append(lab)
    y -= 1
mean, lo, hi = ci(mps["score_esm2_pll"], tps["unit"])
y -= 0.4
ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="s", mfc=GREY, mec=GREY, color=GREY, ms=4.5, lw=1.2)
ticks.append(y)
labels.append("ESM-2 pseudo-likelihood\nalone (one of the tools)")
ax.axvline(0.5, color="#999999", lw=0.8, ls=(0, (3, 3)))
ax.set_yticks(ticks)
ax.set_yticklabels(labels)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.4, 1.02)
ax.set_xlabel("Pair accuracy on the same 40 pairs (20 domains)")
save(fig, "fig_tools")
print("wrote figures to", out)
