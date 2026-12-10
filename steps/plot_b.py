"""Figures of the exploratory analyses B1 and B3 (same look as make_figures.py). Reads only result tables.

Usage: plot_b.py <results_dir> <out_dir>
Writes fig_b1_shortcuts (simple rules beside the Claude answer sets) and fig_b3_dependence (accuracy by tertile
of gap, wild-type dG and length; Spearman of the wild-type score with dG). Intervals: unit bootstrap.
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

res, out = (pathlib.Path(a) for a in sys.argv[1:3])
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
COL = {"fable": "#0072B2", "opus": "#D55E00", "sonnet": "#009E73"}
NAME = {"fable": "Fable 5.2", "opus": "Opus 5.5", "sonnet": "Sonnet 5.5"}
GREY = "#4D4D4D"
SETS = [(m, e) for m in COL for e in ("M", "L")]


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def hbar(ax, mean, lo, hi, y, color, marker="o", filled=True, ms=4.5):
    ax.errorbar(
        mean,
        y,
        xerr=[[mean - lo], [hi - mean]],
        fmt=marker,
        mfc=color if filled else "white",
        mec=color,
        color=color,
        ms=ms,
        lw=1.1,
        capsize=0,
    )


def vbar(ax, x, mean, lo, hi, color, marker="o", filled=True, ms=4.0):
    ax.errorbar(
        x,
        mean,
        yerr=[[mean - lo], [hi - mean]],
        fmt=marker,
        mfc=color if filled else "white",
        mec=color,
        color=color,
        ms=ms,
        lw=1.0,
        capsize=0,
    )


# B1: shortcut rules versus the Claude answer sets
acc = pd.read_csv(res / "b1_accuracy.csv").set_index("method")
dif = pd.read_csv(res / "b1_differences.csv")
RULE_LABEL = {
    "end_distance": "(i) distance from the nearer end",
    "relative_position": "(ii) relative position",
    "middle_distance": "(iii) distance from the middle",
    "kd_window_variant": "(iv) hydropathy, variant window",
    "kd_window_wt": "(v) hydropathy, wild-type window\n(needs the wild type)",
    "logistic_louo": "(vi) held-out logistic on (i)-(iv)",
}
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1.45, 1]})
ax = axes[0]
y, ticks, labels = 0.0, [], []
for rule, lab in RULE_LABEL.items():
    r = acc.loc[rule]
    hbar(ax, r["mean"], r["ci_low"], r["ci_high"], y, GREY, marker="s", filled=rule != "kd_window_wt")
    ticks.append(y)
    labels.append(lab)
    y -= 1
y -= 0.4
for m in COL:
    for e, dy in (("M", 0.17), ("L", -0.17)):
        r = acc.loc[f"{m}_{e}"]
        hbar(ax, r["mean"], r["ci_low"], r["ci_high"], y + dy, COL[m], filled=e == "M")
    ticks.append(y)
    labels.append(NAME[m])
    y -= 1
r = acc.loc["esm2_pll"]
hbar(ax, r["mean"], r["ci_low"], r["ci_high"], y, GREY, marker="s")
ticks.append(y)
labels.append("ESM-2 650M likelihood")
ax.axvline(0.5, color=GREY, lw=0.7, ls=(0, (3, 3)))
ax.set_yticks(ticks)
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlim(0.25, 1.0)
ax.set_ylim(y - 0.7, 0.7)
ax.set_xlabel("Pair accuracy (chance 0.5)")

ax = axes[1]
d = dif[dif["rule"] == "logistic_louo"].set_index("model")
y, ticks, labels = 0.0, [], []
for m in COL:
    for e in ("M", "L"):
        r = d.loc[f"{m}_{e}"]
        hbar(ax, r["diff_rule_minus_model"], r["ci_low"], r["ci_high"], y, COL[m], filled=e == "M")
        ticks.append(y)
        labels.append(f"{NAME[m]}, effort {'high' if e == 'M' else 'low'}")
        y -= 1
ax.axvline(0.0, color=GREY, lw=0.7, ls=(0, (3, 3)))
ax.set_yticks(ticks)
ax.set_yticklabels(labels, fontsize=8)
ax.set_ylim(y + 0.4, 0.6)
ax.set_xlim(-0.3, 0.3)
ax.set_xlabel("Rule (vi) minus Claude, same pairs")
fig.tight_layout(w_pad=1.5)
save(fig, "fig_b1_shortcuts")

# B3: dependence on gap, headroom, length; wild types
bins = pd.read_csv(res / "b3_bins.csv")
sp = pd.read_csv(res / "b3_wt_spearman.csv")
XLAB = {
    "gap": "Gap, tolerated - broken\n(dG, kcal/mol)",
    "dg_wt": "Wild-type dG\n(kcal/mol)",
    "length": "Domain length\n(residues)",
}
ORDER = ("low", "mid", "high")
scorers = [f"{m}_{e}" for m, e in SETS] + ["esm2_pll"]
offs = dict(zip(scorers, np.linspace(-0.27, 0.27, len(scorers)), strict=True))
fig, axes = plt.subplots(1, 4, figsize=(7.8, 3.0), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
for ax, (f, xl) in zip(axes[:3], XLAB.items(), strict=True):
    sub = bins[bins["factor"] == f]
    for sc in scorers:
        g = sub[sub["scorer"] == sc].set_index("bin").loc[list(ORDER)]
        xs = np.arange(3) + offs[sc]
        if sc == "esm2_pll":
            color, marker, filled = GREY, "s", True
        else:
            color, marker, filled = COL[sc.split("_")[0]], "o", sc.endswith("_M")
        ax.plot(xs, g["mean"], color=color, lw=0.6, alpha=0.6, ls="-" if filled else (0, (2, 2)))
        for x, (_, r) in zip(xs, g.iterrows(), strict=True):
            vbar(ax, x, r["mean"], r["ci_low"], r["ci_high"], color, marker=marker, filled=filled, ms=3.2)
    first = sub[sub["scorer"] == "esm2_pll"].set_index("bin").loc[list(ORDER)]
    fmt = "{:.0f}-{:.0f}" if f == "length" else "{:.2f}-{:.2f}"
    ax.set_xticks(range(3))
    ax.set_xticklabels(
        [
            fmt.format(r["value_min"], r["value_max"]) + f"\n{int(r['n_units'])} units"
            for _, r in first.iterrows()
        ],
        fontsize=6.5,
    )
    ax.axhline(0.5, color=GREY, lw=0.7, ls=(0, (3, 3)))
    ax.set_ylim(0.35, 1.02)
    ax.set_xlim(-0.5, 2.5)
    ax.set_xlabel(xl, fontsize=8)
    if f != "gap":
        ax.set_yticklabels([])
axes[0].set_ylabel("Pair accuracy")
ax = axes[3]
s = sp[sp["subset"] == "all"].set_index("scorer")
y, ticks, labels = 0.0, [], []
for m in COL:
    for e, dy in (("M", 0.17), ("L", -0.17)):
        r = s.loc[f"p_{m}_{e}"]
        hbar(ax, r["spearman_rho"], r["ci_low"], r["ci_high"], y + dy, COL[m], filled=e == "M", ms=3.8)
    ticks.append(y)
    labels.append(NAME[m])
    y -= 1
for ref, lab in (("esm2_pll", "ESM-2 650M"), ("esmfold_plddt", "ESMFold pLDDT")):
    r = s.loc[ref]
    hbar(ax, r["spearman_rho"], r["ci_low"], r["ci_high"], y, GREY, marker="s", ms=3.8)
    ticks.append(y)
    labels.append(lab)
    y -= 1
ax.axvline(0.0, color=GREY, lw=0.7, ls=(0, (3, 3)))
ax.set_yticks(ticks)
ax.set_yticklabels(labels, fontsize=7.5)
ax.yaxis.tick_right()
ax.spines["left"].set_visible(False)
ax.spines["right"].set_visible(True)
ax.set_xlim(-0.6, 0.6)
ax.set_ylim(y + 0.4, 0.6)
ax.set_xlabel("Spearman, wild-type score\nvs wild-type dG", fontsize=8)
ax.text(
    0.5,
    1.0,
    "wild-type items only",
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=7.5,
    color=GREY,
)
fig.tight_layout(w_pad=0.6)
save(fig, "fig_b3_dependence")
print("wrote fig_b1_shortcuts and fig_b3_dependence (EXPLORATORY) to", out)
