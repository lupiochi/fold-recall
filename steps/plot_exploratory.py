"""Figures of the EXPLORATORY analyses A1-A4 (same look as make_figures.py). Reads only result tables.

Usage: plot_exploratory.py <results_dir> <out_dir>
  fig_a4_esm2_sizes  pair accuracy of ESM-2 by size, Claude models as reference bands (A4)
  fig_a1_a3_combine  averaging the existing answers (A1) and adding them to ESM-2 (A3)
  fig_a2_item_level  matched pairs versus unmatched within-domain comparisons and the pooled item-level AUROC (A2)
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
COL = {"claude-fable-5-2": "#0072B2", "claude-opus-5-5": "#D55E00", "claude-sonnet-5-5": "#009E73"}
NAME = {"claude-fable-5-2": "Fable 5.2", "claude-opus-5-5": "Opus 5.5", "claude-sonnet-5-5": "Sonnet 5.5"}
SHORT = {"fable": "claude-fable-5-2", "opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5"}
GREY = "#4D4D4D"
BLACK = "#000000"


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def bar(ax, mean, lo, hi, y, color, marker="o", filled=True, ms=4.5):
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


# A4: ESM-2 size versus the Claude models
a4 = pd.read_csv(res / "a4_accuracy.csv")
a4 = a4[a4["reference"] == "best_single"].sort_values("n_params_nominal")
high = pd.read_csv(res / "armM_high_accuracy.csv")
high = high[high["subset"] == "all"].set_index("model")
a1 = pd.read_csv(res / "a1_accuracy.csv").set_index("config")
fig, ax = plt.subplots(figsize=(7.2, 2.9))
label_y = {"claude-fable-5-2": 0.012, "claude-sonnet-5-5": -0.012, "claude-opus-5-5": 0.0}
for m in COL:
    r = high.loc[m]
    ax.axhspan(r["ci_low"], r["ci_high"], color=COL[m], alpha=0.10, lw=0)
    ax.axhline(r["mean"], color=COL[m], lw=1.0)
    ax.annotate(
        f"{NAME[m]} ({r['mean']:.3f})",
        (1.01, r["mean"] + label_y[m]),
        xycoords=("axes fraction", "data"),
        color=COL[m],
        va="center",
        fontsize=8,
    )
r6 = a1.loc["all6"]
ax.axhline(r6["mean"], color=BLACK, lw=0.9, ls=(0, (4, 3)))
ax.annotate(
    f"mean of six Claude\nanswers per item ({r6['mean']:.3f})",
    (1.01, r6["mean"]),
    xycoords=("axes fraction", "data"),
    color=BLACK,
    va="center",
    fontsize=8,
)
ax.plot(a4["n_params_nominal"], a4["mean"], color=GREY, lw=0.9, zorder=2)
for _, r in a4.iterrows():
    ax.errorbar(
        r["n_params_nominal"],
        r["mean"],
        yerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
        fmt="s",
        mfc=GREY,
        mec=GREY,
        color=GREY,
        ms=5,
        lw=1.1,
        capsize=0,
        zorder=3,
    )
ax.set_xscale("log")
ax.set_xticks(a4["n_params_nominal"])
ax.set_xticklabels(a4["size"])
ax.minorticks_off()
ax.set_xlim(5e6, 5e9)
ax.set_ylim(0.5, 1.0)
ax.set_xlabel("ESM-2 parameters (pseudo-likelihood of the variant only)")
ax.set_ylabel("Pair accuracy")
fig.subplots_adjust(right=0.78)
save(fig, "fig_a4_esm2_sizes")

# A1 + A3: combining answers, adding them to ESM-2
a3 = pd.read_csv(res / "a3_cv.csv").set_index("method")
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1, 1]})
ax = axes[0]
y, ticks, labels = 0, [], []
for short, m in SHORT.items():
    for arm, marker, filled, lab in (
        ("M", "o", True, "effort high"),
        ("L", "o", False, "effort low"),
        ("ML", "D", True, "mean of the two"),
    ):
        r = a1.loc[f"{short}_{arm}"]
        bar(
            ax,
            r["mean"],
            r["ci_low"],
            r["ci_high"],
            y,
            COL[m],
            marker,
            filled,
            ms=4.2 if marker == "D" else 4.5,
        )
        ticks.append(y)
        labels.append(f"{NAME[m]}, {lab}")
        y -= 1
    y -= 0.4
for cfg, lab in (
    ("all3_M", "three models, effort high"),
    ("all3_L", "three models, effort low"),
    ("all6", "all six answers"),
):
    r = a1.loc[cfg]
    bar(ax, r["mean"], r["ci_low"], r["ci_high"], y, BLACK, "D", cfg == "all6", ms=4.2)
    ticks.append(y)
    labels.append(lab)
    y -= 1
ax.axvline(0.5, color="#999999", lw=0.8, ls=(0, (3, 3)))
esm = float(a3.loc["esm2_raw", "accuracy"])
ax.axvline(esm, color=GREY, lw=0.8, ls=(0, (1, 2)))
ax.text(esm - 0.01, 0.6, "ESM-2 650M", color=GREY, fontsize=7.5, ha="right", va="bottom")
ax.set_yticks(ticks)
ax.set_yticklabels(labels, fontsize=8)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.45, 1.0)
ax.set_ylim(y + 0.5, 1.2)
ax.set_xlabel("Pair accuracy\n(mean p_fold of the answers)")
ax = axes[1]
rows = [
    ("esm2", "ESM-2 alone", GREY, "s", True),
    ("llm", "six Claude answers alone", BLACK, "D", True),
    ("esm2+llm", "ESM-2 + six answers,\nfitted weights", BLACK, "s", True),
    ("nofit_z", "ESM-2 + six answers,\nequal weights", BLACK, "s", False),
]
ticks, labels = [], []
for i, (key, lab, c, mk, filled) in enumerate(rows):
    r = a3.loc[key]
    bar(ax, r["accuracy"], r["acc_ci_low"], r["acc_ci_high"], -i, c, mk, filled)
    ticks.append(-i)
    labels.append(lab)
ax.set_yticks(ticks)
ax.set_yticklabels(labels, fontsize=8)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.75, 1.0)
ax.set_ylim(-len(rows) + 0.4, 0.6)
ax.set_xlabel("Pair accuracy on held-out domains\n(leave one homology unit out)")
fig.subplots_adjust(wspace=1.05)
save(fig, "fig_a1_a3_combine")

# A2: pairs versus the item-level view
a2 = pd.read_csv(res / "a2_item_level.csv").set_index("method")
meth = [
    ("p_fable_M", "Fable 5.2", COL["claude-fable-5-2"], "o"),
    ("p_opus_M", "Opus 5.5", COL["claude-opus-5-5"], "o"),
    ("p_sonnet_M", "Sonnet 5.5", COL["claude-sonnet-5-5"], "o"),
    ("p_all6", "mean of six Claude answers", BLACK, "D"),
    ("esm2_pll", "ESM-2 pseudo-likelihood", GREY, "s"),
    ("esmfold_plddt", "ESMFold mean pLDDT", GREY, "s"),
]
fig, ax = plt.subplots(figsize=(7.2, 2.7))
OFF = {"matched": 0.22, "unmatched": 0.0, "pooled_auc": -0.22}
for i, (key, _lab, c, mk) in enumerate(meth):
    r = a2.loc[key]
    for stat, fill in (("matched", "full"), ("unmatched", "left"), ("pooled_auc", "none")):
        y = -i + OFF[stat]
        ax.errorbar(
            r[stat],
            y,
            xerr=[[r[stat] - r[f"{stat}_lo"]], [r[f"{stat}_hi"] - r[stat]]],
            fmt=mk,
            mfc=c if fill != "none" else "white",
            mfcalt="white",
            mec=c,
            color=c,
            ms=4.2,
            lw=1.0,
            capsize=0,
            fillstyle="full" if fill == "none" else fill,
        )
ax.axvline(0.5, color="#999999", lw=0.8, ls=(0, (3, 3)))
ax.set_yticks([-i for i in range(len(meth))])
ax.set_yticklabels([m[1] for m in meth])
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.45, 1.0)
ax.set_xlabel(
    "Probability that a tolerated variant scores above a broken one\n"
    "(filled: same domain, same new residue; half: same domain, other new residue;\n"
    "open: every tolerated item against every broken item, across domains)"
)
save(fig, "fig_a2_item_level")
print("wrote figures to", out)
