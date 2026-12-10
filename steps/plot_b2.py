"""Figure of the exploratory burial analysis B2, same look as make_figures.py; reads the b2_* tables.

Usage: plot_b2.py <results_dir> <out_dir>   (writes fig_b2_burial)
Panels: pair accuracy of the burial rule, Claude and ESM-2; accuracy by burial-gap tertile; accuracy where the
burial rule is right and wrong; within-domain Spearman correlation of each score with the exposure of the
mutated position, with measured dG as reference.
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
BLACK = "#000000"
CHANCE = dict(color="#999999", lw=0.8, ls=(0, (3, 3)))

# (key in the tables, label, colour, marker, filled); open circles = effort low, as in the other figures
CLAUDE = [
    (f"{m}_{a}", f"{NAME[m]}, effort {'high' if a == 'M' else 'low'}", COL[m], "o", a == "M")
    for m in NAME
    for a in ("M", "L")
]
ROWS = CLAUDE + [
    ("all6", "mean of the six Claude answers", BLACK, "D", True),
    ("esm2_pll", "ESM-2 pseudo-likelihood (variant only)", GREY, "s", True),
]
RULE = ("burial_rule", "burial rule (needs the structure)", BLACK, "s", False)


def save(fig, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def hbar(ax, mean, lo, hi, y, color, marker, filled, ms=4.5, lw=1.1):
    ax.errorbar(
        mean,
        y,
        xerr=[[mean - lo], [hi - mean]],
        fmt=marker,
        mfc=color if filled else "white",
        mec=color,
        color=color,
        ms=ms,
        lw=lw,
        capsize=0,
    )


def one(table, **where):
    sel = table
    for k, v in where.items():
        sel = sel[sel[k] == v]
    if len(sel) != 1:
        raise SystemExit(f"expected one row for {where}, found {len(sel)}")
    return sel.iloc[0]


acc = pd.read_csv(res / "b2_accuracy.csv")
acc = acc[acc["section"] == "accuracy"]
strata = pd.read_csv(res / "b2_strata.csv")
strata = strata[strata["stratum"] == "all"]
beyond = pd.read_csv(res / "b2_beyond.csv")
beyond = beyond[beyond["stratum"] == "all"]
within = pd.read_csv(res / "b2_within_domain.csv")
within = within[within["stratum"] == "all"]
pairs = pd.read_csv(res / "b2_pairs.csv")
gap = pairs["gap"].to_numpy(float)
cuts = np.quantile(gap[np.isfinite(gap)], [1 / 3, 2 / 3])
n_all = int(one(acc, method="burial_rule")["n_pairs"])

fig, axes = plt.subplots(
    2, 2, figsize=(7.4, 6.4), gridspec_kw={"width_ratios": [1, 1], "hspace": 0.66, "wspace": 0.16}
)

# top left: pair accuracy, all pairs
ax = axes[0, 0]
ticks, labels = [], []
y = 0.0
for key, lab, c, mk, filled in [RULE] + ROWS:
    r = one(acc, method=key)
    hbar(ax, r["mean"], r["ci_low"], r["ci_high"], y, c, mk, filled)
    ticks.append(y)
    labels.append(lab)
    y -= 1.0 if key not in ("burial_rule", "sonnet_L") else 1.4
ax.axvline(0.5, **CHANCE)
ax.set_yticks(ticks)
ax.set_yticklabels(labels, fontsize=8)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.45, 1.0)
ax.set_ylim(y + 0.5, 0.6)
ax.set_xlabel(f"Pair accuracy, all {n_all} pairs")

# top right: by burial gap tertile
ax = axes[0, 1]
series = [RULE, ("esm2_pll", "", GREY, "s", True)] + CLAUDE
offsets = np.linspace(-0.33, 0.33, len(series))
levels = ("low", "mid", "high")
for (key, _lab, c, mk, filled), off in zip(series, offsets, strict=True):
    xs, ms_ = [], []
    for k, lev in enumerate(levels):
        r = one(strata, factor="gap_tertile", level=lev, method=key)
        ax.errorbar(
            k + off,
            r["mean"],
            yerr=[[r["mean"] - r["ci_low"]], [r["ci_high"] - r["mean"]]],
            fmt=mk,
            mfc=c if filled else "white",
            mec=c,
            color=c,
            ms=3.6,
            lw=0.8,
            capsize=0,
        )
        xs.append(k + off)
        ms_.append(r["mean"])
    ax.plot(xs, ms_, color=c, lw=0.6, alpha=0.5)
ax.axhline(0.5, **CHANCE)
n_bins = [one(strata, factor="gap_tertile", level=lev, method="esm2_pll") for lev in levels]
ax.set_xticks(range(3))
ax.set_xticklabels(
    [
        f"small\n(<= {cuts[0]:.2f})\n{int(n_bins[0]['n_pairs'])} pairs",
        f"middle\n({cuts[0]:.2f} to {cuts[1]:.2f})\n{int(n_bins[1]['n_pairs'])} pairs",
        f"large\n(> {cuts[1]:.2f})\n{int(n_bins[2]['n_pairs'])} pairs",
    ],
    fontsize=7.5,
)
ax.set_xlim(-0.55, 2.55)
ax.set_ylim(0.3, 1.04)
ax.set_ylabel("Pair accuracy")
ax.set_xlabel("Burial gap: exposure (RSA) of the tolerated\nminus the broken position, thirds of the pairs")
ax.text(
    0.01,
    0.02,
    "open black square: burial rule; grey square: ESM-2",
    transform=ax.transAxes,
    fontsize=7,
    color=GREY,
)

# bottom left: rule right versus rule wrong
ax = axes[1, 0]
r0 = beyond.iloc[0]
ticks, labels = [], []
for i, (key, lab, c, mk, filled) in enumerate(ROWS):
    r = one(beyond, method=key)
    yy = -i - (0.4 if key in ("all6", "esm2_pll") else 0.0)
    ax.plot([r["acc_right"], r["acc_wrong"]], [yy + 0.16, yy - 0.16], color=c, lw=0.6, alpha=0.6)
    hbar(
        ax,
        r["acc_right"],
        r["acc_right_ci_low"],
        r["acc_right_ci_high"],
        yy + 0.16,
        c,
        mk,
        filled,
        ms=4.0,
        lw=0.9,
    )
    hbar(
        ax,
        r["acc_wrong"],
        r["acc_wrong_ci_low"],
        r["acc_wrong_ci_high"],
        yy - 0.16,
        c,
        "^",
        filled,
        ms=4.4,
        lw=0.9,
    )
    ticks.append(yy)
    labels.append(lab)
ax.axvline(0.5, **CHANCE)
ax.set_yticks(ticks)
ax.set_yticklabels(labels, fontsize=8)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0.2, 1.02)
ax.set_ylim(min(ticks) - 0.6, 0.7)
ax.set_xlabel(
    f"Pair accuracy where the burial rule is\nright (upper marker, {int(r0['n_pairs_right'])} pairs) "
    f"or\nwrong (triangle, {int(r0['n_pairs_wrong'])} pairs)"
)

# bottom right: within-domain correlation with RSA
ax = axes[1, 1]
for i, (key, _lab, c, mk, filled) in enumerate(ROWS):
    r = one(within, method=key)
    yy = -i - (0.4 if key in ("all6", "esm2_pll") else 0.0)
    hbar(ax, r["rho_median"], r["rho_q1"], r["rho_q3"], yy, c, mk, filled)
dg = one(within, method="dg")
ax.axvspan(dg["rho_q1"], dg["rho_q3"], color=GREY, alpha=0.12, lw=0)
ax.axvline(dg["rho_median"], color=GREY, lw=0.9)
ax.text(dg["rho_median"] - 0.03, 0.45, "measured dG", color=GREY, fontsize=7.5, ha="right", va="center")
ax.axvline(0.0, **CHANCE)
ax.set_yticks(ticks)
ax.set_yticklabels([])
ax.tick_params(axis="y", length=0)
ax.set_ylim(axes[1, 0].get_ylim())
ax.set_xlim(-0.5, 1.02)
ax.set_xlabel(
    f"Within-domain correlation of the score\nwith the exposure of the mutated position\n"
    f"(median, quartiles; {int(dg['n_domains'])} domains, 4 variants each)"
)
save(fig, "fig_b2_burial")
print("wrote", out / "fig_b2_burial.png", "(EXPLORATORY)")
