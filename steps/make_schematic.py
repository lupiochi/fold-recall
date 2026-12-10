"""Draw the design schematic (paper figure 1) from one real matched pair. No model output is shown.

Usage: make_schematic.py <items_folder> <out_dir>   (run with the plotting environment)
The pair is chosen by a design-only rule: the first test pair (sorted pair id) of a natural domain of at most
44 residues whose two substituted positions both lie at least 5 residues from either end.
"""

import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from foldrecall import analysis

items_dir, out_dir = sys.argv[1:3]
R = pathlib.Path(os.environ["FOLDRECALL_RUNS"])
out = pathlib.Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
items = pd.read_csv(R / items_dir / "items_private.csv")
test = items[items["split"] == "test"]
pairs = analysis.pair_table(test)
by_id = items.set_index("item_id")
pairs = pairs[(pairs["stratum"] == "natural")]
pairs = pairs[pairs["domain"].map(test.drop_duplicates("domain").set_index("domain")["length"]) <= 44]


def parse(mutation):
    return mutation[0], int(mutation[1:-1]), mutation[-1]


def interior(r):
    length = int(by_id.loc[r["id_tol"], "length"])
    return all(5 <= parse(by_id.loc[r[k], "mutation"])[1] <= length - 4 for k in ("id_tol", "id_brk"))


row = next(r for _, r in pairs.sort_values("pair_id").iterrows() if interior(r))
tol, brk = by_id.loc[row["id_tol"]], by_id.loc[row["id_brk"]]
wt_seq = test[(test["domain"] == row["domain"]) & (test["kind"] == "wt")].iloc[0]["seq"]

(w1, p1, n1), (w2, p2, n2) = parse(tol["mutation"]), parse(brk["mutation"])
assert wt_seq[p1 - 1] == w1 and wt_seq[p2 - 1] == w2 and n1 == n2, "mutation strings must match the wild type"
assert tol["seq"][p1 - 1] == n1 and brk["seq"][p2 - 1] == n2
print(
    f"example {row['domain']}: tolerated {tol['mutation']} dG {tol['dg']:.2f}; broken {brk['mutation']} dG {brk['dg']:.2f}; "
    f"wild type dG {tol['dg_wt']:.2f}; length {len(wt_seq)}"
)

plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "savefig.dpi": 220})
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#4D4D4D"
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.set_xlim(0, 103)
ax.set_ylim(0, 40)
ax.axis("off")
x0, dx = 2.0, 1.12
n = len(wt_seq)


def seq_row(y, seq, mark, color, label, sub):
    ax.text(x0 - 1.0, y, label, ha="right", va="center", fontsize=8.5, color=GREY)
    for i, aa in enumerate(seq):
        hi = (i + 1) == mark
        ax.text(
            x0 + dx * i,
            y,
            aa,
            ha="center",
            va="center",
            family="monospace",
            fontsize=6.6,
            color=color if hi else "#222222",
            fontweight="bold" if hi else "normal",
        )
        if hi:
            ax.add_patch(
                plt.Rectangle(
                    (x0 + dx * i - 0.56, y - 2.2), 1.12, 4.4, fc=color, ec="none", alpha=0.18, zorder=0
                )
            )
    if sub:
        ax.text(x0 + dx * (n - 1) / 2, y - 4.4, sub, ha="center", va="center", fontsize=7.5, color=GREY)


ax.text(x0 - 1.0, 36, "wild type", ha="right", va="center", fontsize=8.5, color=GREY)
for i, aa in enumerate(wt_seq):
    ax.text(x0 + dx * i, 36, aa, ha="center", va="center", family="monospace", fontsize=6.6, color="#222222")
seq_row(
    24,
    tol["seq"],
    p1,
    BLUE,
    "tolerated",
    f"{w1}{p1}{n1}: measured stability {tol['dg']:.1f} kcal/mol (wild type {tol['dg_wt']:.1f})",
)
seq_row(10, brk["seq"], p2, ORANGE, "broken", f"{w2}{p2}{n2}: measured stability {brk['dg']:.1f} kcal/mol")
for pos, c in ((p1, BLUE), (p2, ORANGE)):
    ax.add_patch(
        plt.Rectangle(
            (x0 + dx * (pos - 1) - 0.56, 36 - 2.2), 1.12, 4.4, fc=c, ec="none", alpha=0.18, zorder=0
        )
    )
# model box and scoring rule
bx = 62.0
for y, c in ((24, BLUE), (10, ORANGE)):
    ax.add_patch(plt.Rectangle((bx, y - 4.2), 18.0, 8.4, fc="white", ec=GREY, lw=0.9, zorder=2))
    ax.text(
        bx + 9.0, y + 1.4, "language model", ha="center", va="center", fontsize=7.5, color="#222222", zorder=3
    )
    ax.text(bx + 9.0, y - 1.8, "no tools", ha="center", va="center", fontsize=7, color=GREY, zorder=3)
    ax.annotate(
        "",
        xy=(bx - 0.2, y),
        xytext=(x0 + dx * (n - 1) + 1.0, y),
        arrowprops={"arrowstyle": "-|>", "color": GREY, "lw": 0.9},
    )
    ax.annotate(
        "",
        xy=(bx + 23.7, y),
        xytext=(bx + 18.2, y),
        arrowprops={"arrowstyle": "-|>", "color": GREY, "lw": 0.9},
    )
    ax.text(bx + 24.5, y, "P(folds)", ha="left", va="center", fontsize=8.5, color=c)
ax.plot([bx + 33.6, bx + 35.0, bx + 35.0, bx + 33.6], [24, 24, 10, 10], color=GREY, lw=0.9)
ax.text(bx + 36.6, 17, "compare", rotation=90, ha="center", va="center", fontsize=8, color=GREY)
ax.text(
    x0,
    1.2,
    "same amino acid inserted at two positions of the same domain; the pair scores 1 if "
    "P(tolerated) > P(broken), 0.5 if equal, 0 otherwise",
    ha="left",
    va="center",
    fontsize=7.2,
    color=GREY,
)
fig.savefig(out / "fig_design.pdf", bbox_inches="tight")
fig.savefig(out / "fig_design.png", bbox_inches="tight")
print("wrote", out / "fig_design.png")
