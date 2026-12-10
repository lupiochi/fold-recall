"""Architecture figure for the README: how a /judge request flows through the agent stack. No data is read.

Usage: make_architecture.py <out_dir>        (plotting environment)
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "savefig.dpi": 220})
BLUE, ORANGE, GREY, INK = "#0072B2", "#D55E00", "#4D4D4D", "#222222"

fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.set_xlim(0, 100)
ax.set_ylim(0, 54)
ax.axis("off")


def box(x, y, w, h, text, color=GREY, bold=False, sub=None):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.1", fc="white", ec=color, lw=1.0, zorder=2
        )
    )
    ty = y + h / 2 + (1.3 if sub else 0)
    ax.text(
        x + w / 2,
        ty,
        text,
        ha="center",
        va="center",
        fontsize=7.8,
        color=INK,
        fontweight="bold" if bold else "normal",
        zorder=3,
    )
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.9, sub, ha="center", va="center", fontsize=6.2, color=GREY, zorder=3)


def arrow(x0, y0, x1, y1, color=GREY):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        zorder=1,
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.0},
    )


def path(points, color, head=True):
    xs, ys = zip(*points, strict=True)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=1.0, zorder=1, solid_capstyle="butt")
    if head:
        arrow(*points[-2], *points[-1], color=color)


# top row: client -> service -> judge
box(1, 43, 14, 9, "client", sub="curl / Python")
box(21, 43, 30, 9, "FastAPI service", bold=True, sub="/judge  /profile  /tools  /health")
box(57, 43, 18, 9, "Judge", sub="direct  |  agent")
arrow(15, 47.5, 21, 47.5)
arrow(51, 47.5, 57, 47.5)
ax.text(
    36,
    40.6,
    "bearer token, request cap, spending ledger, one request at a time",
    ha="center",
    fontsize=6.0,
    color=GREY,
)
arrow(66, 43, 66, 38.4)

# LangGraph group
ax.add_patch(
    FancyBboxPatch(
        (1, 12), 74, 26, boxstyle="round,pad=0.0,rounding_size=1.4", fc="#F3F7FB", ec=BLUE, lw=1.0, zorder=0
    )
)
ax.text(3, 14, "LangGraph agent", fontsize=8, color=BLUE, fontweight="bold")
nodes = [
    ("guard", 4, "budget guard"),
    ("model", 22, "one call"),
    ("tools", 40, "run the calls"),
    ("finalize", 58, "parse answer"),
]
for name, x, sub in nodes:
    box(x, 21, 13, 9, name, color=BLUE, bold=True, sub=sub)
for (_, x0, _s0), (_, x1, _s1) in zip(nodes[:-1], nodes[1:], strict=True):
    arrow(x0 + 13, 25.5, x1, 25.5, color=BLUE)
path([(46.5, 30), (46.5, 34), (10.5, 34), (10.5, 30.2)], BLUE)
ax.text(28.5, 35.4, "repeat until a final answer or a limit", ha="center", fontsize=6.2, color=BLUE)

# model -> Claude API; tools -> MCP -> table
box(14, 1.5, 28, 7.5, "Claude API", color=BLUE, sub="Fable / Opus / Sonnet")
box(46, 1.5, 22, 7.5, "MCP server", color=ORANGE, bold=True, sub="stdio, read-only tools")
box(72, 1.5, 27, 7.5, "tool table", color=ORANGE, sub="ESM-2 650M, ESMFold v1")
arrow(28.5, 21, 28.5, 9.3, color=BLUE)
arrow(46.5, 21, 46.5, 9.3, color=ORANGE)
arrow(68, 5.2, 72, 5.2, color=ORANGE)

# the rules that matter, at the right
ax.text(
    87,
    31,
    "thinking blocks go back\nexactly as received\nand are never stored",
    fontsize=6.0,
    color=GREY,
    ha="center",
    va="center",
)
ax.text(
    87,
    18,
    "tools see only a sequence,\nnever an item id or a label;\nthey answer only for the\nitem's own sequence",
    fontsize=6.0,
    color=GREY,
    ha="center",
    va="center",
)
fig.savefig(out / "fig_architecture.pdf", bbox_inches="tight")
fig.savefig(out / "fig_architecture.png", bbox_inches="tight")
print("wrote", out / "fig_architecture.png")
