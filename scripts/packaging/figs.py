"""SVG (page) and pgfplots (report) renderers for the two chart families used: line charts and dot-with-interval charts."""

import zlib

from data import COL


def uid(s):
    return zlib.crc32(s.encode()) % 99999


TXT = "#1f2328"
MUTED = "#57606a"
GRID = "#e6e9ed"
AXIS = "#8b949e"
FONT = "font-family=\"system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif\""


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def minus(s):
    import re

    return re.sub(r"(?<![\w.])-(?=\d)", "−", s)


def marker_svg(kind, x, y, color, r=4.5, hollow=False):
    fill = "#ffffff" if hollow else color
    sw = 1.6
    if kind == "circle":
        return (
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{color}" stroke-width="{sw}"/>'
        )
    if kind == "square":
        return (
            f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" fill="{fill}" '
            f'stroke="{color}" stroke-width="{sw}"/>'
        )
    if kind == "triangle":
        pts = f"{x:.1f},{y - r - 1:.1f} {x - r - 1:.1f},{y + r:.1f} {x + r + 1:.1f},{y + r:.1f}"
        return f'<polygon points="{pts}" fill="{fill}" stroke="{color}" stroke-width="{sw}"/>'
    if kind == "diamond":
        pts = f"{x:.1f},{y - r - 1.5:.1f} {x + r + 1.5:.1f},{y:.1f} {x:.1f},{y + r + 1.5:.1f} {x - r - 1.5:.1f},{y:.1f}"
        return f'<polygon points="{pts}" fill="{fill}" stroke="{color}" stroke-width="{sw}"/>'
    raise ValueError(kind)


def push_apart(ys, gap):
    """Spread label positions so that neighbours are at least `gap` apart; keeps order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for k in range(1, len(pos)):
        if pos[k] - pos[k - 1] < gap:
            pos[k] = pos[k - 1] + gap
    # re-centre the block shift
    shift = (sum(ys) - sum(pos)) / len(ys)
    pos = [p + shift for p in pos]
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def line_chart_svg(
    title,
    desc,
    xlabels,
    series,
    ylim,
    yticks,
    ytitle,
    ydec=2,
    width=680,
    height=330,
    right=120,
    xsub=None,
    legend=True,
    zero_line=False,
    xtitle=None,
):
    """series: list of dict(name, color, marker, values, dash=None, hollow=False, label_last=True, point_labels=False)."""
    left, top, bottom = 56, 34 if legend else 14, (62 if xsub else 44) + (16 if xtitle else 0)
    pw, ph = width - left - right, height - top - bottom
    y0, y1 = ylim

    def X(i):
        return left + (pw * (i + 0.5) / len(xlabels))

    def Y(v):
        return top + ph * (1 - (v - y0) / (y1 - y0))

    o = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="t-{uid(title)} d-{uid(title)}" '
        f'{FONT} font-size="12" class="chart">'
    ]
    o.append(f'<title id="t-{uid(title)}">{esc(title)}</title><desc id="d-{uid(title)}">{esc(desc)}</desc>')
    for t in yticks:
        y = Y(t)
        o.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        o.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="{MUTED}">{minus(f"{t:.{ydec}f}")}</text>'
        )
    o.append(
        f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}" stroke="{AXIS}" stroke-width="1"/>'
    )
    for i, lab in enumerate(xlabels):
        o.append(
            f'<text x="{X(i):.1f}" y="{top + ph + 18}" text-anchor="middle" fill="{MUTED}">{esc(lab)}</text>'
        )
        if xsub:
            o.append(
                f'<text x="{X(i):.1f}" y="{top + ph + 33}" text-anchor="middle" fill="{MUTED}" font-size="11">{esc(xsub[i])}</text>'
            )
    if xtitle:
        o.append(
            f'<text x="{left + pw / 2:.0f}" y="{height - 8}" text-anchor="middle" fill="{MUTED}">{esc(xtitle)}</text>'
        )
    o.append(
        f'<text transform="translate(14 {top + ph / 2:.0f}) rotate(-90)" text-anchor="middle" fill="{MUTED}">{esc(ytitle)}</text>'
    )
    if zero_line and y0 < 0 < y1:
        o.append(
            f'<line x1="{left}" y1="{Y(0):.1f}" x2="{left + pw}" y2="{Y(0):.1f}" stroke="{AXIS}" stroke-dasharray="3 3"/>'
        )
    ends = []
    for s in series:
        pts = [(X(i), Y(v)) for i, v in enumerate(s["values"]) if v is not None]
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        o.append(
            f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{s["color"]}" '
            f'stroke-width="2"{dash} stroke-linejoin="round"/>'
        )
        if s.get("marker"):
            for x, y in pts:
                o.append(marker_svg(s["marker"], x, y, s["color"], hollow=s.get("hollow", False)))
        if s.get("point_labels"):
            for i, v in enumerate(s["values"]):
                if v is not None:
                    plabel_dec = s.get("plabel_dec", ydec)
                    o.append(
                        f'<text x="{X(i):.1f}" y="{Y(v) - 10:.1f}" text-anchor="middle" fill="{TXT}" font-size="11">'
                        f"{minus(f'{v:.{plabel_dec}f}')}</text>"
                    )
        if s.get("label_last", True) and pts:
            ends.append((s, pts[-1]))
    if ends:
        ys = push_apart([p[1] for _, p in ends], 14)
        for (s, (x, _y)), ly in zip(ends, ys, strict=True):
            o.append(
                f'<text x="{x + 12:.1f}" y="{ly + 4:.1f}" fill="{TXT}">{esc(s["label"] if "label" in s else s["name"])}</text>'
            )
    if legend:
        lx = left
        for s in series:
            if not s.get("legend", True):
                continue
            dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
            o.append(
                f'<line x1="{lx}" y1="12" x2="{lx + 22}" y2="12" stroke="{s["color"]}" stroke-width="2"{dash}/>'
            )
            if s.get("marker"):
                o.append(marker_svg(s["marker"], lx + 11, 12, s["color"], r=4, hollow=s.get("hollow", False)))
            o.append(f'<text x="{lx + 28}" y="16" fill="{TXT}" font-size="11.5">{esc(s["name"])}</text>')
            lx += 36 + 6.4 * len(s["name"])
    o.append("</svg>")
    return "\n".join(o)


def dot_ci_svg(
    title, desc, rows, xlim, xticks, xtitle, refs=(), width=680, left=210, dec=2, rowh=26, groups=None
):
    """rows: list of dict(label, mean, lo, hi, color, marker, hollow=False); refs: list of dict(x, label, dash, color)."""
    top, bottom, right = 40 + max([r.get("dy", 0) for r in refs] + [0]), 44, 24
    n = len(rows)
    ph = rowh * n
    height = top + ph + bottom
    pw = width - left - right
    x0, x1 = xlim

    def X(v):
        return left + pw * (v - x0) / (x1 - x0)

    u = uid(title)
    o = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-labelledby="t-{u} d-{u}" {FONT} font-size="12" class="chart">',
        f'<title id="t-{u}">{esc(title)}</title><desc id="d-{u}">{esc(desc)}</desc>',
    ]
    for t in xticks:
        x = X(t)
        o.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + ph}" stroke="{GRID}" stroke-width="1"/>'
        )
        o.append(
            f'<text x="{x:.1f}" y="{top + ph + 16}" text-anchor="middle" fill="{MUTED}">{minus(f"{t:.{dec}f}")}</text>'
        )
    o.append(f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}" stroke="{AXIS}"/>')
    o.append(
        f'<text x="{left + pw / 2:.0f}" y="{top + ph + 34}" text-anchor="middle" fill="{MUTED}">{esc(xtitle)}</text>'
    )
    for r in refs:
        x = X(r["x"])
        dash = f' stroke-dasharray="{r.get("dash", "5 4")}"'
        o.append(
            f'<line x1="{x:.1f}" y1="{top - 6 - r.get("dy", 0)}" x2="{x:.1f}" y2="{top + ph}" stroke="{r.get("color", "#444")}" stroke-width="1.5"{dash}/>'
        )
        anchor = r.get("anchor", "middle")
        o.append(
            f'<text x="{x:.1f}" y="{top - 12 - r.get("dy", 0)}" text-anchor="{anchor}" fill="{TXT}" font-size="11">{esc(r["label"])}</text>'
        )
    for i, r in enumerate(rows):
        y = top + rowh * (i + 0.5)
        o.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" fill="{TXT}">{esc(r["label"])}</text>'
        )
        if r.get("lo") is not None:
            o.append(
                f'<line x1="{X(r["lo"]):.1f}" y1="{y:.1f}" x2="{X(r["hi"]):.1f}" y2="{y:.1f}" stroke="{r["color"]}" stroke-width="2"/>'
            )
            for e in (r["lo"], r["hi"]):
                o.append(
                    f'<line x1="{X(e):.1f}" y1="{y - 4:.1f}" x2="{X(e):.1f}" y2="{y + 4:.1f}" stroke="{r["color"]}" stroke-width="2"/>'
                )
        o.append(marker_svg(r["marker"], X(r["mean"]), y, r["color"], hollow=r.get("hollow", False)))
    o.append("</svg>")
    return "\n".join(o), height


# ------------------------------------------------------------------ pgfplots


def tex_color_defs():
    out = []
    for name, hexv in (
        ("cLLM", COL["P4-LLM"]),
        ("cLLMR", COL["P4-LLM-R"]),
        ("cSCR", COL["P4-SCR-lr1e-4"]),
        ("cLLMB", COL["P4-LLM-B"]),
    ):
        out.append(f"\\definecolor{{{name}}}{{HTML}}{{{hexv[1:]}}}")
    out.append("\\definecolor{cREF}{HTML}{444444}")
    out.append("\\definecolor{cGREY}{HTML}{777777}")
    return "\n".join(out)


TEX_MARK = {"circle": "*", "square": "square*", "triangle": "triangle*", "diamond": "diamond*"}


def line_chart_tex(
    xlabels,
    series,
    ylim,
    yticks,
    ytitle,
    ydec=2,
    height="6.2cm",
    width="0.92\\linewidth",
    ymode=None,
    xlabel_style="",
):
    xs = ",".join(str(i + 1) for i in range(len(xlabels)))
    tl = ",".join(
        "{" + lab.replace("%", "\\%").replace(">=", "$\\geq$").replace("<", "$<$") + "}" for lab in xlabels
    )
    o = [
        f"\\begin{{tikzpicture}}\\begin{{axis}}[width={width},height={height},ymin={ylim[0]},ymax={ylim[1]},"
        f"xmin=0.6,xmax={len(xlabels) + 0.4},xtick={{{xs}}},xticklabels={{{tl}}},ytick={{{','.join(str(t) for t in yticks)}}},"
        f"yticklabel style={{/pgf/number format/fixed,/pgf/number format/precision={ydec},/pgf/number format/fixed zerofill}},"
        f"ylabel={{{ytitle}}},ymajorgrids,grid style={{gray!25}},tick label style={{font=\\footnotesize}},label style={{font=\\footnotesize}},"
        f"legend style={{font=\\footnotesize,at={{(0.5,-0.22)}},anchor=north,legend columns=3,draw=none}},{xlabel_style}]"
    ]
    for s in series:
        col = {"#0072B2": "cLLM", "#D55E00": "cLLMR", "#009E73": "cSCR", "#CC79A7": "cLLMB"}.get(
            s["color"], "cREF"
        )
        dash = ""
        if s.get("dash"):
            dash = ",dashed" if s["dash"].startswith("6") else ",dotted"
        mk = f",mark={TEX_MARK[s['marker']]},mark size=2.2" if s.get("marker") else ",mark=none"
        coords = " ".join(f"({i + 1},{v})" for i, v in enumerate(s["values"]) if v is not None)
        o.append(f"\\addplot[{col},thick{dash}{mk}] coordinates {{{coords}}};")
        o.append(f"\\addlegendentry{{{s['name'].replace('%', chr(92) + '%')}}}")
    o.append("\\end{axis}\\end{tikzpicture}")
    return "\n".join(o)


def dot_ci_tex(rows, xlim, xticks, xtitle, refs=(), dec=2, height=None):
    n = len(rows)
    height = height or f"{0.5 * n + 1.4:.1f}cm"
    labs = ",".join("{" + r["label"].replace("%", "\\%") + "}" for r in rows)
    o = [
        f"\\begin{{tikzpicture}}\\begin{{axis}}[width=0.80\\linewidth,height={height},xmin={xlim[0]},xmax={xlim[1]},"
        f"ymin=0.4,ymax={n + 0.6},y dir=reverse,ytick={{{','.join(str(i + 1) for i in range(n))}}},yticklabels={{{labs}}},"
        f"xtick={{{','.join(str(t) for t in xticks)}}},xlabel={{{xtitle}}},xmajorgrids,grid style={{gray!25}},"
        f"tick label style={{font=\\footnotesize}},label style={{font=\\footnotesize}},legend style={{font=\\scriptsize,at={{(0.5,-0.36)}},anchor=north,legend columns=-1,draw=none}},"
        f"xticklabel style={{/pgf/number format/fixed,/pgf/number format/precision={dec},/pgf/number format/fixed zerofill}}]"
    ]
    for r in refs:
        dash = "dashed" if r.get("dash", "5 4").startswith("5") else "dotted"
        o.append(
            f"\\addplot[cREF,{dash},thick,no marks] coordinates {{({r['x']},0.4) ({r['x']},{n + 0.6})}};"
        )
        o.append(f"\\addlegendentry{{{r['label'].replace('%', chr(92) + '%')}}}")
    for i, r in enumerate(rows):
        col = {"#0072B2": "cLLM", "#D55E00": "cLLMR", "#009E73": "cSCR", "#CC79A7": "cLLMB"}.get(
            r["color"], "black"
        )
        mk = TEX_MARK[r["marker"]]
        if r.get("hollow"):
            mk = "o" if mk == "*" else mk.replace("*", "")
        if r.get("lo") is not None:
            ep, em = r["hi"] - r["mean"], r["mean"] - r["lo"]
            o.append(
                f"\\addplot[{col},only marks,mark={mk},mark size=2.2,thick,error bars/.cd,x dir=both,x explicit,error bar style={{thick}}] "
                f"coordinates {{({r['mean']},{i + 1}) += ({ep:.5f},0) -= ({em:.5f},0)}};"
            )
        else:
            o.append(
                f"\\addplot[{col},only marks,mark={mk},mark size=2.2,thick] coordinates {{({r['mean']},{i + 1})}};"
            )
    o.append("\\end{axis}\\end{tikzpicture}")
    return "\n".join(o)
