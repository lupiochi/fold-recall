import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import blocks
import keys
from data import REPO
from figs import esc, minus, tex_color_defs

AUTHOR = "Luiz Felipe Piochi"
TITLE = "What does the language model actually add?"
SUBTITLE = "Controlled tests of recall versus reasoning when large language models meet protein questions"
DATE = "2026-12-10"
DOI = "10.5281/zenodo.25055978"

REFS = {
    "rumifold": dict(
        txt="Lu, Bau and Jin. RumiFold: Teaching an LLM to Natively Fold Proteins and Reason About Their Function. arXiv:2611.29444 (2026).",
        bib="@misc{rumifold,\n  author = {Lu, Kevin and Bau, David and Jin, Wengong},\n  title = {{RumiFold}: Teaching an {LLM} to Natively Fold Proteins and Reason About Their Function},\n  howpublished = {arXiv:2611.29444},\n  year = {2026}\n}",
    ),
    "lin2023": dict(
        txt="Lin et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. Science 379:1123-1130 (2023).",
        bib="@article{lin2023,\n  author = {Lin, Zeming and others},\n  title = {Evolutionary-scale prediction of atomic-level protein structure with a language model},\n  journal = {Science},\n  volume = {379},\n  pages = {1123--1130},\n  year = {2023}\n}",
    ),
    "olmo2": dict(
        txt="Team OLMo. 2 OLMo 2 Furious. arXiv:2501.00656 (2024).",
        bib="@misc{olmo2,\n  author = {{Team OLMo}},\n  title = {2 {OLMo} 2 Furious},\n  howpublished = {arXiv:2501.00656},\n  year = {2024}\n}",
    ),
    "lora": dict(
        txt="Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.",
        bib="@misc{lora,\n  author = {Hu, Edward J. and others},\n  title = {{LoRA}: Low-Rank Adaptation of Large Language Models},\n  howpublished = {arXiv:2106.09685}\n}",
    ),
    "jumper2021": dict(
        txt="Jumper et al. Highly accurate protein structure prediction with AlphaFold. Nature 596:583-589 (2021).",
        bib="@article{jumper2021,\n  author = {Jumper, John and others},\n  title = {Highly accurate protein structure prediction with {AlphaFold}},\n  journal = {Nature},\n  volume = {596},\n  pages = {583--589},\n  year = {2021}\n}",
    ),
    "afdb": dict(
        txt="Varadi et al. AlphaFold Protein Structure Database in 2024. Nucleic Acids Research 52:D368-D375 (2024).",
        bib="@article{afdb,\n  author = {Varadi, Mihaly and others},\n  title = {{AlphaFold} Protein Structure Database in 2024},\n  journal = {Nucleic Acids Research},\n  volume = {52},\n  pages = {D368--D375},\n  year = {2024}\n}",
    ),
    "tmscore": dict(
        txt="Zhang and Skolnick. Scoring function for automated assessment of protein structure template quality. Proteins 57:702-710 (2004).",
        bib="@article{tmscore,\n  author = {Zhang, Yang and Skolnick, Jeffrey},\n  title = {Scoring function for automated assessment of protein structure template quality},\n  journal = {Proteins},\n  volume = {57},\n  pages = {702--710},\n  year = {2004}\n}",
    ),
    "mmseqs2": dict(
        txt="Steinegger and Soeding. MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets. Nature Biotechnology 35:1026-1028 (2017).",
        bib='@article{mmseqs2,\n  author = {Steinegger, Martin and S{\\"o}ding, Johannes},\n  title = {{MMseqs2} enables sensitive protein sequence searching for the analysis of massive data sets},\n  journal = {Nature Biotechnology},\n  volume = {35},\n  pages = {1026--1028},\n  year = {2017}\n}',
    ),
    "tsuboyama2023": dict(
        txt="Tsuboyama et al. Mega-scale experimental analysis of protein folding stability in biology and design. Nature 620:434-444 (2023). doi:10.1038/s41586-023-06328-6.",
        bib="@article{tsuboyama2023,\n  author = {Tsuboyama, Kotaro and others},\n  title = {Mega-scale experimental analysis of protein folding stability in biology and design},\n  journal = {Nature},\n  volume = {620},\n  pages = {434--444},\n  year = {2023},\n  doi = {10.1038/s41586-023-06328-6}\n}",
    ),
    "wu2025": dict(
        txt="Wu et al. Rethinking Text-based Protein Understanding: Retrieval or LLM? EMNLP 2025. arXiv:2505.20354.",
        bib="@inproceedings{wu2025,\n  author = {Wu, Juntong and Liu, Zijing and Cao, He and Li, Hao and Feng, Bin and Shu, Zishan and Yu, Ke and Yuan, Li and Li, Yu},\n  title = {Rethinking Text-based Protein Understanding: Retrieval or {LLM}?},\n  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)},\n  year = {2025},\n  note = {arXiv:2505.20354}\n}",
    ),
    "nanofold": dict(
        txt="Hayduk and Ramesh. NanoFold: Designing Reproducible Protein Structure Benchmarks through Principled Sampling. arXiv:2612.09436 (2026).",
        bib="@misc{nanofold,\n  author = {Hayduk, Chris and Ramesh, Krithik},\n  title = {{NanoFold}: Designing Reproducible Protein Structure Benchmarks through Principled Sampling},\n  howpublished = {arXiv:2612.09436},\n  year = {2026}\n}",
    ),
}

BIBTEX_ME = f"""@techreport{{foldrecall2026,
  author      = {{{AUTHOR}}},
  title       = {{What does the language model actually add? Controlled tests of recall versus reasoning when large language models meet protein questions}},
  year        = {{2026}},
  month       = dec,
  doi         = {{{DOI}}}
}}"""

USED_KEYS = []
CITE_ORDER = []
FIG_NO = {}
TAB_NO = {}


def val(key):
    if key not in keys.K:
        raise KeyError(key)
    if key not in USED_KEYS:
        USED_KEYS.append(key)
    return keys.K[key][0]


# ---------------------------------------------------------------- escaping
def tex_escape(s):
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in (
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ):
        s = s.replace(a, b)
    s = s.replace(">=", "$\\geq$").replace("<=", "$\\leq$")
    s = re.sub(r"<(?=\S)", "$<$", s)
    s = re.sub(r">(?=\S)", "$>$", s)
    s = s.replace("<", "$<$").replace(">", "$>$")
    return s


def tex_val(s):
    s = tex_escape(s)
    s = re.sub(
        r"[0-9a-f]{32,}",
        lambda m: (
            "\\texttt{"
            + "\\allowbreak{}".join(m.group(0)[i : i + 12] for i in range(0, len(m.group(0)), 12))
            + "}"
        ),
        s,
    )
    return re.sub(r"(?<![\w.])-(?=\d)", "$-$", s)


def html_val(s):
    return minus(esc(s))


def quotes_html(s):
    return re.sub(r'"([^"]*)"', "“\\1”", s)


def quotes_tex(s):
    return re.sub(r'"([^"]*)"', "``\\1''", s)


TOKEN = re.compile(
    r"\{\{(\w+)\}\}|\[\[REF:(\w+)\]\]|\[@([\w,]+)\]|`([^`]+)`|\*\*(.+?)\*\*|\*([^*\s][^*]*?)\*|\[([^\]\[]+)\]\(([^)\s]+)\)"
)


def inline(text, target):
    out = []
    pos = 0
    for m in TOKEN.finditer(text):
        plain = text[pos : m.start()]
        out.append(
            quotes_html(esc(plain)) if target == "html" else tex_escape(quotes_tex(plain)).replace("``", "``")
        )
        pos = m.end()
        if m.group(1):
            v = val(m.group(1))
            out.append(html_val(v) if target == "html" else tex_val(v))
        elif m.group(2):
            ref = m.group(2)
            if target == "html":
                kind, no = ("Figure", FIG_NO[ref]) if ref in FIG_NO else ("Table", TAB_NO[ref])
                out.append(f'<a href="#{ref}">{kind} {no}</a>')
            else:
                out.append(
                    f"{'Figure' if ref in FIG_NO else 'Table'}~\\ref{{{'fig' if ref in FIG_NO else 'tab'}:{ref}}}"
                )
        elif m.group(3):
            ids = m.group(3).split(",")
            for i in ids:
                if i not in CITE_ORDER:
                    CITE_ORDER.append(i)
            if target == "html":
                out.append(
                    "[" + ", ".join(f'<a href="#ref-{i}">{CITE_ORDER.index(i) + 1}</a>' for i in ids) + "]"
                )
            else:
                out.append("\\cite{" + ",".join(ids) + "}")
        elif m.group(4):
            c = m.group(4)
            out.append(f"<code>{esc(c)}</code>" if target == "html" else "\\path{" + c + "}")
        elif m.group(5):
            inner = inline(m.group(5), target)
            out.append(f"<strong>{inner}</strong>" if target == "html" else f"\\textbf{{{inner}}}")
        elif m.group(6):
            inner = inline(m.group(6), target)
            out.append(f"<em>{inner}</em>" if target == "html" else f"\\emph{{{inner}}}")
        elif m.group(7):
            inner = inline(m.group(7), target)
            out.append(f'<a href="{m.group(8)}">{inner}</a>' if target == "html" else inner)
    tail = text[pos:]
    out.append(quotes_html(esc(tail)) if target == "html" else tex_escape(quotes_tex(tail)))
    return "".join(out)


# fix: tex quotes survive escaping (the `` and '' contain no special characters)


# ---------------------------------------------------------------- blocks
def render_table(b, target):
    hdr, rows, align = b["header"], b["rows"], b["align"]
    if target == "html":
        o = [
            f'<div class="tablewrap" id="{b["id"]}"><table>',
            f"<caption><strong>Table {TAB_NO[b['id']]}.</strong> {inline_plain(b['caption'], 'html')}</caption>",
            "<thead><tr>",
        ]
        for h in hdr:
            o.append(f'<th scope="col">{html_val(h)}</th>')
        o.append("</tr></thead><tbody>")
        for r in rows:
            o.append(
                "<tr>"
                + "".join(
                    (f'<th scope="row">{html_val(c)}</th>' if i == 0 else f"<td>{html_val(c)}</td>")
                    for i, c in enumerate(r)
                )
                + "</tr>"
            )
        o.append("</tbody></table>")
        if b.get("note"):
            o.append(f'<p class="note">{inline_plain(b["note"], "html")}</p>')
        o.append("</div>")
        return "\n".join(o)
    # use tabularx-free approach: l/r columns, with p for wrapped text
    spec = ""
    if b.get("colw"):
        spec = "".join(f"p{{{w}}}" if w else "l" for w in b["colw"])
    for i, a in enumerate(align if not b.get("colw") else []):
        if a == "l" and b.get("wide") and i > 0 and max(len(r[i]) for r in rows) > 34:
            spec += (
                "p{" + ("3.5cm" if len(hdr) <= 4 else "4.4cm" if len(hdr) == 7 and i == 1 else "3.2cm") + "}"
            )
        else:
            spec += a if a in "lr" else "l"
    o = [
        "\\begin{table}[!htbp]\\centering",
        f"\\caption{{{inline_plain(b['caption'], 'tex')}}}\\label{{tab:{b['id']}}}",
        "\\footnotesize" if b.get("wide") else "\\small",
    ]
    if b.get("wide") and len(hdr) >= 6:
        o.append("\\resizebox{\\linewidth}{!}{%")
    o.append(f"\\begin{{tabular}}{{{spec}}}\\toprule")
    o.append(" & ".join(tex_val(h) for h in hdr) + " \\\\ \\midrule")
    for r in rows:
        o.append(" & ".join(tex_val(c) for c in r) + " \\\\")
    o.append("\\bottomrule\\end{tabular}")
    if b.get("wide") and len(hdr) >= 6:
        o.append("}")
    if b.get("note"):
        o.append(f"\\par\\smallskip\\noindent{{\\footnotesize {inline_plain(b['note'], 'tex')}}}")
    o.append("\\end{table}")
    return "\n".join(o)


def inline_plain(text, target):
    return inline(text, target)


def render_figure(b, target):
    t = b["tab"]
    if target == "html":
        o = [
            f'<figure id="{b["id"]}">',
            f'<div class="svgwrap">{b["svg"]}</div>',
            f"<figcaption><strong>Figure {FIG_NO[b['id']]}.</strong> {inline_plain(b['caption'], 'html')}</figcaption>",
            '<div class="tablewrap small"><table>',
            "<thead><tr>",
        ]
        for h in t["header"]:
            o.append(f'<th scope="col">{html_val(h)}</th>')
        o.append("</tr></thead><tbody>")
        for r in t["rows"]:
            o.append(
                "<tr>"
                + "".join(
                    (f'<th scope="row">{html_val(c)}</th>' if i == 0 else f"<td>{html_val(c)}</td>")
                    for i, c in enumerate(r)
                )
                + "</tr>"
            )
        o.append("</tbody></table></div></figure>")
        return "\n".join(o)
    # tex: figure with the pgfplots chart; the numbers table follows as a compact table
    o = [
        "\\begin{figure}[!htbp]\\centering",
        b["tex"],
        f"\\caption{{{inline_plain(b['caption'], 'tex')}}}\\label{{fig:{b['id']}}}",
        "\\end{figure}",
    ]
    if b["id"] not in ("strata", "part1"):
        return "\n".join(o)
    spec = "".join(("l" if i == 0 or t["align"][i] == "l" else "r") for i in range(len(t["header"])))
    if len(t["header"]) >= 5 and any(len(c) > 14 for r in t["rows"] for c in r[1:]):
        wide = True
    else:
        wide = False
    o.append("\\begin{table}[!htbp]\\centering\\footnotesize")
    if wide:
        o.append("\\resizebox{\\linewidth}{!}{%")
    o.append(f"\\begin{{tabular}}{{{spec}}}\\toprule")
    o.append(" & ".join(tex_val(h) for h in t["header"]) + " \\\\ \\midrule")
    for r in t["rows"]:
        o.append(" & ".join(tex_val(c) for c in r) + " \\\\")
    o.append("\\bottomrule\\end{tabular}")
    if wide:
        o.append("}")
    o.append(f"\\caption{{Numbers behind Figure~\\ref{{fig:{b['id']}}}.}}\\end{{table}}")
    return "\n".join(o)


DIAGRAM_HTML = """<figure id="lmfold-diagram"><div class="svgwrap">
<svg viewBox="0 0 680 400" role="img" aria-labelledby="dg-t dg-d" font-family="system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif" font-size="13" class="chart">
<title id="dg-t">LMFold: from a sequence to backbone coordinates</title>
<desc id="dg-d">Six boxes in a vertical chain: sequence, frozen ESM-2 650M, trained bridge, OLMo-2 7B with LoRA read in two bidirectional passes, a linear frame head, and backbone coordinates with the loss. Arrows point downward. The ESM-2 box is frozen; the bridge, LoRA, gate and head are trained.</desc>
<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#57606a"/></marker></defs>
<g stroke="#57606a" stroke-width="1.5" fill="none" marker-end="url(#ah)">
<line x1="250" y1="46" x2="250" y2="64"/><line x1="250" y1="110" x2="250" y2="128"/><line x1="250" y1="174" x2="250" y2="192"/>
<line x1="250" y1="238" x2="250" y2="256"/><line x1="250" y1="302" x2="250" y2="320"/>
</g>
<g stroke="#8b949e" stroke-width="1.2">
<rect x="100" y="8" width="300" height="38" rx="5" fill="#ffffff"/>
<rect x="100" y="66" width="300" height="44" rx="5" fill="#eef0f2"/>
<rect x="100" y="130" width="300" height="44" rx="5" fill="#dbeafe"/>
<rect x="100" y="194" width="300" height="44" rx="5" fill="#dbeafe"/>
<rect x="100" y="258" width="300" height="44" rx="5" fill="#dbeafe"/>
<rect x="100" y="322" width="300" height="60" rx="5" fill="#ffffff"/>
</g>
<g fill="#1f2328" text-anchor="middle">
<text x="250" y="31">amino-acid sequence (letters only)</text>
<text x="250" y="86">ESM-2 650M, last layer</text><text x="250" y="102" font-size="11.5" fill="#57606a">one vector per residue</text>
<text x="250" y="150">bridge</text><text x="250" y="166" font-size="11.5" fill="#57606a">replaces the residue token embedding</text>
<text x="250" y="214">OLMo-2 7B, LoRA r64</text><text x="250" y="230" font-size="11.5" fill="#57606a">bidirectional mask, two passes, recycled</text>
<text x="250" y="278">linear frame head</text><text x="250" y="294" font-size="11.5" fill="#57606a">9 numbers per residue</text>
<text x="250" y="344">backbone N, CA, C</text><text x="250" y="361" font-size="11.5" fill="#57606a">loss: FAPE + bond + clash</text>
</g>
<g fill="#1f2328" font-size="12">
<text x="416" y="92" font-weight="600">frozen</text>
<text x="416" y="156" font-weight="600">trained</text>
<text x="416" y="220" font-weight="600">LoRA trained, base frozen</text>
<text x="416" y="284" font-weight="600">trained</text>
</g>
</svg></div>
<figcaption><strong>Figure 0.</strong> The LMFold trunk. Only the sequence enters: no alignment, no template, no retrieved structure. Pale blue boxes carry trained parameters.</figcaption></figure>"""

DIAGRAM_TEX = """\\begin{figure}[!htbp]\\centering
\\begin{tikzpicture}[node distance=0.28cm,box/.style={draw,rounded corners=2pt,text width=2.15cm,minimum height=1.5cm,align=center,font=\\scriptsize,inner sep=2pt},
 tr/.style={box,fill=blue!8},fr/.style={box,fill=gray!12},>=stealth]
\\node[box] (a) {amino-acid sequence (letters only)};
\\node[fr,right=of a] (b) {ESM-2 650M, last layer (frozen)};
\\node[tr,right=of b] (c) {bridge (trained), replaces the residue token embedding};
\\node[tr,right=of c] (d) {OLMo-2 7B, LoRA r64, bidirectional, two passes};
\\node[tr,right=of d] (e) {linear frame head, 9 numbers per residue};
\\node[box,right=of e] (f) {backbone N, CA, C; loss FAPE + bond + clash};
\\foreach \\u/\\v in {a/b,b/c,c/d,d/e,e/f} \\draw[->] (\\u) -- (\\v);
\\end{tikzpicture}
\\caption{The LMFold trunk. Only the sequence enters: no alignment, no template, no retrieved structure. Shaded boxes carry trained parameters; the ESM-2 box is frozen.}\\label{fig:diagram}
\\end{figure}"""


def render_content(raw, target):
    """Parse the mini-markup into HTML or TeX."""
    lines = raw.split("\n")
    out = []
    para = []
    bullets = []
    mode = None  # None, 'HTML', 'TEX' blocks

    def flush_para():
        if para:
            t = " ".join(para)
            out.append(f"<p>{inline(t, 'html')}</p>" if target == "html" else inline(t, "tex") + "\n")
            para.clear()

    def flush_bul():
        if bullets:
            if target == "html":
                out.append("<ul>" + "".join(f"<li>{inline(b, 'html')}</li>" for b in bullets) + "</ul>")
            else:
                out.append(
                    "\\begin{itemize}\\itemsep0pt\n"
                    + "\n".join(f"\\item {inline(b, 'tex')}" for b in bullets)
                    + "\n\\end{itemize}\n"
                )
            bullets.clear()

    for ln in lines:
        s = ln.rstrip()
        if s.startswith("%%"):
            flush_para()
            flush_bul()
            tag = s[2:]
            mode = None if tag == "END" else tag
            continue
        if mode == "HTML" and target != "html":
            continue
        if mode == "TEX" and target != "tex":
            continue
        if not s.strip():
            flush_para()
            flush_bul()
            continue
        m = re.match(r"^(#{2,3}) (.+?)(?: \{#(\w+)\})?$", s)
        if m:
            flush_para()
            flush_bul()
            lvl, title, ident = m.group(1), m.group(2), m.group(3)
            if target == "html":
                tag = "h2" if lvl == "##" else "h3"
                out.append(
                    f"<{tag}{f' id={chr(34)}{ident}{chr(34)}' if ident else ''}>{inline(title, 'html')}</{tag}>"
                )
            else:
                cmd = "section" if lvl == "##" else "subsection"
                out.append(
                    f"\\{cmd}{{{inline(title, 'tex')}}}" + (f"\\label{{sec:{ident}}}" if ident else "")
                )
            continue
        m = re.match(r"^\[\[(FIG|TABLE|DIAGRAM|BIBTEX):?(\w*)\]\]$", s)
        if m:
            flush_para()
            flush_bul()
            kind, name = m.group(1), m.group(2)
            if kind == "DIAGRAM":
                out.append(
                    DIAGRAM_HTML.replace("Figure 0.", "Figure " + str(FIG_NO["lmfold_diagram"]) + ".")
                    if target == "html"
                    else DIAGRAM_TEX
                )
            elif kind == "BIBTEX":
                out.append(f'<pre class="bibtex" tabindex="0">{esc(BIBTEX_ME)}</pre>')
            else:
                b = blocks.BLOCKS[name]
                out.append(render_figure(b, target) if kind == "FIG" else render_table(b, target))
            continue
        if s.startswith("- "):
            flush_para()
            bullets.append(s[2:])
            continue
        if bullets and ln.startswith("  "):
            bullets[-1] += " " + s.strip()
            continue
        flush_bul()
        para.append(s)
    flush_para()
    flush_bul()
    return "\n".join(out)


def number_blocks(raw):
    f = t = 0
    for m in re.finditer(r"\[\[(FIG|TABLE|DIAGRAM):?(\w*)\]\]", raw):
        kind, name = m.group(1), m.group(2)
        if kind == "FIG":
            f += 1
            FIG_NO[name] = f
        elif kind == "DIAGRAM":
            f += 1
            FIG_NO["lmfold_diagram"] = f
        else:
            t += 1
            TAB_NO[name] = t


raw = (pathlib.Path(__file__).parent / "content.txt").read_text()
number_blocks(raw)


# ------------------------------------------------------------------ HTML
def html_page():
    """The landing page: a short, animated page built from page/template.html (see site_page.py). The long-form text is the report."""
    import site_page

    return site_page.render(val)


# ------------------------------------------------------------------ TeX
def tex_doc():
    body = render_content(raw, "tex")
    abstract = (
        f"We ask what a pretrained language model adds when it is given a protein structure task, and we test it with controls. "
        f"A frozen ESM-2 650M encoder feeds OLMo-2 7B with LoRA and a frame head (LMFold). "
        f"On {val('n_le30_chains')} test chains with no detectable training relative above 30\\% identity, the pretrained model reaches TM-score {tex_val(val('llm'))} "
        f"and the same network with random initial weights {tex_val(val('r'))} (difference {tex_val(val('p1'))}, {tex_escape(val('p1_rel'))} relative, consistent but modest). "
        f"One seed per arm. The lead shrinks during training. LMFold is far below ESMFold ({tex_val(val('esmf'))})."
    )
    pre = (
        r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=1.9cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{url}
\usepackage{tikz}
\usetikzlibrary{positioning}
\usepackage{pgfplots}
\pgfplotsset{compat=1.16}
\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=black,pdftitle={What does the language model actually add? Controlled tests of recall versus reasoning when large language models meet protein questions},pdfauthor={Luiz Felipe Piochi}]{hyperref}
\urlstyle{tt}
\setlength{\parskip}{0.3em}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}\setlength{\floatsep}{8pt plus 2pt minus 2pt}\setlength{\intextsep}{8pt plus 2pt minus 2pt}
\setlength{\parindent}{0pt}
\linespread{0.95}
\title{What does the language model actually add?\\[0.3em]\large Controlled tests of recall versus reasoning when large language models meet protein questions}
\author{Luiz Felipe Piochi}
\date{10 December 2026\\[0.4em]\small DOI \url{10.5281/zenodo.25055978}\\\url{https://github.com/lupiochi/fold-recall} \quad \url{https://luizpiochi.com/fold-recall/}}
"""
        + tex_color_defs()
        + r"""
\begin{document}
\maketitle
\begin{abstract}
"""
        + abstract
        + r"""
\end{abstract}
"""
    )
    post = r"""
\bibliographystyle{plain}
{\footnotesize\bibliography{refs}}
\end{document}
"""
    return pre + body + post


def refs_bib():
    return "\n\n".join(REFS[i]["bib"] for i in REFS) + "\n"


# ------------------------------------------------------------------ NUMBERS.md
STATIC = [
    (
        "0.02 (registered minimum for 'text pretraining helps')",
        "PROTOCOL.md line 1418 (Amendment 6 readings: 'at least 0.02 TM')",
    ),
    (
        "p at most 5e-6 (sign-flip floor), 10,000 bootstrap draws, 200,000 sign-flips",
        "PROTOCOL.md lines 1418 and 1591",
    ),
    (
        "30 to 256 residues; validation from 2024; test released from 2025-01-01; 6 epochs; seed 20261209",
        "PROTOCOL.md lines 1414-1416 (Amendment 6), 1429",
    ),
    (
        "LoRA rank 64; 12-layer, width-1024 from-scratch trunk; learning rates 1e-4, 3e-4, 1e-3 (1e-4 chosen)",
        "PROTOCOL.md lines 1412-1414 and 1556-1561",
    ),
    (
        "E at most 1e-3 (MMseqs2 search for relatives; strict 30% rule); 30 aligned residues",
        "PROTOCOL.md line 1444 (Amendment 6b)",
    ),
    (
        "3x pool (100,551 / 33,372 = 3.01); 6,391; 14,916 steps (arms table)",
        "derived from PROTOCOL.md lines 1414, 1429, 1462",
    ),
    (
        "12-epoch extension (Amendment 8): registered 10 Dec 09:10, withdrawn 09:27; Amendment 7 cancelled; SC6 not run",
        "PROTOCOL.md lines 1522, 1538, 1548 and 1504",
    ),
    (
        "Dates 9 and 10 December 2026 (registrations, cancellation, withdrawal, results)",
        "PROTOCOL.md entries dated 2026-12-09 and 2026-12-10",
    ),
    (
        "Chance 0.5 for a matched pair (scoring 1 / 0.5 / 0)",
        "PROTOCOL.md section 5; results/tables/b2_accuracy.csv (ties score 0.5)",
    ),
    (
        "100 test domains; Holm p 1.0 and 'every interval spanning zero' for the corpus test; 4.6-trillion wording replaced by key corpus_tokens",
        "PROTOCOL.md lines 395-407 (measurement C result)",
    ),
    ("Nine open-weight models", "PROTOCOL.md line 526 (arm O: 'All nine models')"),
    ("Spearman 'Holm p 1.0'", "results/tables/sc_3_link.csv column p_holm, rows metric p_l5"),
    ("Two passes; nine numbers per residue", "PROTOCOL.md line 1412"),
    ("46 GB L40S card or 96 GB card, one GPU per arm", "PROTOCOL.md lines 1377-1378 (Clarification 7)"),
    (
        "Router gain comes from chains with a hit (novel stratum has no hit to route)",
        "results/p3/routing.csv: row split test, stratum novel, n_with_hit column",
    ),
    ("P4-LLM-B stop rule judged after epoch 1 instead of epoch 2", "PROTOCOL.md line 1470 (deviation (b))"),
    (
        "Hash table entries (d020, d022, d024, d027) and file counts 203, 207, 210, 211",
        "PROTOCOL.md lines 1424, 1467, 1490, 1575",
    ),
    (
        "'257 + 90 = 347' chains in the two lowest strata",
        "results/tables/p4_final/p4_summary.csv, subsets 'stratum novel' (257) and 'stratum <30%' (90), column n_pairs; sum derived",
    ),
    ("'0.0075' is key b_val_gap; '1.5e-5' Holm bound", "PROTOCOL.md lines 1569 and 1591"),
]


PAGE_STATIC = [
    (
        "7-billion-parameter; 'about 7 B' in the LoRA card; the sliver in that card is drawn at 182.0 M of about 7 B (an illustration, no percentage is printed)",
        "OLMo-2-1124-7B (model name); 182.0 M is the key trainable",
    ),
    (
        "Two tools; three retrievers (MMseqs2, 3-mer index, dense); four endpoints (/health /tools /profile /judge); four agent nodes (guard, model, tools, finalize); nine numbers per residue",
        "src/foldrecall/mcp_server.py (two tool registrations), retrieval.py, service.py (four routes), agent.py (_build), PROTOCOL.md line 1412",
    ),
    (
        "Epochs 1 to 6 in Figure 1 and Figure 4; 12-layer trunk; 3x pool; rank 64; two passes",
        "same sources as the rows above (6 epochs, 12-layer from-scratch trunk, 3x pool, LoRA rank 64, two passes)",
    ),
    (
        "The 25th, 50th and 75th percentile examples (gallery)",
        "scripts rendering site/media (selection rule printed under the gallery, read from site/media/gallery.json)",
    ),
    (
        "The report page count (see paper/report/fold_recall_report.pdf)",
        "page count of paper/report/fold_recall_report.pdf after the build",
    ),
    ("10 December 2026", "date of the report and of the page build"),
]


def numbers_md():
    import site_page

    o = [
        "# Numbers on `index.html`",
        "",
        "Every number the page shows, with the file and row it comes from. Paths are relative to the repository root. "
        "The page is short; the long-form text, tables and figures are in the report (`fold_recall_report.pdf`), and its numbers are listed here too when the page shares them. "
        "A is every number built from a key: the key is the name used when the page was built, the page script draws its charts from the same keys. "
        "B is the recorded agent episode. C is fixed numbers quoted in prose or in diagrams. "
        "D is the per-example values read from the rendered media files: these are captions of the examples shown, not table numbers.",
        "",
        "## A. Numbers built from keys",
        "",
        "| key | shown as | source |",
        "|---|---|---|",
    ]
    for k in USED_KEYS:
        v, s = keys.K[k]
        o.append(f"| `{k}` | {v} | {s} |")
    o += [
        "",
        "## B. Recorded agent episode (Figure 5)",
        "",
        "The messages, tool calls, tool results and the answer in the trace are the recorded text of `demo/episode_broken.json`, copied through `site/data.js` (`pair.broken`) without change; "
        "the answer is cut after its first paragraph. Numbers inside that text (for example the pLDDT, the log-likelihoods, p_fold) are part of the recording. "
        "The numbers around it (tokens, cost, caps, turn limit, p_fold of the pair, stability) are the keys `ag_*` in section A.",
    ]
    o += ["", "## C. Fixed numbers quoted in prose or diagrams", "", "| number | source |", "|---|---|"]
    for a, s in STATIC + PAGE_STATIC:
        o.append(f"| {a} | {s} |")
    o += [
        "",
        "## D. Per-example values from the media files (example captions, not table numbers)",
        "",
        "| file | what was read |",
        "|---|---|",
    ]
    for f_, what in site_page.MEDIA_NOTES:
        o.append(f"| `site/{f_}` | {what} |")
    if not site_page.MEDIA_NOTES:
        o.append("| (none) | the media files were not present when the page was built |")
    for m in site_page.MISSING:
        o.append(f"| `site/media/{m}` | missing at build time: a placeholder block was shown |")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    html = html_page()
    tex = tex_doc()
    out_site = REPO / "site"
    out_rep = REPO / "paper" / "report"
    out_rep.mkdir(parents=True, exist_ok=True)
    (out_site / "index.html").write_text(html)
    (out_rep / "fold_recall_report.tex").write_text(tex)
    (out_rep / "refs.bib").write_text(refs_bib())
    (out_site / "NUMBERS.md").write_text(numbers_md())
    print("html", len(html), "tex", len(tex), "keys used", len(USED_KEYS), "cited", CITE_ORDER)
