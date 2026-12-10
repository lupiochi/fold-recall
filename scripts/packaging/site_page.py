"""The project landing page (site/index.html): fills page/template.html with number keys, media JSON and the recorded agent episode.

Every number comes from keys.py through the `val` function passed in by gen.py (so site/NUMBERS.md can trace it). The only
numbers that do not are the per-example values read from site/media/*.json; they are captions of the rendered examples and are
listed separately in NUMBERS.md (section D). A media file that does not exist yet is replaced by a grey placeholder block and a
`MEDIA MISSING: <file>` line is printed, so a later rebuild picks the real file up with no code change.
"""

import json
import os
import pathlib
import re

from data import REPO
from figs import esc, minus

PAGE_DIR = pathlib.Path(__file__).parent / "page"
MEDIA = pathlib.Path(os.environ.get("FOLDRECALL_MEDIA_DIR", REPO / "site" / "media"))

MEDIA_NOTES = []  # (file, what was read) lines for NUMBERS.md section D
MISSING = []

# the one sentence the agent arm changes in the registered prompt (quoted in site/app.js, step "question")
AGENT_SENTENCE = "Answer from your own knowledge and reasoning; two tools are available and you may use them."


def have(name):
    ok = (MEDIA / name).is_file()
    if not ok and name not in MISSING:
        MISSING.append(name)
        print(f"MEDIA MISSING: {name}")
    return ok


def read_json(name):
    if not have(name):
        return None
    try:
        data = json.loads((MEDIA / name).read_text(encoding="utf-8"))
    except Exception as exc:  # a broken file is reported, never fatal
        print(f"MEDIA UNREADABLE: {name}: {exc}")
        return None
    top = sorted(data.keys()) if isinstance(data, dict) else f"list of {len(data)}"
    print(f"media found: {name}: {top}")
    return data


def first_num(x, prefer=("P4-LLM",)):
    """A TM value from a number, or from a dict of arms (prefer the main arm)."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    if isinstance(x, dict):
        for k in prefer:
            if isinstance(x.get(k), (int, float)):
                return float(x[k])
        for v in x.values():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    return None


def short_rule(rule, pct=True):
    """The selection rule of the media files, reduced to its facts; the full text is used if it does not parse."""
    m = re.search(
        r"the (\d+) (validation|test) chains.*?the (\d+) that are (\d+) to (\d+) residues long were sorted by the TM-score of ([\w-]+)",
        rule,
    )
    if not m:
        return rule
    p = re.search(r"this is the (\w+) percentile", rule)
    head = (
        f"{p.group(1)} percentile of {m.group(3)} {m.group(2)} chains"
        if (pct and p)
        else f"{m.group(3)} {m.group(2)} chains"
    )
    return f"{head} of {m.group(4)} to {m.group(5)} residues sorted by TM-score; fixed in advance"


def pending(name, aspect="1440/480"):
    return f'<div class="pending" style="aspect-ratio:{aspect}">media pending: {esc(name)}</div>'


def video(vid_id, stem, label):
    if not have(stem + ".mp4"):
        return pending(stem + ".mp4")
    poster = f' poster="media/{stem}.png"' if have(stem + ".png") else ""
    return (
        f'<video id="{vid_id}" autoplay muted loop playsinline preload="auto"{poster} aria-label="{esc(label)}">'
        f'<source src="media/{stem}.mp4" type="video/mp4"></video>'
    )


# ------------------------------------------------------------------ media-derived pieces
def learn_block():
    j = read_json("learn.json")
    info = {
        "seq": "",
        "len": "sequence pending",
        "panels": ["Experimental", "Text-pretrained", "Random-initialised"],
        "data": None,
    }
    if isinstance(j, dict):
        names = j.get("panels")
        if isinstance(names, list) and len(names) == 3:
            info["panels"] = [str(n) for n in names]
        seq = j.get("sequence") or ""
        info["seq"] = str(seq)
        n = j.get("length") or (len(seq) if seq else None)
        info["len"] = f"· {n} residues" if n else ""
        eps = []
        for i, e in enumerate(j.get("epochs") or []):
            tm = e.get("tm") if isinstance(e.get("tm"), dict) else {}
            a = tm.get("P4-LLM")
            b = tm.get("P4-LLM-R")
            if a is None or b is None:
                vals = [v for v in tm.values() if isinstance(v, (int, float))]
                a, b = (vals + [None, None])[:2] if a is None and b is None else (a, b)
            t0 = e.get("t_hold_start", e.get("t0", 0))
            eps.append(
                {
                    "epoch": e.get("epoch", i + 1),
                    "t0": t0,
                    "t1": e.get("t_hold_end", e.get("t1", t0)),
                    "a": a,
                    "b": b,
                }
            )
        info["chain"] = j.get("chain")
        info["rule"] = str(j.get("rule") or "")
        info["data"] = {
            "chain": j.get("chain"),
            "length": n,
            "duration": j.get("duration"),
            "sequence": info["seq"],
            "epochs": eps,
        }
        MEDIA_NOTES.append(
            (
                "media/learn.json",
                f"chain {j.get('chain')}, {n} residues, rule: {j.get('rule')}; {len(eps)} epochs with TM of P4-LLM and P4-LLM-R: "
                + "; ".join(f"epoch {e['epoch']}: {e['a']} vs {e['b']}" for e in eps),
            )
        )
        print(f"  learn: {len(eps)} epochs, sequence length {len(info['seq'])}, panels {info['panels']}")
    return info


def hero_html(info):
    nice = {"P4-LLM": "Text-pretrained \u00b7 P4-LLM", "P4-LLM-R": "Random-initialised \u00b7 P4-LLM-R"}
    panels = "".join(f"<span>{esc(nice.get(n, n[:1].upper() + n[1:]))}</span>" for n in info["panels"])
    vid = video(
        "learn-video",
        "learn",
        "Three structure panels over training epochs 1 to 6: experimental, text-pretrained, random-initialised",
    )
    return panels, vid


def shuffle_block():
    j = read_json("shuffle.json")
    vid = video(
        "shuffle-video",
        "shuffle",
        "Experimental structure, prediction from the real sequence, prediction from the shuffled sequence",
    )
    tmr = tms = None
    cap = "Experimental structure, prediction from the real sequence, and prediction from the same residues shuffled."
    if isinstance(j, dict):
        tm = j.get("tm") if isinstance(j.get("tm"), dict) else {}
        for k, v in tm.items():
            if not isinstance(v, (int, float)):
                continue
            if re.search(r"shuf|scram", k, re.I):
                tms = float(v)
            elif tmr is None:
                tmr = float(v)
        if tms is None and len(tm) >= 2:  # no recognisable name: the lower value is taken as the shuffled one
            vals = sorted(float(v) for v in tm.values() if isinstance(v, (int, float)))
            tms, tmr = vals[0], vals[-1]
        MEDIA_NOTES.append(
            (
                "media/shuffle.json",
                f"chain {j.get('chain')}, {j.get('length')} residues, rule: {j.get('rule')}; TM values {tm}",
            )
        )
        bits = []
        if j.get("chain"):
            bits.append(
                ("Test chain " if str(j["chain"]).startswith("test") else "Chain ")
                + f"{esc(str(j['chain']))}"
                + (f", {esc(str(j['length']))} residues" if j.get("length") else "")
            )
        if tmr is not None and tms is not None:
            bits.append(f"TM-score {tmr:.2f} real, {tms:.2f} shuffled")
        if j.get("rule"):
            bits.append("Selection " + esc(short_rule(str(j["rule"])).rstrip(". ")))
        if bits:
            cap = ". ".join(bits) + "."
        print(f"  shuffle: tm {tm}")
    labs = [
        ("Experimental", ""),
        ("Real sequence", f"TM {tmr:.2f}" if tmr is not None else ""),
        ("Shuffled residues", f"TM {tms:.2f}" if tms is not None else ""),
    ]
    head = (
        '<div class="vidhead">'
        + "".join(f"<span>{esc(n)}" + (f"<small>{esc(t)}</small>" if t else "") + "</span>" for n, t in labs)
        + "</div>"
    )
    return head + f'<div class="vidframe">{vid}</div>', f"<b>Figure 3.</b> {cap}"


def gallery_block():
    j = read_json("gallery.json")
    entries = []
    if isinstance(j, list):
        entries = [e for e in j if isinstance(e, dict)]
    elif isinstance(j, dict):
        for v in j.values():
            if isinstance(v, list) and v and all(isinstance(e, dict) for e in v):
                entries = v
        if not entries:
            entries = [v for v in j.values() if isinstance(v, dict)]
    split = str(j.get("split") or "") if isinstance(j, dict) else ""
    rule = ""
    out = []
    for i, (stem, label) in enumerate(
        (
            ("gallery_q25", "25th percentile"),
            ("gallery_q50", "50th percentile"),
            ("gallery_q75", "75th percentile"),
        )
    ):
        e = entries[i] if i < len(entries) else {}
        if e.get("percentile"):
            label = f"{e['percentile']} percentile"
        rule = rule or str(e.get("rule") or "")
        if have(stem + ".png"):
            img = f'<img src="media/{stem}.png" alt="{esc(label)}: experimental structure left, prediction right" loading="lazy">'
        else:
            img = pending(stem + ".png", "16/9")
        tm = first_num(e.get("tm"))
        bits = [f"<b>{label}</b>"]
        if e.get("chain"):
            bits.append(esc(str(e["chain"])) + (f", {esc(str(e['length']))} aa" if e.get("length") else ""))
        if tm is not None:
            bits.append(f"TM {tm:.2f}")
        out.append(f"<figure>{img}<figcaption>{' &middot; '.join(bits)}</figcaption></figure>")
        if e:
            MEDIA_NOTES.append(
                (
                    f"media/gallery.json (entry {i + 1})",
                    f"{label}: chain {e.get('chain')}, {e.get('length')} residues, TM {e.get('tm')}, rank {e.get('rank')} of {e.get('n')}",
                )
            )
    common = short_rule(
        rule, pct=False
    )  # the rule is the same for the three; the percentile and rank are per entry
    kind = f"{split} " if split else ""
    intro = f"{kind.capitalize()}chains at the 25th, 50th and 75th percentile of the model\u2019s score. Experimental left, prediction right."
    print(f"  gallery: {len(entries)} entries, split {split!r}")
    return "".join(out), (esc(common) if common else ""), intro, entries


# ------------------------------------------------------------------ static diagrams
def _box(x, y, w, h, name, fil, lines, cls=""):
    o = [
        f'<rect class="bx {cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="4"/>',
        f'<text class="t1" x="{x + 14}" y="{y + 25}">{esc(name)}</text>',
        f'<text class="t2" x="{x + 14}" y="{y + 43}">{esc(fil)}</text>',
    ]
    for i, ln in enumerate(lines):
        o.append(f'<text class="t3" x="{x + 14}" y="{y + 63 + 15 * i}">{esc(ln)}</text>')
    return "".join(o)


def map_svg():
    b = []
    b.append('<text class="band" x="0" y="16">Agent and serving</text>')
    b.append(_box(0, 91, 120, 88, "Sequence", "input", ["letters only"]))
    b.append(
        _box(190, 36, 230, 88, "MCP tools", "mcp_server.py", ["two tools over stdio:", "ESM-2 and ESMFold"])
    )
    b.append(
        _box(
            190,
            146,
            230,
            88,
            "Retrieval",
            "rag.py · retrieval.py",
            ["MMseqs2, 3-mer, dense;", "tested with controls"],
        )
    )
    b.append(
        _box(
            500,
            91,
            250,
            88,
            "Agent",
            "agent.py",
            ["LangGraph: guard, model, tools,", "finalize; turn and dollar guard"],
        )
    )
    b.append(
        _box(
            830,
            91,
            250,
            88,
            "Service",
            "service.py · judge.py",
            ["FastAPI, bearer token,", "per-request and total dollar caps"],
        )
    )
    b.append('<text class="band" x="0" y="282">How the folding model is trained</text>')
    b.append(
        _box(0, 300, 200, 88, "ESM-2 650M", "p4_features.py", ["frozen; one vector", "per residue"], "fz")
    )
    b.append(
        _box(240, 300, 170, 88, "Bridge", "lmfold_llm.py", ["replaces the residue", "token embedding"], "tr")
    )
    b.append(
        _box(
            450,
            300,
            270,
            88,
            "OLMo-2 7B + LoRA",
            "lmfold_llm.py · p4_train.py",
            ["rank 64, two bidirectional passes,", "{{trainable}} trainable parameters"],
            "tr",
        )
    )
    b.append(
        _box(
            760,
            300,
            170,
            88,
            "Frame head",
            "lmfold.py",
            ["9 numbers per residue,", "FAPE + bond + clash"],
            "tr",
        )
    )
    b.append(_box(970, 300, 110, 88, "Backbone", "N, CA, C", ["in one shot"]))
    b.append(
        '<rect x="0" y="420" width="1080" height="44" rx="4" fill="#f4f7f7" stroke="#cbd5d7"/>'
        '<text class="t2" x="14" y="446" style="font-size:12px;fill:#111d27;font-weight:600">PROTOCOL.md</text>'
        '<text class="t3" x="116" y="446">registered before the results existed · code frozen and hashed · test set scored once</text>'
    )
    edges = [
        "M120,135 H155 V80 H190",
        "M155,135 V190 H190",
        "M420,80 H460 V135 H500",
        "M420,190 H460 V135",
        "M750,135 H830",
        "M200,344 H240",
        "M410,344 H450",
        "M720,344 H760",
        "M930,344 H970",
    ]
    es = "".join(f'<path class="ed" id="e{i}" d="{d}" marker-end="url(#mah)"/>' for i, d in enumerate(edges))
    defs = '<defs><marker id="mah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#a7b4bb"/></marker></defs>'
    return (
        f'<svg class="map" id="map" viewBox="0 0 1080 476" role="img" aria-label="System map: sequence to MCP tools and retrieval to agent to service; ESM-2 to bridge to OLMo-2 with LoRA to frame head to backbone">'
        f"{defs}{es}{''.join(b)}</svg>"
    )


def skills_html():
    cards = []

    def card(icon, title, text, files):
        cards.append(
            f'<div class="skill"><svg class="sk" viewBox="0 0 200 64" aria-hidden="true">{icon}</svg><h4>{title}</h4><p>{text}</p><code>{files}</code></div>'
        )

    card(
        '<text x="0" y="12">frozen base, about 7 B</text><rect class="tk" x="0" y="20" width="200" height="14" rx="2"/>'
        '<rect class="acc a-sliver" x="0" y="20" width="5.2" height="14" rx="1"/>'
        '<text x="10" y="56" style="fill:#1d5fd1">{{trainable}} trained</text>',
        "LLM fine-tuning",
        "LoRA rank 64 on OLMo-2 7B, bidirectional mask; {{trainable}} trainable parameters.",
        "lmfold_llm.py · p4_train.py",
    )

    def pip(k):
        cls = f" a-on o{k + 1}" if k < 4 else ""
        fill = "" if k < 4 else ' fill-opacity=".15"'
        return f'<rect class="acc{cls}" x="{96 + 18 * k}" y="26" width="14" height="12" rx="2"{fill}/>'

    pips = "".join(pip(k) for k in range(6))
    card(
        '<circle class="ln" cx="40" cy="32" r="22"/><circle class="ac a-orbit" cx="40" cy="32" r="22"/>'
        '<text x="40" y="35" text-anchor="middle" style="font-size:8px">guard</text>'
        + pips
        + '<text x="96" y="56">model calls, cap {{ag_turns_max}}</text>',
        "Agents",
        "LangGraph loop with guards on turns, clock and dollars, checked before each call.",
        "agent.py",
    )
    card(
        '<rect class="bx" x="0" y="10" width="56" height="44" rx="3" style="fill:#fff;stroke:#b6c3c8"/><text x="28" y="36" text-anchor="middle" class="tx">agent</text>'
        '<rect x="144" y="10" width="56" height="44" rx="3" style="fill:#fff;stroke:#b6c3c8"/><text x="172" y="36" text-anchor="middle" class="tx">server</text>'
        '<path class="ln a-flow" d="M60,26 H140" style="stroke:#1d5fd1"/><path class="ln a-flow rev" d="M140,40 H60" style="stroke:#0e8f6a"/>'
        '<text x="100" y="60" text-anchor="middle">stdio</text>',
        "MCP",
        "Tool server over stdio; the tools see only a sequence, never a label.",
        "mcp_server.py",
    )
    card(
        "".join(
            f'<text x="0" y="{14 + 20 * k}">{n}</text><rect class="tk" x="52" y="{6 + 20 * k}" width="148" height="10" rx="2"/>'
            f'<rect class="acc a-scan" x="52" y="{6 + 20 * k}" width="26" height="10" rx="2" style="--w:122px;animation-delay:{0.35 * k}s"/>'
            for k, n in enumerate(("MMseqs2", "3-mer", "dense"))
        ),
        "Retrieval",
        "MMseqs2, 3-mer index and dense retriever behind one interface, tested with controls.",
        "rag.py · retrieval.py · ladder.py",
    )
    card(
        "".join(
            f'<rect class="tk" x="{(k % 2) * 102}" y="{6 + (k // 2) * 28}" width="96" height="22" rx="3"/>'
            f'<rect class="a-pu o{k + 1}" x="{(k % 2) * 102}" y="{6 + (k // 2) * 28}" width="96" height="22" rx="3" style="opacity:.2;fill:none;stroke:#1d5fd1;stroke-width:2"/>'
            f'<text x="{(k % 2) * 102 + 8}" y="{21 + (k // 2) * 28}" class="tx" style="font-family:ui-monospace,Menlo,monospace;font-size:10px">{n}</text>'
            for k, n in enumerate(("/health", "/tools", "/profile", "/judge"))
        ),
        "Serving",
        "FastAPI; /judge needs a bearer token and obeys dollar caps.",
        "service.py · judge.py",
    )
    steps = ("plan", "freeze", "select", "test")
    card(
        '<line class="ln" x1="20" y1="22" x2="180" y2="22"/><rect class="acc a-fill" x="20" y="21" width="160" height="2"/>'
        + "".join(
            f'<circle class="acc a-on o{k + 1}" cx="{20 + 53.3 * k:.1f}" cy="22" r="7"/><text x="{20 + 53.3 * k:.1f}" y="48" text-anchor="{"start" if k == 0 else "end" if k == 3 else "middle"}" style="font-size:8.5px">{n}</text>'
            for k, n in enumerate(steps)
        ),
        "Evaluation discipline",
        "Registered before results, code frozen and hashed, test scored once.",
        "PROTOCOL.md · steps/freeze.py",
    )
    return "\n".join(cards)


# ------------------------------------------------------------------ data for the page script
def page_data(val, learn_info):
    subsets = {}
    for s, nm, label in (
        ("le30", "le30", "le30 (main)"),
        ("strict", "str", "strict 30%"),
        ("all", "all", "all chains"),
    ):
        d = {"label": label, "n": val(f"n_{nm}_chains"), "units": val(f"n_{nm}_units")}
        for a in ("llm", "r", "scr", "esmf"):
            d[a] = {
                "m": float(val(f"pg_{s}_{a}")),
                "ms": val(f"pg_{s}_{a}"),
                "lo": float(val(f"pg_{s}_{a}_lo")),
                "hi": float(val(f"pg_{s}_{a}_hi")),
                "los": val(f"pg_{s}_{a}_lo"),
                "his": val(f"pg_{s}_{a}_hi"),
            }
        d["shuf"] = {
            "m": float(val(f"pg_{s}_shuf")),
            "ms": val(f"pg_{s}_shuf"),
            "lo": None,
            "hi": None,
            "los": "",
            "his": "",
        }
        d["p3"] = minus(val(f"pg_{s}_p3"))
        d["p3ci"] = minus(val(f"pg_{s}_p3_ci"))
        d["p1rel"] = val(f"pg_{s}_p1_rel")
        d["tiles"] = {
            "p1": minus(val(f"pg_{s}_p1")),
            "p2": minus(val(f"pg_{s}_p2")),
            "real": val(f"pg_{s}_llm"),
            "shuf": val(f"pg_{s}_shuf"),
        }
        subsets[s] = d
    lead = [{"epoch": i, "v": float(val(f"vg{i}")), "s": val(f"vg{i}")} for i in range(1, 7)]

    dj = json.loads(
        (REPO / "site" / "data.js").read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";")
    )
    ep = dj["pair"]["broken"]
    cost = ep["cost_usd"]
    para = ep["answer"].split("\n\n")[0]
    trace = {
        "len": val("ag_len"),
        "mut": val("ag_mut"),
        "seqShort": ep["sequence"][:10] + "…",
        "sentence": AGENT_SENTENCE,
        "calls": [{"name": c["name"], "result": c["result"]} for c in ep["calls"]],
        "t1": val("ag_t1"),
        "t2": val("ag_t2"),
        "pfold": val("ag_pfold"),
        "pfoldTol": val("ag_pfold_tol"),
        "truth": f"stability {minus(val('ag_dg'))} kcal/mol, wild type {val('ag_dg_wt')}",
        "cost": val("ag_cost"),
        "cap": val("ag_cap"),
        "costFrac": round(100 * cost / 1.0, 2),
        "maxTurns": int(val("ag_turns_max")),
        "answerWords": para.split(" "),
    }
    return {"chart": {"subsets": subsets}, "lead": lead, "trace": trace, "learn": learn_info["data"]}


# ------------------------------------------------------------------ the page
def render(val):
    tpl = (PAGE_DIR / "template.html").read_text(encoding="utf-8")
    css = (PAGE_DIR / "page.css").read_text(encoding="utf-8")
    js = (PAGE_DIR / "page.js").read_text(encoding="utf-8")
    info = learn_block()
    panels, vid = hero_html(info)
    shuf_media, shuf_cap = shuffle_block()
    gal, gal_rule, gal_intro, gal_entries = gallery_block()
    kind = (
        "validation"
        if "validation" in info.get("rule", "")
        else ("test" if "test" in info.get("rule", "") else "")
    )
    pct = next(
        (
            e.get("percentile")
            for e in gal_entries
            if info.get("chain") and e.get("chain") == info.get("chain")
        ),
        None,
    )
    which = f", the {pct} percentile example in the gallery below" if pct else ""
    hero_cap = (
        f"<b>Figure 1.</b> One pass from sequence to backbone, never residue by residue. "
        f"Epochs 1 to 6 on one {kind + ' ' if kind else ''}chain{which}; TM-score of that chain."
    )
    data = json.dumps(page_data(val, info), ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")
    slots = {
        "css": css,
        "js": js,
        "data": data,
        "learn_seq": esc(info["seq"]),
        "learn_len": esc(info["len"]),
        "learn_panels": panels,
        "learn_video": vid,
        "shuffle_media": shuf_media,
        "shuffle_caption": shuf_cap,
        "gallery": gal,
        "gallery_rule": gal_rule,
        "gallery_intro": gal_intro,
        "hero_caption": hero_cap,
        "map": map_svg(),
        "skills": skills_html(),
    }
    # keys are filled first (in the template and in the diagram strings), then the code and data are dropped in untouched
    code = {k: slots.pop(k) for k in ("css", "js", "data")}
    for k, v in slots.items():
        tpl = tpl.replace(f"<!--SLOT:{k}-->", v)
    tpl = re.sub(r"\{\{(\w+)\}\}", lambda m: esc(minus(val(m.group(1)))), tpl)
    for k, v in code.items():
        tpl = tpl.replace(f"<!--SLOT:{k}-->", v)
    return tpl
