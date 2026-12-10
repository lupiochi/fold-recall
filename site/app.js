"use strict";
/* Draws the figures of the page from window.FOLDRECALL (site/data.js, made by steps/make_site_data.py).
   No library, no network. Every number shown comes from that file. */
(() => {
  const D = window.FOLDRECALL;
  if (!D) return;
  const SVGNS = "http://www.w3.org/2000/svg";
  const MINUS = "−";
  const $ = (sel, root = document) => root.querySelector(sel);
  const fmt = (x, d = 2) => x.toFixed(d).replace("-", MINUS);
  const signed = (x, d = 2) => (x > 0 ? "+" : "") + fmt(x, d);

  function make(ns, tag, props, kids) {
    const node = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (k === "class") node.setAttribute("class", v);
      else if (k === "text") node.textContent = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v);
    }
    for (const kid of [].concat(kids || []).flat(Infinity)) {
      if (kid != null) node.append(kid.nodeType ? kid : document.createTextNode(kid));
    }
    return node;
  }
  const h = (tag, props, ...kids) => make(null, tag, props, kids);
  const s = (tag, props, ...kids) => make(SVGNS, tag, props, kids);

  /* ---------- links into the repository ---------- */
  for (const a of document.querySelectorAll("a[data-path]")) {
    const path = a.dataset.path;
    if (D.repo) {
      a.href = `${D.repo}/${path.endsWith("/") ? "tree" : "blob"}/main/${path}`;
    } else {
      a.classList.add("unlinked");
      a.title = "The repository link is set when the repository is public.";
    }
  }

  /* ---------- section marker in the rail ---------- */
  const links = [...document.querySelectorAll(".rail li a")];
  const targets = links.map((a) => $(a.getAttribute("href"))).filter(Boolean);
  if ("IntersectionObserver" in window && targets.length) {
    const seen = new Set();
    const mark = () => {
      const first = targets.find((t) => seen.has(t));
      links.forEach((a) => a.removeAttribute("aria-current"));
      if (first) links.find((a) => a.getAttribute("href") === "#" + first.id)?.setAttribute("aria-current", "true");
    };
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) e.isIntersecting ? seen.add(e.target) : seen.delete(e.target);
      mark();
    }, { rootMargin: "-10% 0px -60% 0px" });
    targets.forEach((t) => io.observe(t));
  }

  /* ---------- 1. the pair ---------- */
  let selected = "broken";
  const V = D.pair;

  function readout(v, i) {
    const here = v.sequence[i] + (i + 1);
    const lead = i === v.pos - 1 ? `${here}, the substituted residue (${v.wt} in the wild type)` : here;
    $("#res-readout").textContent =
      `${lead} \u00B7 ESM-2 log-probability ${fmt(v.logprob[i], 2)} \u00B7 ESMFold pLDDT ${v.plddt[i].toFixed(1)}`;
  }

  function renderMeta(v) {
    $("#pair-meta").textContent =
      `${v.domain}, ${v.sequence.length} residues. ${v.mutation}: stability ${signed(v.dg)} kcal/mol ` +
      `(wild type ${signed(v.dg_wild_type)}). ${v.label === "broken" ? "Unfolds." : "Stays folded."}`;
  }

  function renderSeq(v) {
    const box = $("#seq");
    box.replaceChildren();
    const n = v.sequence.length;
    for (let r = 0; r < n; r += 10) {
      const cells = h("span", { class: "cells" });
      for (let i = r; i < Math.min(r + 10, n); i++) {
        const lp = v.logprob[i];
        const sv = Math.min(1, -lp / 12);
        const cls = "res" + (sv > 0.45 ? " hi" : "") + (i === v.pos - 1 ? " mut" : "");
        const b = h("button", { class: cls, type: "button", "aria-label": `${v.sequence[i]}${i + 1}, log-probability ${fmt(lp, 2)}`, text: v.sequence[i] });
        b.style.setProperty("--s", sv.toFixed(3));
        b.addEventListener("mouseenter", () => readout(v, i));
        b.addEventListener("focus", () => readout(v, i));
        cells.append(b);
      }
      box.append(h("div", { class: "seq-row" }, h("span", { class: "idx", text: String(r + 1) }), cells));
    }
    readout(v, v.pos - 1);
  }

  function renderStrips() {
    const host = $("#profiles");
    host.replaceChildren();
    const W = Math.max(280, Math.floor(host.clientWidth));
    const H = 100, L = 30, R = 6, T = 8, B = 18;
    const floor = -13;
    for (const key of ["broken", "tolerated"]) {
      const v = V[key];
      const n = v.logprob.length;
      const pw = (W - L - R) / n;
      const y = (lp) => T + (lp / floor) * (H - T - B);
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
        "aria-label": `ESM-2 log-probability at each position of ${v.mutation}, the ${v.label} variant; the substituted residue ${v.sequence[v.pos - 1]}${v.pos} is ${fmt(v.logprob[v.pos - 1], 1)}` });
      svg.setAttribute("class", "strip" + (key === selected ? "" : " off"));
      for (const g of [0, -4, -8, -12]) {
        svg.append(s("line", { class: g === 0 ? "zero" : "grid", x1: L, x2: W - R, y1: y(g), y2: y(g) }));
        svg.append(s("text", { x: L - 6, y: y(g) + 4, "text-anchor": "end", text: g === 0 ? "0" : MINUS + Math.abs(g) }));
      }
      v.logprob.forEach((lp, i) => {
        svg.append(s("rect", { class: "bar" + (i === v.pos - 1 ? " mut" : ""), x: (L + i * pw + 0.5).toFixed(2),
          y: T, width: Math.max(1, pw - 1).toFixed(2), height: (y(lp) - T).toFixed(2) }));
      });
      for (const p of [1, 10, 20, 30, 40, 50, 60]) {
        if (p > n) continue;
        svg.append(s("text", { x: L + (p - 0.5) * pw, y: H - 4, "text-anchor": "middle", text: String(p) }));
      }
      const mx = L + (v.pos - 0.5) * pw;
      const tagY = Math.min(H - B - 6, Math.max(T + 12, y(v.logprob[v.pos - 1]) - 4));
      const left = v.pos > n * 0.55;
      svg.append(s("text", { class: "tag", x: left ? mx - 7 : mx + 7, y: tagY, "text-anchor": left ? "end" : "start",
        text: `${v.sequence[v.pos - 1]}${v.pos}  ${fmt(v.logprob[v.pos - 1], 1)}` }));
      host.append(
        h("div", { class: "strip-head" }, h("b", { text: v.mutation }), h("span", { text: v.label }),
          h("span", { class: "meta", text: `stability ${signed(v.dg)} kcal/mol, mean log-probability ${fmt(v.mean_pll, 2)}` })),
        svg);
    }
  }

  /* ---------- 2. the agent trace ---------- */
  function inline(text) {
    const frag = document.createDocumentFragment();
    text.split("**").forEach((part, i) => frag.append(i % 2 ? h("strong", { text: part }) : document.createTextNode(part)));
    return frag;
  }

  function traceSteps(v) {
    const seqShort = (q) => q.slice(0, 10) + "…";
    const steps = [];
    steps.push(["question", h("div", null,
      h("p", { text: "The registered prompt, with one sentence changed:" }),
      h("p", { class: "aside", text: "“Answer from your own knowledge and reasoning; two tools are available and you may use them.”" }),
      h("p", { class: "meta", text: `The model sees the ${v.sequence.length}-residue sequence only. No name, no wild type, no label.` }))]);
    const calls = h("div", null);
    for (const c of v.calls) {
      calls.append(h("div", { class: "t-call", text: `${c.name}(sequence="${seqShort(c.sequence)}")` }),
        h("div", { class: "t-result", text: c.result }));
    }
    steps.push([`turn 1 · ${v.tokens_turn1} tokens`, h("div", null, h("p", { text: `The model asks for ${v.calls.length === 1 ? "one tool call" : v.calls.length + " tool calls"}. The tool server answers from its table.` }), calls)]);
    const paras = v.answer.split(/\n\n+/);
    const body = h("div", null, h("p", { class: "ans" }, inline(paras[0])));
    if (paras.length > 1) {
      const more = h("details", null, h("summary", { text: "Rest of the answer: secondary structure and contacts" }));
      paras.slice(1).forEach((p) => more.append(h("p", { class: "ans" }, inline(p))));
      body.append(more);
    }
    steps.push([`turn 2 · ${v.tokens_turn2} tokens`, body]);
    steps.push(["read as", h("p", { class: "t-pfold", text: `p_fold = ${v.p_fold.toFixed(2)}` })]);
    return steps;
  }

  let timers = [];
  function renderTrace(animate) {
    timers.forEach(clearTimeout);
    timers = [];
    const v = V[selected];
    const ol = $("#trace");
    ol.replaceChildren();
    const items = traceSteps(v).map(([label, body]) => {
      const li = h("li", null, h("div", { class: "t-label", text: label }), h("div", { class: "t-body" }, body));
      ol.append(li);
      return li;
    });
    $("#trace-cost").textContent = `Recorded with ${v.model}. Cost of the run from its token counts: $${v.cost_usd.toFixed(3)}.`;
    if (animate && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      items.forEach((li, i) => {
        li.classList.add("hidden");
        timers.push(setTimeout(() => li.classList.remove("hidden"), 700 * (i + 1)));
      });
    }
    const b = V.broken.p_fold, t = V.tolerated.p_fold;
    $("#pair-verdict").textContent =
      `Recorded pair: tolerated ${t.toFixed(2)}, broken ${b.toFixed(2)}. ` +
      (t > b ? "The tolerated variant is rated higher, so this pair scores 1." : t === b ? "A tie, so this pair scores 0.5." : "The broken variant is rated higher, so this pair scores 0.") +
      " Chance is 0.5.";
  }

  function select(key) {
    selected = key;
    for (const b of document.querySelectorAll("[data-variant]")) b.setAttribute("aria-pressed", String(b.dataset.variant === key));
    const v = V[key];
    renderMeta(v);
    renderSeq(v);
    renderStrips();
    renderTrace(false);
  }
  for (const b of document.querySelectorAll("[data-variant]")) b.addEventListener("click", () => select(b.dataset.variant));
  $("#replay").addEventListener("click", () => renderTrace(true));

  /* ---------- 3. accuracy ---------- */
  let panel = 0;
  const group = (id) => (id.includes("fable") ? "c-fable" : id.includes("opus") ? "c-opus" : id.includes("sonnet") ? "c-sonnet" : "c-ref");

  function renderAcc() {
    const host = $("#acc-chart");
    host.replaceChildren();
    const P = D.results[panel];
    const W = Math.max(300, Math.floor(host.clientWidth));
    const narrow = W < 560;
    const L = narrow ? 124 : 204, R = 44, T = 10, B = 40;
    const rowClaude = 25, rowRef = 38, gap = 14;
    const nClaude = P.rows.filter((r) => r.group === "claude").length;
    const nRef = P.rows.length - nClaude;
    const H = T + nClaude * rowClaude + gap + nRef * rowRef + B;
    const lo = 0.45, hi = 1.0;
    const x = (v) => L + ((v - lo) / (hi - lo)) * (W - L - R);
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
      "aria-label": `Pair accuracy with 95% intervals, ${P.title}. A table follows the figure.` });
    const plotBottom = H - B + 4;
    for (let v = 0.5; v <= 1.001; v += 0.1) {
      svg.append(s("line", { class: Math.abs(v - 0.5) < 1e-9 ? "chance" : "grid", x1: x(v), x2: x(v), y1: T - 4, y2: plotBottom }));
      svg.append(s("text", { x: x(v), y: plotBottom + 15, "text-anchor": "middle", text: v.toFixed(1) }));
    }
    svg.append(s("text", { x: x(0.5) + 5, y: T + 4, text: "chance" }));
    svg.append(s("text", { x: (L + W - R) / 2, y: H - 3, "text-anchor": "middle", text: "pair accuracy" }));
    let y = T + 12;
    P.rows.forEach((r, i) => {
      if (r.group === "reference" && P.rows[i - 1].group === "claude") y += gap;
      const cy = y;
      const g = s("g", { class: group(r.id) });
      g.append(s("line", { class: "ci", x1: x(r.lo), x2: x(r.hi), y1: cy, y2: cy }));
      if (r.group === "claude") {
        g.append(s("circle", { class: "dot" + (r.effort === "low" ? " open" : ""), cx: x(r.mean), cy, r: 4.6 }));
      } else {
        g.append(s("rect", { class: "dot", x: x(r.mean) - 4, y: cy - 4, width: 8, height: 8 }));
      }
      svg.append(g);
      const label = s("text", { x: L - 12, y: cy + 4, "text-anchor": "end", text: r.label });
      svg.append(label);
      if (r.note && !narrow) svg.append(s("text", { class: "sub", x: L - 12, y: cy + 18, "text-anchor": "end", text: r.note }));
      svg.append(s("text", { class: "val", x: W - R + 10, y: cy + 4, text: r.mean.toFixed(2) }));
      y += r.group === "claude" ? rowClaude : rowRef;
    });
    host.append(svg);

    const table = h("table", { class: "data" },
      h("thead", null, h("tr", null, h("th", { text: "Method" }), h("th", { class: "num", text: "Accuracy" }),
        h("th", { text: "95% interval" }), h("th", { class: "num", text: "Pairs" }), h("th", { class: "num", text: "Units" }))),
      h("tbody", null, P.rows.map((r) => h("tr", null,
        h("td", { text: r.label + (r.note ? ` (${r.note})` : "") }), h("td", { class: "num", text: r.mean.toFixed(3) }),
        h("td", { text: `${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}` }), h("td", { class: "num", text: String(r.n_pairs) }),
        h("td", { class: "num", text: String(r.n_units) })))));
    $("#acc-table").replaceChildren(table);
  }

  const accToggle = $("#acc-toggle");
  D.results.forEach((P, i) => {
    const b = h("button", { type: "button", "aria-pressed": String(i === 0) }, P.title, h("em", { text: P.note }));
    b.addEventListener("click", () => {
      panel = i;
      accToggle.querySelectorAll("button").forEach((x, j) => x.setAttribute("aria-pressed", String(j === i)));
      renderAcc();
    });
    accToggle.append(b);
  });

  /* ---------- 4. what the score rests on ---------- */
  function renderRules() {
    const rows = D.rules.map((r) => h("tr", null,
      h("td", null, r.label, r.note ? h("div", { class: "meta", text: r.note }) : null),
      h("td", { class: "num", text: r.mean.toFixed(3) }),
      h("td", { text: `${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}` })));
    $("#rules-table").replaceChildren(
      h("thead", null, h("tr", null, h("th", { text: "Method" }), h("th", { class: "num", text: "Accuracy" }), h("th", { text: "95% interval" }))),
      h("tbody", null, rows));
  }

  /* ---------- 6. told what changed (arm W) ---------- */
  function renderTold() {
    const W = D.wildtype_arm;
    if (!W) return;
    const rows = W.rows.map((r) => h("tr", null,
      h("td", { text: r.label }),
      h("td", { class: "num", text: r.variant_only.toFixed(3) }),
      h("td", { class: "num", text: r.mean.toFixed(3) }),
      h("td", { text: `${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}` }),
      h("td", { class: "num", text: signed(r.difference, 3) }),
      h("td", { text: `${r.difference_lo.toFixed(3)} to ${r.difference_hi.toFixed(3)}` })));
    const refs = W.references.map((r, i) => h("tr", i === 0 ? { class: "sep" } : null,
      h("td", null, r.label, h("div", { class: "meta", text: r.note })),
      h("td", null), h("td", { class: "num", text: r.mean.toFixed(3) }), h("td", null), h("td", null), h("td", null)));
    $("#told-table").replaceChildren(
      h("thead", null, h("tr", null, h("th", { text: `Same ${W.n_pairs} pairs, ${W.n_units} units` }),
        h("th", { class: "num", text: "Variant only" }), h("th", { class: "num", text: "Wild type given" }),
        h("th", { text: "95% interval" }), h("th", { class: "num", text: "Difference" }), h("th", { text: "95% interval" }))),
      h("tbody", null, rows, refs));
  }

  /* ---------- 7. tool arm ---------- */
  function renderTools() {
    const T = D.tool_arm;
    const row = (name, v, lo, hi, sep) => h("tr", sep ? { class: "sep" } : null, h("td", { text: name }),
      h("td", { class: "num", text: v.toFixed(3) }), h("td", { text: lo == null ? "" : `${lo.toFixed(3)} to ${hi.toFixed(3)}` }));
    $("#tool-table").replaceChildren(
      h("thead", null, h("tr", null, h("th", { text: `Same ${T.n_pairs} pairs, ${T.n_units} domains` }), h("th", { class: "num", text: "Accuracy" }), h("th", { text: "95% interval" }))),
      h("tbody", null,
        row("Opus 5.5, no tools", T.opus_without_tools),
        row("Opus 5.5, with the two tools", T.opus_with_tools, T.opus_with_tools_lo, T.opus_with_tools_hi),
        h("tr", null, h("td", { text: "Paired difference, with minus without" }), h("td", { class: "num", text: signed(T.difference, 3) }),
          h("td", { text: `${T.difference_lo.toFixed(3)} to ${T.difference_hi.toFixed(3)}` })),
        row("ESM-2 pseudo-likelihood alone", T.esm2_alone, null, null, true)));
  }

  /* ---------- 8. open-weight models ---------- */
  function renderOpen() {
    const O = D.open_arm, G = D.ladder_arm;
    if (!O || !G) return;
    const band = (p) => `${p.lo.toFixed(3)} to ${p.hi.toFixed(3)}`;
    const flag = (r) => (r.flagged ? "†" : "");
    $("#open-table").replaceChildren(
      h("thead", null, h("tr", null, h("th", { text: `Same ${O.n_pairs} pairs, ${O.n_units} units` }),
        h("th", { class: "num", text: "Yes/no answer" }), h("th", { text: "95% interval" }),
        h("th", { class: "num", text: "Sequence likelihood" }), h("th", { text: "95% interval" }),
        h("th", { class: "num", text: "Real above shuffled, answer" }),
        h("th", { class: "num", text: "Real above shuffled, likelihood" }))),
      h("tbody", null, O.rows.map((r) => h("tr", null,
        h("td", { text: r.label }),
        h("td", { class: "num", text: r.answer.mean.toFixed(3) + flag(r) }), h("td", { text: band(r.answer) }),
        h("td", { class: "num", text: r.likelihood.mean.toFixed(3) }), h("td", { text: band(r.likelihood) }),
        h("td", { class: "num", text: r.aware_answer.mean.toFixed(2) }),
        h("td", { class: "num", text: r.aware_likelihood.mean.toFixed(2) })))));
    $("#ladder-table").replaceChildren(
      h("thead", null, h("tr", null, h("th", { text: "Qwen3-8B, what is added to the question" }),
        h("th", { class: "num", text: "Pairs" }), h("th", { class: "num", text: "Nothing added" }),
        h("th", { class: "num", text: "With it" }), h("th", { class: "num", text: "Difference" }),
        h("th", { text: "95% interval" }), h("th", { class: "num", text: "Holm p" }))),
      h("tbody", null, G.registered.map((r) => h("tr", null,
        h("td", { text: r.label }), h("td", { class: "num", text: `${r.n_pairs}` }),
        h("td", { class: "num", text: r.without.toFixed(3) }), h("td", { class: "num", text: r.with.toFixed(3) }),
        h("td", { class: "num", text: signed(r.difference, 3) }), h("td", { text: `${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}` }),
        h("td", { class: "num", text: r.p_holm.toFixed(2) }))),
        h("tr", { class: "sep" }, h("td", null, "Unrelated rows instead of related ones, up to the parent itself",
          h("div", { class: "meta", text: "control, same pairs as the third row" })),
          h("td", { class: "num", text: `${G.decoy_q8.n_pairs}` }), h("td", null), h("td", null),
          h("td", { class: "num", text: signed(G.decoy_q8.difference, 3) }),
          h("td", { text: `${G.decoy_q8.lo.toFixed(3)} to ${G.decoy_q8.hi.toFixed(3)}` }), h("td", null))));
    $("#wild-open-table").replaceChildren(
      h("thead", null, h("tr", null, h("th", { text: `Same ${G.n_pairs} pairs` }),
        h("th", { class: "num", text: "Question alone" }), h("th", { class: "num", text: "Wild type given" }),
        h("th", { class: "num", text: "Difference" }), h("th", { text: "95% interval" }))),
      h("tbody", null, G.wildtype.map((r) => h("tr", null,
        h("td", { text: r.label + (r.registered ? " (registered)" : "") }),
        h("td", { class: "num", text: r.alone.toFixed(3) + flag(r) }), h("td", { class: "num", text: r.given.toFixed(3) }),
        h("td", { class: "num", text: signed(r.difference, 3) }), h("td", { text: `${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}` })))));
  }

  /* ---------- 9. training an open model ---------- */
  function renderPart2() {
    const P = D.part2_arm;
    if (!P) return;
    const iv = (r) => `${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}`;
    $("#part2-table").replaceChildren(
      h("thead", null, h("tr", null, h("th", { text: "The 200 test pairs" }),
        h("th", { class: "num", text: "Accuracy" }), h("th", { text: "95% interval" }))),
      h("tbody", null, P.rows.map((r, i) => h("tr", i === P.rows.length - 1 ? { class: "sep" } : null,
        h("td", { text: r.label }), h("td", { class: "num", text: r.mean.toFixed(3) }), h("td", { text: iv(r) })))));
    $("#part2-tests").replaceChildren(
      h("thead", null, h("tr", null, h("th", { text: "Registered comparison" }), h("th", { class: "num", text: "Difference" }),
        h("th", { text: "95% interval" }), h("th", { class: "num", text: "Holm p" }))),
      h("tbody", null, P.registered.map((r) => h("tr", null, h("td", { text: r.label }),
        h("td", { class: "num", text: signed(r.difference, 3) }), h("td", { text: iv(r) }),
        h("td", { class: "num", text: r.p_holm < 0.001 ? "< 0.001" : r.p_holm.toFixed(2) }))),
        h("tr", { class: "sep" }, h("td", null, "Masking the changed residue, F1",
          h("div", { class: "meta", text: `score of harmful minus harmless variants, ${P.masking.n_units} units` })),
          h("td", { class: "num", text: signed(P.masking.difference, 2) }),
          h("td", { text: `${P.masking.lo.toFixed(2)} to ${P.masking.hi.toFixed(2)}` }),
          h("td", { class: "num", text: `${P.masking.p.toFixed(2)} (not Holm)` })),
        h("tr", null, h("td", null, "Masking the changed residue, Claude Sonnet 5.5",
          h("div", { class: "meta", text: `probability that the sequence folds, harmful minus harmless variants, ${P.claude_masking.n_units} units` })),
          h("td", { class: "num", text: signed(P.claude_masking.difference, 3) }),
          h("td", { text: `${P.claude_masking.lo.toFixed(3)} to ${P.claude_masking.hi.toFixed(3)}` }),
          h("td", { class: "num", text: `${P.claude_masking.p.toFixed(2)} (not Holm)` }))));
    $("#part2-shuffle").replaceChildren(
      h("thead", null, h("tr", null, h("th", { text: "Order of the residues destroyed" }),
        h("th", { class: "num", text: "Real variants" }), h("th", { class: "num", text: "Shuffled variants" }),
        h("th", { text: "95% interval" }), h("th", { class: "num", text: "Change" }), h("th", { text: "95% interval" }))),
      h("tbody", null, P.composition.map((r) => h("tr", null, h("td", { text: r.label }),
        h("td", { class: "num", text: r.real.toFixed(3) }), h("td", { class: "num", text: r.shuffled.mean.toFixed(3) }),
        h("td", { text: iv(r.shuffled) }), h("td", { class: "num", text: signed(r.change, 3) }),
        h("td", { text: `${r.lo.toFixed(3)} to ${r.hi.toFixed(3)}` })))));
  }

  /* ---------- start and resize ---------- */
  select("broken");
  renderAcc();
  renderRules();
  renderTold();
  renderTools();
  renderOpen();
  renderPart2();
  let resizeTimer;
  addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { renderStrips(); renderAcc(); }, 120);
  });
})();
