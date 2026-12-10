(function () {
  "use strict";
  var P = window.PAGE || {};
  var RM = !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  var NS = (document.querySelector("svg") || document.documentElement).namespaceURI;

  /* ---------------------------------------------------------------- helpers */
  function $(s, r) { return (r || document).querySelector(s); }
  function $$(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
  function ease(t) { return 1 - Math.pow(1 - t, 3); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function num(s) { return parseFloat(String(s).replace(/−/g, "-")); }
  function decimals(s) { var m = /\.(\d+)/.exec(String(s)); return m ? m[1].length : 0; }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function sv(tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) if (Object.prototype.hasOwnProperty.call(attrs, k)) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }

  /* run fn(eased t) over ms; returns an object whose cancel() stops it */
  function tween(ms, fn, done) {
    var start = null, id = 0, dead = false;
    function frame(ts) {
      if (dead) return;
      if (start === null) start = ts;
      var t = Math.min(1, (ts - start) / ms);
      fn(ease(t), t);
      if (t < 1) id = requestAnimationFrame(frame); else if (done) done();
    }
    id = requestAnimationFrame(frame);
    return { cancel: function () { dead = true; cancelAnimationFrame(id); } };
  }

  /* call enter() once the element is (mostly) on screen and leave() when it is fully off screen */
  function watch(node, enter, leave) {
    if (!node) return;
    if (!("IntersectionObserver" in window)) { enter(); return; }
    var on = false, first = true;
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting && e.intersectionRatio >= 0.2 && !on) { on = true; enter(); }
        else if (!e.isIntersecting && (on || first)) { on = false; if (leave) leave(); }
        first = false;
      });
    }, { threshold: [0, 0.2] });
    io.observe(node);
  }

  /* a looping timeline: setup(ctx) schedules work with ctx.at / ctx.tween and returns its length in ms */
  function Scene(setup, hold, final) {
    var timers = [], tweens = [], alive = false;
    var ctx = {
      at: function (ms, fn) { timers.push(setTimeout(function () { if (alive) fn(); }, ms)); },
      tween: function (ms, fn, done) { tweens.push(tween(ms, fn, done)); }
    };
    function clear() {
      timers.forEach(clearTimeout); timers = [];
      tweens.forEach(function (t) { t.cancel(); }); tweens = [];
    }
    function cycle() {
      clear();
      var len = setup(ctx);
      timers.push(setTimeout(function () { if (alive) cycle(); }, len + hold));
    }
    return {
      start: function () { if (RM) { if (final) final(); return; } if (alive) return; alive = true; cycle(); },
      stop: function () { alive = false; clear(); }
    };
  }

  /* ---------------------------------------------------------------- hero: typed prompt, pipeline, video readout */
  function epochAt(epochs, t) {
    /* the latest epoch whose hold has started; before the first hold, the first epoch */
    if (!epochs || !epochs.length) return null;
    var cur = 0;
    for (var i = 0; i < epochs.length; i++) if (epochs[i].t0 <= t + 1e-6) cur = i;
    return cur;
  }

  function initHero() {
    var L = P.learn || null;
    var seq = (L && L.sequence) || "";
    var typed = $("#seq-typed"), cursor = $("#seq-cursor"), meta = $("#seq-meta");
    var stages = $$("#pipe .st");
    function setStages(n, all) { stages.forEach(function (s, i) { s.classList.toggle("on", !all && i === n); s.classList.toggle("done", all || i < n); }); }
    function finalHero() { if (typed) typed.textContent = seq; if (cursor) cursor.style.display = "none"; if (meta) meta.style.opacity = 1; setStages(0, true); }
    var scene = Scene(function (c) {
      if (typed) typed.textContent = ""; if (cursor) cursor.style.display = ""; if (meta) meta.style.opacity = 0.35; setStages(-1, false);
      if (seq) c.tween(2300, function (e) { typed.textContent = seq.slice(0, Math.round(e * seq.length)); }, function () { if (meta) meta.style.opacity = 1; });
      else if (meta) meta.style.opacity = 1;
      var t0 = 2500;
      for (var i = 0; i < stages.length; i++) (function (i) { c.at(t0 + i * 680, function () { setStages(i, false); }); })(i);
      c.at(t0 + stages.length * 680, function () { setStages(0, true); if (cursor) cursor.style.display = "none"; });
      return t0 + stages.length * 680;
    }, 3200, finalHero);
    watch($("#hero-card"), scene.start, scene.stop);

    /* video + readout */
    var vid = $("#learn-video");
    var ep = L && L.epochs ? L.epochs : [];
    var ro = $("#ro-epoch"), ra = $("#ro-a"), rb = $("#ro-b"), ticks = $$("#ticks i");
    var shown = -2;
    function show(i) {
      if (i === shown || i === null) return;
      shown = i;
      var e = ep[i];
      ro.textContent = "epoch " + e.epoch;
      ra.textContent = e.a == null ? "-" : e.a.toFixed(2);
      rb.textContent = e.b == null ? "-" : e.b.toFixed(2);
      ticks.forEach(function (t, k) { t.className = k < i ? "past" : (k === i ? "on" : ""); });
    }
    if (!vid || !ep.length) return;
    var raf = 0;
    function loop() { show(epochAt(ep, vid.currentTime)); raf = requestAnimationFrame(loop); }
    function startLoop() { if (!raf) raf = requestAnimationFrame(loop); }
    function stopLoop() { cancelAnimationFrame(raf); raf = 0; }
    if (RM) {
      vid.removeAttribute("autoplay"); vid.pause(); vid.setAttribute("preload", "metadata");
      var last = ep[ep.length - 1];
      show(ep.length - 1);
      vid.addEventListener("loadedmetadata", function () { try { vid.currentTime = Math.max(0, last.t1 - 0.05); } catch (x) { /* ignore */ } });
      return;
    }
    show(0);
    watch($(".vidframe"), function () { var p = vid.play(); if (p && p.catch) p.catch(function () {}); startLoop(); }, function () { vid.pause(); stopLoop(); });
    vid.addEventListener("seeked", function () { show(epochAt(ep, vid.currentTime)); });
  }

  /* ---------------------------------------------------------------- shuffle video: play only while visible */
  function initShuffle() {
    var v = $("#shuffle-video");
    if (!v) return;
    if (RM) { v.removeAttribute("autoplay"); v.pause(); return; }
    watch(v, function () { var p = v.play(); if (p && p.catch) p.catch(function () {}); }, function () { v.pause(); });
  }

  /* ---------------------------------------------------------------- figure 2: arms chart, toggle, tiles */
  var ARMS = [
    { key: "llm", name: "Pretrained LLM", id: "P4-LLM", color: "#1d5fd1" },
    { key: "r", name: "Random-init LLM", id: "P4-LLM-R", color: "#d17d00" },
    { key: "scr", name: "Scratch trunk", id: "P4-SCR", color: "#0e8f6a" },
    { key: "shuf", name: "Shuffled input", id: "P4-LLM", color: "#7c8993" }
  ];

  function initChart() {
    var C = P.chart; if (!C) return;
    var host = $("#chart"), axis = $("#chart-axis");
    var sub = "le30";
    var rows = {}, refEls = [], refTag = null;
    host.textContent = "";
    function glLines(trk) { [0, 25, 50, 75, 100].forEach(function (p) { var g = el("i", "gl"); g.style.left = p + "%"; trk.appendChild(g); }); }
    ARMS.forEach(function (a) {
      var lab = el("div", "lab"); lab.appendChild(document.createTextNode(a.name)); lab.appendChild(el("small", null, a.id));
      var trk = el("div", "trk"); glLines(trk);
      var band = el("i", "refband"), ref = el("i", "ref"); trk.appendChild(band); trk.appendChild(ref); refEls.push([band, ref]);
      var stem = el("i", "stem"); stem.style.background = a.color;
      var iv = el("i", "iv"); iv.style.color = a.color; iv.style.background = a.color;
      var pt = el("i", "pt"); pt.style.background = a.color;
      trk.appendChild(stem); trk.appendChild(iv); trk.appendChild(pt);
      var val = el("div", "val"); var vb = el("b"); var vs = el("small"); val.appendChild(vb); val.appendChild(vs);
      host.appendChild(lab); host.appendChild(trk); host.appendChild(val);
      rows[a.key] = { stem: stem, iv: iv, pt: pt, vb: vb, vs: vs, trk: trk };
    });
    refTag = el("span", "reftag"); rows.llm.trk.appendChild(refTag);
    function place(key, m, lo, hi) {
      var r = rows[key];
      r.stem.style.width = m * 100 + "%";
      r.pt.style.left = m * 100 + "%";
      if (lo == null) { r.iv.style.display = "none"; }
      else { r.iv.style.display = ""; r.iv.style.left = lo * 100 + "%"; r.iv.style.width = Math.max(0, (hi - lo)) * 100 + "%"; }
    }
    function placeRef(m, lo, hi) {
      refEls.forEach(function (p) { p[0].style.left = lo * 100 + "%"; p[0].style.width = (hi - lo) * 100 + "%"; p[1].style.left = m * 100 + "%"; });
      refTag.style.left = m * 100 + "%";
      refTag.classList.toggle("l", m > 0.7);
    }
    function target(s) {
      var d = C.subsets[s], t = {};
      ARMS.forEach(function (a) { var x = d[a.key]; t[a.key] = { m: x.m, lo: x.lo == null ? null : x.lo, hi: x.hi == null ? null : x.hi }; });
      t.ref = { m: d.esmf.m, lo: d.esmf.lo, hi: d.esmf.hi };
      return t;
    }
    function labels(s) {
      var d = C.subsets[s];
      ARMS.forEach(function (a) {
        var x = d[a.key], r = rows[a.key];
        r.vb.textContent = x.ms;
        r.vs.textContent = a.key === "shuf" ? "real minus shuffled " + d.p3 + " " + d.p3ci : "[" + x.los + ", " + x.his + "]";
      });
      refTag.textContent = "ESMFold " + d.esmf.ms + " (reference)";
      $("#chart-n").textContent = d.label + ": " + d.n + " chains, " + d.units + " clusters";
      $$("#tiles [data-f]").forEach(function (n) { n.textContent = d.tiles[n.getAttribute("data-f")]; });
      $("#tile-rel").textContent = d.p1rel + " relative";
    }
    var tw = null, disp = null; /* disp: what is on screen right now, so a change in flight resumes from there */
    function render(s, animate) {
      var to = target(s), from = animate && disp ? JSON.parse(JSON.stringify(disp)) : null;
      if (tw) tw.cancel();
      function frame(e) {
        var out = {};
        ARMS.forEach(function (a) {
          var f = from ? from[a.key] : { m: 0, lo: null, hi: null }, g = to[a.key];
          var m = lerp(f.m, g.m, e);
          var lo = g.lo == null ? null : lerp(f.lo == null ? f.m : f.lo, g.lo, e);
          var hi = g.hi == null ? null : lerp(f.hi == null ? f.m : f.hi, g.hi, e);
          place(a.key, m, lo, hi); out[a.key] = { m: m, lo: lo, hi: hi };
        });
        var fr = from ? from.ref : { m: 0, lo: 0, hi: 0 };
        out.ref = { m: lerp(fr.m, to.ref.m, e), lo: lerp(fr.lo, to.ref.lo, e), hi: lerp(fr.hi, to.ref.hi, e) };
        placeRef(out.ref.m, out.ref.lo, out.ref.hi);
        disp = out;
      }
      labels(s);
      if (!animate || RM) { frame(1); return; }
      tw = tween(from ? 700 : 1100, frame);
    }
    /* axis */
    axis.textContent = "";
    axis.appendChild(el("div")); var ax = el("div", "ax");
    ["0", "0.25", "0.5", "0.75", "1"].forEach(function (t, i) { var s = el("span", null, t); s.style.left = i * 25 + "%"; ax.appendChild(s); });
    axis.appendChild(ax); axis.appendChild(el("div"));
    /* start hidden at zero, reveal when seen */
    render(sub, false);
    if (!RM) { ARMS.forEach(function (a) { place(a.key, 0, null, null); }); placeRef(0, 0, 0); disp = null; }
    var revealed = false;
    watch($("#chart-card"), function () {
      if (revealed) return; revealed = true; render(sub, true); countTiles(sub);
    });
    $$("#seg button").forEach(function (b) {
      b.addEventListener("click", function () {
        sub = b.getAttribute("data-s");
        $$("#seg button").forEach(function (o) { o.setAttribute("aria-pressed", String(o === b)); });
        revealed = true; render(sub, true); countTiles(sub);
      });
    });
  }

  var tileTw = [];
  function countTiles(s) {
    tileTw.forEach(function (t) { t.cancel(); }); tileTw = [];
    var d = P.chart.subsets[s];
    $$("#tiles [data-f]").forEach(function (n) {
      var final = d.tiles[n.getAttribute("data-f")];
      if (RM) { n.textContent = final; return; }
      var to = num(final), dec = decimals(final), sign = /^\+/.test(final);
      tileTw.push(tween(900, function (e) {
        var v = to * e, t = v.toFixed(dec).replace("-", "−");
        n.textContent = (sign && v >= 0 ? "+" : "") + t;
      }, function () { n.textContent = final; }));
    });
  }

  /* ---------------------------------------------------------------- figure 4: validation lead */
  function initLead() {
    var L = P.lead, host = $("#lead-svg"); if (!L || !host) return;
    var W = 640, H = 240, x0 = 54, x1 = 600, y0 = 28, y1 = 188, ymax = 0.2;
    function X(i) { return x0 + (x1 - x0) * i / (L.length - 1); }
    function Y(v) { return y1 - (y1 - y0) * v / ymax; }
    var svg = sv("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Validation lead of the pretrained model over the random-initialised model by epoch" });
    [0, 0.05, 0.1, 0.15, 0.2].forEach(function (t) {
      svg.appendChild(sv("line", { x1: x0, x2: x1, y1: Y(t), y2: Y(t), stroke: "#e3e9ea", "stroke-width": 1 }));
      svg.appendChild(sv("text", { x: x0 - 10, y: Y(t) + 4, "text-anchor": "end", class: "mu" }, t === 0 ? "0" : t.toFixed(2)));
    });
    L.forEach(function (p, i) { svg.appendChild(sv("text", { x: X(i), y: y1 + 20, "text-anchor": "middle", class: "mu" }, String(p.epoch))); });
    svg.appendChild(sv("text", { x: (x0 + x1) / 2, y: y1 + 40, "text-anchor": "middle", class: "mu" }, "epoch"));
    svg.appendChild(sv("text", { x: x0, y: 14, class: "mu" }, "TM-score lead of P4-LLM over P4-LLM-R (validation, le30)"));
    var d = "M" + L.map(function (p, i) { return X(i).toFixed(1) + "," + Y(p.v).toFixed(1); }).join(" L");
    var path = sv("path", { d: d, fill: "none", stroke: "#111d27", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
    svg.appendChild(path);
    var dots = L.map(function (p, i) { var c = sv("circle", { cx: X(i), cy: Y(p.v), r: 4.2, fill: "#111d27", stroke: "#fff", "stroke-width": 1.5 }); svg.appendChild(c); return c; });
    var tags = [0, L.length - 1].map(function (i) {
      var t = sv("text", { x: X(i) + (i === 0 ? 10 : -4), y: Y(L[i].v) - (i === 0 ? 2 : 12), "text-anchor": i === 0 ? "start" : "end", "font-size": 15, "font-weight": 600 }, L[i].s);
      svg.appendChild(t); return t;
    });
    host.textContent = ""; host.appendChild(svg);
    var len = path.getTotalLength ? path.getTotalLength() : 600;
    function draw(e) {
      path.style.strokeDasharray = len; path.style.strokeDashoffset = len * (1 - e);
      dots.forEach(function (c, i) { c.style.opacity = e * (L.length - 1) >= i - 0.01 ? 1 : 0; });
      tags[0].style.opacity = e > 0.05 ? 1 : 0; tags[1].style.opacity = e > 0.98 ? 1 : 0;
    }
    var scene = Scene(function (c) { draw(0); c.tween(1900, draw); return 1900; }, 4200, function () { draw(1); });
    draw(RM ? 1 : 0);
    watch($("#lead-card"), scene.start, scene.stop);
  }

  /* ---------------------------------------------------------------- agent trace */
  function inlineMd(text) {
    var f = document.createDocumentFragment();
    text.split("**").forEach(function (part, i) { if (!part) return; if (i % 2) f.appendChild(el("strong", null, part)); else f.appendChild(document.createTextNode(part)); });
    return f;
  }

  function initTrace() {
    var T = P.trace; if (!T) return;
    var chat = $("#chat"), nodes = {}, edges = {};
    $$("#graph .nd").forEach(function (n) { nodes[n.getAttribute("data-n")] = n; });
    $$("#graph .ed[data-e]").forEach(function (n) { edges[n.getAttribute("data-e")] = n; });
    var pips = $$("#m-turns i"), bar = $("#m-cost i"), mT = $("#m-turns-v"), mC = $("#m-cost-v"), mK = $("#m-tools-v");
    var btnPause = $("#t-pause"), btnReplay = $("#t-replay");
    var ticks = [], idx = 0, timer = 0, userPaused = false, visible = false, finished = false;

    function active(node, edge) {
      Object.keys(nodes).forEach(function (k) { nodes[k].classList.toggle("act", k === node); });
      Object.keys(edges).forEach(function (k) { edges[k].classList.toggle("act", k === edge); });
    }
    function turns(n) { pips.forEach(function (p, i) { p.classList.toggle("on", i < n); }); mT.textContent = n + " / " + T.maxTurns; }
    function msg(cls, role, build) {
      var m = el("div", "msg " + cls); m.appendChild(el("div", "role", role));
      var b = el("div", "b"); build(b); m.appendChild(b); chat.appendChild(m);
      requestAnimationFrame(function () { m.classList.add("in"); });
      chat.scrollTop = chat.scrollHeight;
      return b;
    }
    function reset() {
      chat.textContent = ""; active(null, null); turns(0); bar.style.width = "0%"; mC.textContent = "0 / " + T.cap; mK.textContent = "0";
      finished = false;
    }
    var answerBody = null, words = T.answerWords;
    function build() {
      ticks = [];
      function add(ms, fn) { ticks.push({ ms: ms, fn: fn }); }
      add(700, function () {
        active("guard", null);
        msg("user", "question", function (b) {
          b.appendChild(el("p", null, "Sequence only (" + T.len + " residues, " + T.seqShort + "). No name, no wild type, no label."));
          b.appendChild(el("div", "res", "“" + T.sentence + "”"));
        });
      });
      add(1100, function () { active("model", "guard-model"); turns(1); });
      add(1300, function () {
        msg("asst", "model, turn 1 (" + T.t1 + " tokens)", function (b) {
          b.appendChild(el("p", null, "Asks for " + T.calls.length + " tool calls."));
          T.calls.forEach(function (c) { b.appendChild(el("div", "call", c.name + '(sequence="' + T.seqShort + '")')); });
        });
        active("model", "model-tools");
      });
      add(1700, function () {
        active("tools", "model-tools");
        msg("tool", "tool results", function (b) { T.calls.forEach(function (c) { b.appendChild(el("div", "res", c.result)); }); });
        mK.textContent = String(T.calls.length);
      });
      add(1000, function () { active("guard", "tools-guard"); });
      add(900, function () {
        active("model", "guard-model"); turns(2);
        answerBody = msg("asst", "model, turn 2 (" + T.t2 + " tokens)", function () {});
      });
      var step = 3;
      for (var i = step; i <= words.length + step - 1; i += step) (function (n) {
        add(75, function () { answerBody.textContent = ""; answerBody.appendChild(inlineMd(words.slice(0, n).join(" "))); chat.scrollTop = chat.scrollHeight; });
      })(Math.min(i, words.length));
      add(900, function () {
        active("finalize", "model-finalize");
        answerBody.textContent = ""; answerBody.appendChild(inlineMd(words.join(" ")));
        msg("tool", "finalize: read with the registered parser", function (b) {
          b.appendChild(el("span", "chip", "p_fold = " + T.pfold));
          b.appendChild(el("span", "chip o", T.mut + ": " + T.truth));
          b.appendChild(el("p", null, "Same domain, tolerated variant: p_fold " + T.pfoldTol + ". The tolerated variant is rated higher, so this pair scores 1."));
        });
        bar.style.width = T.costFrac + "%"; mC.textContent = T.cost + " / " + T.cap;
        finished = true;
      });
    }
    function run() {
      clearTimeout(timer);
      if (idx >= ticks.length) { timer = setTimeout(function () { if (!userPaused && visible) { reset(); idx = 0; run(); } }, 5200); return; }
      var t = ticks[idx++]; t.fn();
      timer = setTimeout(run, t.ms);
    }
    function finalState() { reset(); ticks.forEach(function (t) { t.fn(); }); $$(".msg", chat).forEach(function (m) { m.classList.add("in"); }); active(null, null); chat.scrollTop = 0; }
    build();
    if (RM) { finalState(); $(".ctl").style.display = "none"; return; }
    reset();
    function setBtn() { btnPause.textContent = userPaused ? "Play" : "Pause"; }
    btnPause.addEventListener("click", function () {
      userPaused = !userPaused; setBtn();
      if (userPaused) clearTimeout(timer); else if (visible) run();
    });
    btnReplay.addEventListener("click", function () { clearTimeout(timer); reset(); idx = 0; userPaused = false; setBtn(); run(); });
    watch($("#trace-card"), function () { visible = true; if (!userPaused) { if (idx === 0 || idx >= ticks.length) { reset(); idx = 0; } run(); } },
      function () { visible = false; clearTimeout(timer); });
  }

  /* ---------------------------------------------------------------- system map: packets travel along the edges */
  function initMap() {
    var svg = $("#map"); if (!svg) return;
    var paths = $$(".ed[id]", svg);
    var packets = [];
    paths.forEach(function (p, k) {
      var len = p.getTotalLength ? p.getTotalLength() : 0; if (!len) return;
      for (var j = 0; j < 2; j++) {
        var c = sv("circle", { r: 3.6, class: "pk", cx: 0, cy: 0 });
        svg.appendChild(c); packets.push({ c: c, p: p, len: len, off: (j * 0.5 + k * 0.137) % 1 });
      }
    });
    function frame(t) { packets.forEach(function (k) { var u = ((t / 3600) + k.off) % 1, pt = k.p.getPointAtLength(u * k.len); k.c.setAttribute("cx", pt.x.toFixed(1)); k.c.setAttribute("cy", pt.y.toFixed(1)); }); }
    if (RM) { packets.forEach(function (k) { k.c.setAttribute("opacity", 0); }); return; }
    var raf = 0, t0 = 0;
    function loop(ts) { if (!t0) t0 = ts; frame(ts - t0); raf = requestAnimationFrame(loop); }
    watch($("#map-card"), function () { if (!raf) raf = requestAnimationFrame(loop); }, function () { cancelAnimationFrame(raf); raf = 0; });
  }

  /* ---------------------------------------------------------------- skill cards: CSS animations run only while visible */
  function initSkills() {
    $$(".skill").forEach(function (c) {
      if (RM) { c.classList.add("live"); return; }
      watch(c, function () { c.classList.add("live"); }, function () { c.classList.remove("live"); });
    });
  }

  function init() { initHero(); initShuffle(); initChart(); initLead(); initTrace(); initMap(); initSkills(); }
  if (typeof module !== "undefined" && module.exports) { module.exports = { epochAt: epochAt, num: num, decimals: decimals, ease: ease }; return; }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
