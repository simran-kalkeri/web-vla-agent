/* Web VLA Agent project site: demo, recorded run, charts. No dependencies. */
(function () {
  "use strict";
  var D = window.VLA_DATA;
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var NS = "http://www.w3.org/2000/svg";

  /* ---------------- theme ---------------- */
  var root = document.documentElement, themeBtn = $("#theme");
  function isDark() {
    var t = root.getAttribute("data-theme");
    return t ? t === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function syncThemeLabel() {
    themeBtn.setAttribute("aria-label", isDark() ? "Switch to light theme" : "Switch to dark theme");
  }
  themeBtn.addEventListener("click", function () {
    var next = isDark() ? "light" : "dark";
    root.setAttribute("data-theme", next);
    localStorage.setItem("vla-theme", next);
    syncThemeLabel();
    drawCharts();
  });
  syncThemeLabel();

  /* ---------------- hero demo ---------------- */
  var TASKS = [
    { text: "Search for machine learning books", pick: 2, action: "TYPE", value: "machine learning", conf: 0.94,
      effect: function () { var f = $("#field"); f.textContent = "machine learning"; f.classList.add("filled"); return f; } },
    { text: "Add the second book to the cart", pick: 6, action: "CLICK", conf: 0.88,
      effect: function () { var c = $("#cartn"); c.textContent = "1"; return c.parentNode; } },
    { text: "Sort the books by price", pick: 4, action: "SELECT", value: "Price: low to high", conf: 0.81,
      effect: function () { var s = $("#sortv"); s.textContent = "Price: low to high"; return s; } }
  ];
  var page = $("#page"), status = $("#status"), jsonEl = $("#json"), conf = $("#conf"), meter = $("#meter"), confText = $("#conftext");
  var runId = 0;

  function resetPage() {
    page.classList.remove("tagged");
    $$(".cand", page).forEach(function (c) { c.classList.remove("dim", "pick"); });
    var f = $("#field"); f.textContent = "Search books"; f.classList.remove("filled");
    $("#cartn").textContent = "0";
    $("#sortv").textContent = "Most popular";
    jsonEl.innerHTML = ""; conf.hidden = true; meter.style.width = "0";
  }
  function jsonHTML(t, upto) {
    var parts = ['{"action": "' + t.action + '", "candidate": ' + t.pick];
    if (t.value) parts.push(', "value": "' + t.value + '"');
    var s = parts.join("") + "}";
    s = s.slice(0, upto == null ? s.length : upto);
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;")
            .replace(/"(action|candidate|value)"/g, '<span class="k">"$1"</span>');
  }
  function jsonLen(t) { return ('{"action": "' + t.action + '", "candidate": ' + t.pick + (t.value ? ', "value": "' + t.value + '"' : "") + "}").length; }

  function run(i) {
    var id = ++runId, t = TASKS[i];
    var later = function (ms, fn) { setTimeout(function () { if (id === runId) fn(); }, reduce ? 0 : ms); };
    resetPage();
    status.textContent = "Reading the page and numbering its elements";
    later(350, function () { page.classList.add("tagged"); });
    later(1100, function () { status.textContent = "Choosing 1 of 9 elements for: " + t.text; });
    later(1900, function () {
      $$(".cand", page).forEach(function (c) {
        if (+c.getAttribute("data-n") === t.pick) c.classList.add("pick"); else c.classList.add("dim");
      });
      var n = jsonLen(t), k = 0;
      (function type() {
        if (id !== runId) return;
        k = reduce ? n : Math.min(n, k + 3);
        jsonEl.innerHTML = jsonHTML(t, k);
        if (k < n) setTimeout(type, 18); else done();
      })();
    });
    function done() {
      conf.hidden = false;
      confText.textContent = "confidence " + t.conf.toFixed(2) + " (illustrative)";
      later(60, function () { meter.style.width = Math.round(t.conf * 100) + "%"; });
      later(650, function () {
        var el = t.effect();
        if (!reduce) { el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash"); }
        status.textContent = "Done. The browser carried out the action.";
      });
    }
  }
  $$(".tasks button").forEach(function (b) {
    b.addEventListener("click", function () {
      $$(".tasks button").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
      run(+b.getAttribute("data-task"));
    });
  });
  run(0);

  /* ---------------- recorded run ---------------- */
  var SHOTS = [
    { alt: "Wikipedia main page before the agent acts", cap: "Step 0 of 3. The agent starts on Wikipedia's main page." },
    { alt: "Wikipedia main page with Machine Learning typed into the search box", cap: "Step 1 of 3. TYPE into element 47, the search box: \"Machine Learning\"." },
    { alt: "Search box now reads Machine learning after picking the suggestion", cap: "Step 2 of 3. CLICK element 52, the matching search suggestion." },
    { alt: "The Machine learning article on Wikipedia", cap: "Step 3 of 3. CLICK element 41: the Machine learning article is open." }
  ];
  var runBtns = $$("#runsteps button"), shotImg = $("#shotimg"), shotCap = $("#shotcap"), cur = 0;
  function show(i) {
    cur = i;
    runBtns.forEach(function (b, j) { if (j === i) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
    shotImg.src = "assets/run/step" + i + ".png"; shotImg.alt = SHOTS[i].alt; shotCap.textContent = SHOTS[i].cap;
  }
  runBtns.forEach(function (b, i) {
    b.addEventListener("click", function () { show(i); });
    b.addEventListener("keydown", function (e) {
      var j = e.key === "ArrowDown" || e.key === "ArrowRight" ? Math.min(3, i + 1)
            : e.key === "ArrowUp" || e.key === "ArrowLeft" ? Math.max(0, i - 1) : -1;
      if (j >= 0) { e.preventDefault(); show(j); runBtns[j].focus(); }
    });
  });
  for (var p = 1; p < 4; p++) { var im = new Image(); im.src = "assets/run/step" + p + ".png"; }

  /* ---------------- chart helpers ---------------- */
  var tip = $("#tip");
  function css(v) { return getComputedStyle(root).getPropertyValue(v).trim(); }
  function el(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, str, cls, anchor) {
    var t = el("text", { x: x, y: y, "class": cls || "", "text-anchor": anchor || "start" }, parent);
    t.textContent = str; return t;
  }
  function showTip(html, x, y, host) {
    tip.innerHTML = html; tip.classList.add("on");
    var r = host.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
    var left = r.left + window.scrollX + x + 14, top = r.top + window.scrollY + y - th - 10;
    if (left + tw > window.scrollX + document.documentElement.clientWidth - 8) left = r.left + window.scrollX + x - tw - 14;
    if (top < window.scrollY + 8) top = r.top + window.scrollY + y + 14;
    tip.style.left = left + "px"; tip.style.top = top + "px";
  }
  function hideTip() { tip.classList.remove("on"); }
  function barPath(x0, y, w, h) {          // square at the baseline, 4px rounded data end
    var r = Math.min(4, w, h / 2);
    if (w <= 0) return "";
    return "M" + x0 + "," + y + "h" + (w - r) + "a" + r + "," + r + " 0 0 1 " + r + "," + r +
           "v" + (h - 2 * r) + "a" + r + "," + r + " 0 0 1 " + (-r) + "," + r + "h" + (-(w - r)) + "z";
  }

  var SPLITS = [["test_task", "Cross-Task"], ["test_website", "Cross-Website"], ["test_domain", "Cross-Domain"]];
  var MODELS = [["zeroshot", "Zero-shot", "--orange"], ["finetuned", "Fine-tuned", "--blue"]];
  var imgMode = "img";

  /* grouped horizontal bars: step success per split */
  function drawBars() {
    var host = $("#bars"); host.innerHTML = "";
    var W = Math.max(300, host.clientWidth), labW = W < 420 ? 96 : 112, padR = 44;
    var bh = 18, gap = 2, groupGap = 22, top = 6;
    var H = top + SPLITS.length * (2 * bh + gap) + (SPLITS.length - 1) * groupGap + 28;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img",
      "aria-label": "Step success by split, zero-shot versus fine-tuned. Values are also in the table view." }, host);
    var x = function (v) { return labW + (W - labW - padR) * v / 100; };
    var plotB = H - 22, g = el("g", { "class": "grid" }, svg), ax = el("g", { "class": "axis" }, svg);
    [0, 25, 50, 75, 100].forEach(function (v) {
      el("line", { x1: x(v), x2: x(v), y1: 0, y2: plotB }, g);
      text(ax, x(v), H - 6, v + "%", "tick", "middle");
    });
    SPLITS.forEach(function (s, i) {
      var gy = top + i * (2 * bh + gap + groupGap);
      text(svg, 0, gy + bh + gap / 2 + 4, s[1], "rowlab");
      MODELS.forEach(function (m, j) {
        var d = D.results[m[0] + "_" + imgMode + "_" + s[0]], y = gy + j * (bh + gap);
        el("path", { d: barPath(x(0), y, x(d.step) - x(0), bh), fill: css(m[2]) }, svg);
        text(svg, x(d.step) + 6, y + bh / 2 + 4.5, d.step.toFixed(1), "val");
        var hit = el("rect", { x: labW, y: y - gap / 2, width: W - labW, height: bh + gap, "class": "hit", tabindex: 0,
          "aria-label": s[1] + ", " + m[1] + ": step success " + d.step + "%, element " + d.element + "%" }, svg);
        var html = '<b><span class="sw" style="background:' + css(m[2]) + '"></span>' + m[1] + ", " + s[1] + "</b><br>Step success " +
                   d.step.toFixed(1) + "%<br>Element " + d.element.toFixed(1) + "%, action type " + d.action.toFixed(1) + "%";
        var on = function () { showTip(html, x(d.step), y, host); };
        hit.addEventListener("mouseenter", on); hit.addEventListener("focus", on);
        hit.addEventListener("mouseleave", hideTip); hit.addEventListener("blur", hideTip);
      });
    });
  }

  /* line chart with crosshair; series = [{name, color, pts:[[x,y]...], label}] */
  function lineChart(host, o) {
    host.innerHTML = "";
    var W = Math.max(300, host.clientWidth), H = o.height || 260, L = 40, R = o.padR || 92, T = 12, B = 30;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img", tabindex: 0, "aria-label": o.aria }, host);
    var x = function (v) { return L + (W - L - R) * (v - o.x0) / (o.x1 - o.x0); };
    var y = function (v) { return T + (H - T - B) * (1 - (v - o.y0) / (o.y1 - o.y0)); };
    var g = el("g", { "class": "grid" }, svg), ax = el("g", { "class": "axis" }, svg);
    o.yTicks.forEach(function (v) { el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v) }, g); text(ax, L - 8, y(v) + 4, o.yFmt(v), "tick", "end"); });
    o.xTicks.forEach(function (v) { text(ax, x(v), H - 8, o.xFmt(v), "tick", "middle"); });
    if (o.marks) o.marks(svg, x, y, T, H - B);
    o.series.forEach(function (s) {
      (s.segments || [s.pts]).forEach(function (pts) {
        el("polyline", { points: pts.map(function (p) { return x(p[0]) + "," + y(p[1]); }).join(" "), fill: "none",
          stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
      });
      if (s.label) {
        var last = s.pts[s.pts.length - 1];
        el("circle", { cx: x(last[0]), cy: y(last[1]), r: 4.5, fill: s.color, stroke: css("--page"), "stroke-width": 2 }, svg);
        text(svg, x(last[0]) + 9, y(last[1]) + 4, s.label, "endlab");
      }
    });
    if (o.annotate) o.annotate(svg, x, y);
    var cross = el("line", { "class": "cross", x1: 0, x2: 0, y1: T, y2: H - B, opacity: 0 }, svg);
    var dots = o.series.map(function (s) { return el("circle", { r: 4.5, fill: s.color, stroke: css("--page"), "stroke-width": 2, opacity: 0 }, svg); });
    var xs = o.series[0].pts.map(function (p) { return p[0]; }), idx = xs.length - 1;
    function at(i) {
      idx = Math.max(0, Math.min(xs.length - 1, i));
      var px = x(xs[idx]);
      cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("opacity", 1);
      var ys = [];
      o.series.forEach(function (s, k) {
        var p = s.pts[idx]; dots[k].setAttribute("cx", px); dots[k].setAttribute("cy", y(p[1])); dots[k].setAttribute("opacity", 1);
        ys.push(y(p[1]));
      });
      showTip(o.tip(idx), px, Math.min.apply(null, ys), host);
    }
    function off() { cross.setAttribute("opacity", 0); dots.forEach(function (d) { d.setAttribute("opacity", 0); }); hideTip(); }
    var hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", function (e) {
      var r = svg.getBoundingClientRect(), mx = (e.clientX - r.left) * W / r.width, best = 0;
      xs.forEach(function (v, i) { if (Math.abs(x(v) - mx) < Math.abs(x(xs[best]) - mx)) best = i; });
      at(best);
    });
    hit.addEventListener("mouseleave", off);
    svg.addEventListener("focus", function () { at(idx); });
    svg.addEventListener("blur", off);
    svg.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight") { e.preventDefault(); at(idx + (o.keyStep || 1)); }
      if (e.key === "ArrowLeft") { e.preventDefault(); at(idx - (o.keyStep || 1)); }
    });
  }

  function drawCoverage() {
    var z = D.coverage["zeroshot_" + imgMode], f = D.coverage["finetuned_" + imgMode];
    lineChart($("#coverage"), {
      x0: 5, x1: 100, y0: 0, y1: 100, height: 268,
      yTicks: [0, 25, 50, 75, 100], yFmt: function (v) { return v + "%"; },
      xTicks: [5, 25, 50, 75, 100], xFmt: function (v) { return v === 5 ? "top 5%" : v === 100 ? "all" : v + "%"; },
      aria: "Share of steps fully correct, keeping only the most confident ones. Use the arrow keys to read values.",
      series: [
        { name: "Fine-tuned", color: css("--blue"), pts: f, label: "Fine-tuned" },
        { name: "Zero-shot", color: css("--orange"), pts: z, label: "Zero-shot" }
      ],
      annotate: function (svg, x, y) {
        var p = f[3];                                   // the 20% point
        el("circle", { cx: x(p[0]), cy: y(p[1]), r: 4.5, fill: css("--blue"), stroke: css("--page"), "stroke-width": 2 }, svg);
        var narrow = svg.viewBox.baseVal.width < 520;   // two lines, set lower, on phones
        var ly = y(p[1]) + (narrow ? 66 : 46);         // below the line, joined by a leader
        el("line", { x1: x(p[0]), x2: x(p[0]), y1: y(p[1]) + 7, y2: ly - 13, stroke: css("--ink-2"), "stroke-width": 1 }, svg);
        var msg = p[1].toFixed(1) + "% right on its most confident 20%";
        if (narrow) {
          text(svg, x(5), ly, p[1].toFixed(1) + "% right on its", "endlab");
          text(svg, x(5), ly + 16, "most confident 20%", "endlab");
        } else {
          text(svg, x(p[0]) - 4, ly, msg, "endlab");
        }
      },
      tip: function (i) {
        return "<b>Most confident " + f[i][0] + "% of steps</b><br>" +
          '<span class="sw" style="background:' + css("--blue") + '"></span>Fine-tuned ' + f[i][1].toFixed(1) + "% right<br>" +
          '<span class="sw" style="background:' + css("--orange") + '"></span>Zero-shot ' + z[i][1].toFixed(1) + "% right";
      }
    });
  }

  function drawLoss() {
    var pts = D.loss.map(function (r) { return [r[0], r[2]]; });
    var e1 = D.loss.filter(function (r) { return r[1] === 1; }).map(function (r) { return [r[0], r[2]]; });
    var e2 = D.loss.filter(function (r) { return r[1] === 2; }).map(function (r) { return [r[0], r[2]]; });
    lineChart($("#loss"), {
      x0: 1, x1: pts[pts.length - 1][0], y0: 0, y1: 1.8, height: 240, padR: 20, keyStep: 5,
      yTicks: [0, 0.5, 1, 1.5], yFmt: function (v) { return v.toFixed(1); },
      xTicks: [1, 100, 200, 300, 400], xFmt: function (v) { return v === 1 ? "update 1" : String(v); },
      aria: "Training loss, running average within each epoch, across 487 optimizer updates. Use the arrow keys to read values.",
      series: [{ name: "Loss", color: css("--blue"), pts: pts, segments: [e1, e2] }],
      marks: function (svg, x, y, top, bottom) {
        var bx = x(e2[0][0]);
        el("line", { x1: bx, x2: bx, y1: top, y2: bottom, stroke: css("--rule-strong"), "stroke-width": 1 }, svg);
        text(svg, bx + 6, top + 12, "Epoch 2 starts", "tick");
      },
      annotate: function (svg, x, y) {
        [e1[e1.length - 1], e2[e2.length - 1]].forEach(function (p, i) {
          el("circle", { cx: x(p[0]), cy: y(p[1]), r: 4.5, fill: css("--blue"), stroke: css("--page"), "stroke-width": 2 }, svg);
          text(svg, x(p[0]) - 6, y(p[1]) - 10, "epoch " + (i + 1) + ": " + p[1].toFixed(2), "endlab", "end");
        });
      },
      tip: function (i) {
        var r = D.loss[i];
        return "<b>Update " + r[0] + ", epoch " + r[1] + "</b><br>Running loss " + r[2].toFixed(3);
      }
    });
  }

  function fillTable() {
    var rows = [];
    MODELS.forEach(function (m) {
      SPLITS.forEach(function (s) {
        var d = D.results[m[0] + "_" + imgMode + "_" + s[0]];
        rows.push("<tr><td>" + m[1] + "</td><td>" + s[1] + "</td><td>" + d.element.toFixed(1) + "</td><td>" + d.action.toFixed(1) +
          "</td><td>" + d.step.toFixed(1) + "</td><td>" + d.recall.toFixed(1) + "</td><td>" + d.ece.toFixed(2) + "</td><td>" + d.auroc.toFixed(2) + "</td></tr>");
      });
    });
    $("#tbody").innerHTML = rows.join("");
  }

  function drawCharts() { drawBars(); drawCoverage(); drawLoss(); fillTable(); }

  $$(".seg button").forEach(function (b) {
    b.addEventListener("click", function () {
      imgMode = b.getAttribute("data-img");
      $$(".seg button").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
      drawBars(); drawCoverage(); fillTable();
    });
  });
  var tt = $("#tabletoggle");
  tt.addEventListener("click", function () {
    var open = tt.getAttribute("aria-expanded") === "true";
    tt.setAttribute("aria-expanded", String(!open));
    $("#resulttable").hidden = open;
    tt.textContent = open ? "Show as a table" : "Hide the table";
  });

  var rz;
  window.addEventListener("resize", function () { clearTimeout(rz); rz = setTimeout(drawCharts, 120); });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () { syncThemeLabel(); drawCharts(); });
  drawCharts();

  /* ---------------- copy buttons ---------------- */
  $$(".copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var code = b.parentNode.querySelector("pre").innerText;
      navigator.clipboard.writeText(code).then(function () {
        b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1500);
      }, function () { b.textContent = "Select and copy"; });
    });
  });
})();
