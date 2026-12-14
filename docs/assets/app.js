/* Web VLA Agent project site: confidence strip, stage tabs, recorded run, charts.
   No dependencies. All numbers come from assets/data.js, which
   web_vla_agent/scripts/build_site_data.py builds from results/table1. */
(function () {
  "use strict";
  var D = window.VLA_DATA;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var NS = "http://www.w3.org/2000/svg";
  var root = document.documentElement;
  var fmt = new Intl.NumberFormat("en-US");
  var pct = function (v) { return v.toFixed(1) + "%"; };

  /* ---------------- URL state ---------------- */
  var params = new URLSearchParams(location.search);
  var state = {
    model: params.get("model") === "zeroshot" ? "zeroshot" : "finetuned",
    act: Math.min(100, Math.max(5, Math.round((+params.get("act") || 50) / 5) * 5)),
    shot: params.get("shot") === "noimg" ? "noimg" : "img"
  };
  function syncURL() {
    var p = new URLSearchParams();
    if (state.model !== "finetuned") p.set("model", state.model);
    if (state.act !== 50) p.set("act", state.act);
    if (state.shot !== "img") p.set("shot", state.shot);
    var q = p.toString();
    history.replaceState(null, "", location.pathname + (q ? "?" + q : "") + location.hash);
  }

  /* ---------------- theme ---------------- */
  var themeBtn = $("#theme");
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
    drawAll();
  });
  syncThemeLabel();

  /* ---------------- helpers ---------------- */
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
    if (top < window.scrollY + 8) top = r.top + window.scrollY + y + 18;
    tip.style.left = left + "px"; tip.style.top = top + "px";
  }
  function hideTip() { tip.classList.remove("on"); }

  /* ---------------- the confidence strip ---------------- */
  var strip = $("#strip"), slider = $("#act"), cells = [], layout = null;

  function drawStrip() {
    var steps = D.steps[state.model], n = steps.length;
    var W = Math.max(280, strip.clientWidth);
    var gap = 2, cell = W < 480 ? 7 : W < 800 ? 9 : 10;
    var cols = Math.floor((W + gap) / (cell + gap));
    var rows = Math.ceil(n / cols);
    var H = rows * (cell + gap) - gap;
    strip.innerHTML = "";
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img",
      "aria-label": n + " test steps sorted by confidence; the readout above gives the numbers for the chosen cut." }, strip);
    var on = css("--blue"), off = css("--miss");
    var x0 = Math.floor((W - (cols * (cell + gap) - gap)) / 2);
    cells = steps.map(function (s, i) {
      var c = i % cols, r = Math.floor(i / cols);
      return el("rect", { x: x0 + c * (cell + gap), y: r * (cell + gap), width: cell, height: cell, rx: 1.5,
        fill: s[1] ? on : off }, svg);
    });
    layout = { cols: cols, cell: cell, gap: gap, x0: x0, n: n, W: W, rows: rows,
               cut: el("path", { fill: "none", stroke: css("--ink"), "stroke-width": 2, "stroke-linejoin": "round" }, svg) };
    updateStrip();
  }

  function updateStrip() {
    var steps = D.steps[state.model], n = steps.length;
    var k = Math.max(1, Math.round(n * state.act / 100));
    var right = 0, rightAll = 0;
    for (var i = 0; i < n; i++) {
      if (steps[i][1]) { rightAll++; if (i < k) right++; }
      if (cells[i]) cells[i].setAttribute("opacity", i < k ? 1 : 0.32);
    }
    var back = n - k, backRight = rightAll - right;
    if (layout) {                                   // a stepped line between acted-on and handed-back
      var p = layout.cell + layout.gap, h = layout.gap / 2, L0 = layout.x0 - h, R0 = layout.x0 + layout.cols * p - h;
      var r = Math.floor(k / layout.cols), c = k % layout.cols, d = "";
      if (k < n) {
        d = c === 0 ? "M" + L0 + "," + (r * p - h) + "H" + R0
          : "M" + L0 + "," + ((r + 1) * p - h) + "H" + (layout.x0 + c * p - h) + "V" + (r * p - h) + "H" + R0;
      }
      layout.cut.setAttribute("d", d);
    }
    $("#actout").textContent = state.act + "%";
    $("#r-acc").textContent = pct(100 * right / k);
    $("#r-acc-s").textContent = "of " + fmt.format(k) + " steps it acts on";
    $("#r-conf").textContent = "≥ " + steps[k - 1][0].toFixed(3);
    $("#r-back").textContent = fmt.format(back);
    $("#r-back-s").textContent = back ? "steps, " + Math.round(100 * backRight / back) + "% of them right" : "none: it acts on every step";
    slider.setAttribute("aria-valuetext", state.act + "% of steps, " + pct(100 * right / k) + " right");
  }

  strip.addEventListener("mousemove", function (e) {
    if (!layout) return;
    var svg = strip.firstChild, r = svg.getBoundingClientRect(), s = layout.W / r.width;
    var mx = (e.clientX - r.left) * s - layout.x0, my = (e.clientY - r.top) * s, p = layout.cell + layout.gap;
    var c = Math.floor(mx / p), row = Math.floor(my / p), i = row * layout.cols + c;
    if (c < 0 || c >= layout.cols || i < 0 || i >= layout.n) { hideTip(); return; }
    var st = D.steps[state.model][i], k = Math.round(layout.n * state.act / 100);
    showTip("<b>Rank " + fmt.format(i + 1) + " of " + fmt.format(layout.n) + "</b><br>Confidence " + st[0].toFixed(4) +
      "<br>" + (st[1] ? "Fully correct" : "Wrong") + ", " + (i < k ? "acted on" : "handed back"),
      (c * p + layout.x0 + layout.cell / 2) / s, (row * p) / s, strip);
  });
  strip.addEventListener("mouseleave", hideTip);

  slider.value = state.act;
  slider.addEventListener("input", function () { state.act = +slider.value; updateStrip(); syncURL(); });
  $$("[data-model]").forEach(function (b) {
    b.addEventListener("click", function () {
      state.model = b.getAttribute("data-model");
      $$("[data-model]").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
      drawStrip(); syncURL();
    });
    b.setAttribute("aria-pressed", String(b.getAttribute("data-model") === state.model));
  });

  /* ---------------- stage tabs ---------------- */
  var tabs = $$('[role="tab"]');
  function selectTab(t, focus) {
    tabs.forEach(function (x) {
      var on = x === t;
      x.setAttribute("aria-selected", String(on));
      x.tabIndex = on ? 0 : -1;
      $("#" + x.getAttribute("aria-controls")).hidden = !on;
    });
    if (focus) t.focus();
  }
  tabs.forEach(function (t, i) {
    t.addEventListener("click", function () { selectTab(t); });
    t.addEventListener("keydown", function (e) {
      var j = { ArrowDown: i + 1, ArrowRight: i + 1, ArrowUp: i - 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
      if (j === undefined) return;
      e.preventDefault();
      selectTab(tabs[(j + tabs.length) % tabs.length], true);
    });
  });

  /* ---------------- recorded run ---------------- */
  var SHOTS = [
    { alt: "Wikipedia main page before the agent acts", cap: "Step 0 of 3. The agent starts on Wikipedia’s main page." },
    { alt: "Wikipedia main page with Machine Learning typed into the search box", cap: "Step 1 of 3. TYPE into element 47, the search box: “Machine Learning”." },
    { alt: "Search box now reads Machine learning after picking the suggestion", cap: "Step 2 of 3. CLICK element 52, the matching search suggestion." },
    { alt: "The Machine learning article on Wikipedia", cap: "Step 3 of 3. CLICK element 41: the Machine learning article is open." }
  ];
  var runBtns = $$("#runsteps button"), shotImg = $("#shotimg"), shotCap = $("#shotcap");
  function show(i) {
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

  /* ---------------- results ---------------- */
  var SPLITS = [["test_task", "Cross-Task"], ["test_website", "Cross-Website"], ["test_domain", "Cross-Domain"]];
  var MODELS = [["zeroshot", "Zero-shot", "--orange"], ["finetuned", "Fine-tuned", "--blue"]];

  function barPath(x0, y, w, h) {          // square at the baseline, 4px rounded data end
    var r = Math.min(4, w, h / 2);
    if (w <= 0) return "";
    return "M" + x0 + "," + y + "h" + (w - r) + "a" + r + "," + r + " 0 0 1 " + r + "," + r +
           "v" + (h - 2 * r) + "a" + r + "," + r + " 0 0 1 " + (-r) + "," + r + "h" + (-(w - r)) + "z";
  }

  function drawBars() {
    var host = $("#bars"); host.innerHTML = "";
    var W = Math.max(300, host.clientWidth), labW = W < 420 ? 96 : 112, padR = 44;
    var bh = 18, gap = 2, groupGap = 22, top = 6;
    var H = top + SPLITS.length * (2 * bh + gap) + (SPLITS.length - 1) * groupGap + 28;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img",
      "aria-label": "Step success by split, zero-shot versus fine-tuned. Values are also in the table view." }, host);
    var x = function (v) { return labW + (W - labW - padR) * v / 100; };
    var plotB = H - 22, g = el("g", { "class": "grid" }, svg);
    [0, 25, 50, 75, 100].forEach(function (v) {
      el("line", { x1: x(v), x2: x(v), y1: 0, y2: plotB }, g);
      text(svg, x(v), H - 6, v + "%", "tick", "middle");
    });
    SPLITS.forEach(function (s, i) {
      var gy = top + i * (2 * bh + gap + groupGap);
      text(svg, 0, gy + bh + gap / 2 + 4, s[1], "rowlab");
      MODELS.forEach(function (m, j) {
        var d = D.results[m[0] + "_" + state.shot + "_" + s[0]], y = gy + j * (bh + gap);
        el("path", { d: barPath(x(0), y, x(d.step) - x(0), bh), fill: css(m[2]) }, svg);
        text(svg, x(d.step) + 6, y + bh / 2 + 4.5, d.step.toFixed(1), "val");
        var hit = el("rect", { x: labW, y: y - gap / 2, width: W - labW, height: bh + gap, "class": "hit", tabindex: 0,
          "aria-label": s[1] + ", " + m[1] + ": step success " + d.step + "%, element " + d.element + "%" }, svg);
        var html = '<b><span class="sw" style="background:' + css(m[2]) + '"></span>' + m[1] + ", " + s[1] + "</b><br>Step success " +
                   pct(d.step) + "<br>Element " + pct(d.element) + ", action type " + pct(d.action);
        var on = function () { showTip(html, x(d.step), y, host); };
        hit.addEventListener("mouseenter", on); hit.addEventListener("focus", on);
        hit.addEventListener("mouseleave", hideTip); hit.addEventListener("blur", hideTip);
      });
    });
  }

  function drawCalib() {
    function avg(tag, key) {
      return SPLITS.reduce(function (a, s) { return a + D.results[tag + "_" + state.shot + "_" + s[0]][key]; }, 0) / 3;
    }
    var top20 = function (tag) { return D.coverage[tag + "_" + state.shot][3][1]; };   // the 20% point
    var rows = [
      { name: "Tells right from wrong (AUROC)", was: avg("zeroshot", "auroc").toFixed(2), now: avg("finetuned", "auroc").toFixed(2),
        what: "Chance a right answer gets a higher confidence than a wrong one. 0.5 is a coin toss, 1.0 is perfect." },
      { name: "Right on its most confident 20%", was: pct(top20("zeroshot")), now: pct(top20("finetuned")),
        what: "Accuracy on the fifth of steps it was surest about, pooled over the three splits." },
      { name: "Calibration error (ECE)", was: avg("zeroshot", "ece").toFixed(2), now: avg("finetuned", "ece").toFixed(2),
        what: "Gap between how sure it is and how often it’s right; lower is better. It is still overconfident." }
    ];
    $("#calib").innerHTML = rows.map(function (r) {
      return '<div class="row"><span class="name">' + r.name + '</span><span class="nums"><span class="was">' + r.was +
        '</span> to <b>' + r.now + '</b></span><span class="what">' + r.what + "</span></div>";
    }).join("");
  }

  /* accuracy among the X% most confident steps, zero-shot vs fine-tuned */
  function drawCoverage() {
    var host = $("#coverage"); host.innerHTML = "";
    var z = D.coverage["zeroshot_" + state.shot], f = D.coverage["finetuned_" + state.shot];
    var W = Math.max(300, host.clientWidth), H = 268, L = 40, R = 92, T = 12, B = 30;
    var narrow = W < 520;
    var x = function (v) { return L + (W - L - R) * (v - 5) / 95; };
    var y = function (v) { return T + (H - T - B) * (1 - v / 100); };
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img", tabindex: 0,
      "aria-label": "Share of steps fully correct, keeping only the most confident ones. Use the arrow keys to read values." }, host);
    var g = el("g", { "class": "grid" }, svg);
    [0, 25, 50, 75, 100].forEach(function (v) {
      el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v) }, g);
      text(svg, L - 8, y(v) + 4, v + "%", "tick", "end");
    });
    [5, 25, 50, 75, 100].forEach(function (v) {
      text(svg, x(v), H - 8, v === 5 ? "top 5%" : v === 100 ? "all" : v + "%", "tick", "middle");
    });
    var surface = css("--page");
    var series = [{ name: "Fine-tuned", color: css("--blue"), pts: f }, { name: "Zero-shot", color: css("--orange"), pts: z }];
    series.forEach(function (s) {
      el("polyline", { points: s.pts.map(function (p) { return x(p[0]) + "," + y(p[1]); }).join(" "), fill: "none",
        stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
      var last = s.pts[s.pts.length - 1];
      el("circle", { cx: x(last[0]), cy: y(last[1]), r: 4.5, fill: s.color, stroke: surface, "stroke-width": 2 }, svg);
      text(svg, x(last[0]) + 9, y(last[1]) + 4, s.name, "endlab");
    });
    // call out the 20% point, joined to the line by a leader
    var p20 = f[3], ly = y(p20[1]) + (narrow ? 66 : 46);
    el("circle", { cx: x(p20[0]), cy: y(p20[1]), r: 4.5, fill: css("--blue"), stroke: surface, "stroke-width": 2 }, svg);
    el("line", { x1: x(p20[0]), x2: x(p20[0]), y1: y(p20[1]) + 7, y2: ly - 13, stroke: css("--ink-2"), "stroke-width": 1 }, svg);
    if (narrow) {
      text(svg, x(5), ly, p20[1].toFixed(1) + "% right on its", "endlab");
      text(svg, x(5), ly + 16, "most confident 20%", "endlab");
    } else {
      text(svg, x(p20[0]) - 4, ly, p20[1].toFixed(1) + "% right on its most confident 20%", "endlab");
    }
    // crosshair and tooltip, by mouse or arrow keys
    var cross = el("line", { "class": "cross", y1: T, y2: H - B, opacity: 0 }, svg);
    var dots = series.map(function (s) { return el("circle", { r: 4.5, fill: s.color, stroke: surface, "stroke-width": 2, opacity: 0 }, svg); });
    var idx = 3;
    function at(i) {
      idx = Math.max(0, Math.min(f.length - 1, i));
      var px = x(f[idx][0]);
      cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("opacity", 1);
      series.forEach(function (s, k) { dots[k].setAttribute("cx", px); dots[k].setAttribute("cy", y(s.pts[idx][1])); dots[k].setAttribute("opacity", 1); });
      showTip("<b>Most confident " + f[idx][0] + "% of steps</b><br>" +
        '<span class="sw" style="background:' + css("--blue") + '"></span>Fine-tuned ' + pct(f[idx][1]) + " right<br>" +
        '<span class="sw" style="background:' + css("--orange") + '"></span>Zero-shot ' + pct(z[idx][1]) + " right",
        px, y(f[idx][1]), host);
    }
    function off() { cross.setAttribute("opacity", 0); dots.forEach(function (d) { d.setAttribute("opacity", 0); }); hideTip(); }
    var hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", function (e) {
      var r = svg.getBoundingClientRect(), mx = (e.clientX - r.left) * W / r.width, best = 0;
      f.forEach(function (p, i) { if (Math.abs(x(p[0]) - mx) < Math.abs(x(f[best][0]) - mx)) best = i; });
      at(best);
    });
    hit.addEventListener("mouseleave", off);
    svg.addEventListener("focus", function () { at(idx); });
    svg.addEventListener("blur", off);
    svg.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight") { e.preventDefault(); at(idx + 1); }
      if (e.key === "ArrowLeft") { e.preventDefault(); at(idx - 1); }
    });
  }

  function fillTable() {
    var rows = [];
    MODELS.forEach(function (m) {
      SPLITS.forEach(function (s) {
        var d = D.results[m[0] + "_" + state.shot + "_" + s[0]];
        rows.push("<tr><td>" + m[1] + "</td><td>" + s[1] + "</td><td>" + d.element.toFixed(1) + "</td><td>" + d.action.toFixed(1) +
          "</td><td>" + d.step.toFixed(1) + "</td><td>" + d.recall.toFixed(1) + "</td><td>" + d.ece.toFixed(2) + "</td><td>" + d.auroc.toFixed(2) + "</td></tr>");
      });
    });
    $("#tbody").innerHTML = rows.join("");
  }

  $$("[data-img]").forEach(function (b) {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-img") === state.shot));
    b.addEventListener("click", function () {
      state.shot = b.getAttribute("data-img");
      $$("[data-img]").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
      drawBars(); drawCoverage(); drawCalib(); fillTable(); syncURL();
    });
  });
  var tt = $("#tabletoggle");
  tt.addEventListener("click", function () {
    var open = tt.getAttribute("aria-expanded") === "true";
    tt.setAttribute("aria-expanded", String(!open));
    $("#resulttable").hidden = open;
    tt.textContent = open ? "Show as a table" : "Hide the table";
  });

  /* ---------------- training loss ---------------- */
  function drawLoss() {
    var host = $("#loss"); host.innerHTML = "";
    var rowsAll = D.loss, e1 = [], e2 = [];
    rowsAll.forEach(function (r) { (r[1] === 1 ? e1 : e2).push([r[0], r[2]]); });
    var W = Math.max(300, host.clientWidth), H = 240, L = 40, R = 20, T = 12, B = 30;
    var x1 = rowsAll[rowsAll.length - 1][0];
    var x = function (v) { return L + (W - L - R) * (v - 1) / (x1 - 1); };
    var y = function (v) { return T + (H - T - B) * (1 - v / 1.8); };
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img", tabindex: 0,
      "aria-label": "Training loss, running average within each epoch, over " + x1 + " optimizer updates. Use the arrow keys to read values." }, host);
    var g = el("g", { "class": "grid" }, svg);
    [0, 0.5, 1, 1.5].forEach(function (v) { el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v) }, g); text(svg, L - 8, y(v) + 4, v.toFixed(1), "tick", "end"); });
    [1, 100, 200, 300, 400].forEach(function (v) { text(svg, x(v), H - 8, v === 1 ? "update 1" : String(v), "tick", "middle"); });
    var bx = x(e2[0][0]);
    el("line", { x1: bx, x2: bx, y1: T, y2: H - B, stroke: css("--rule-strong"), "stroke-width": 1 }, svg);
    text(svg, bx + 6, T + 12, "Epoch 2 starts", "tick");
    var blue = css("--blue");
    [e1, e2].forEach(function (pts, i) {
      el("polyline", { points: pts.map(function (p) { return x(p[0]) + "," + y(p[1]); }).join(" "), fill: "none",
        stroke: blue, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
      var p = pts[pts.length - 1];
      el("circle", { cx: x(p[0]), cy: y(p[1]), r: 4.5, fill: blue, stroke: css("--raise"), "stroke-width": 2 }, svg);
      text(svg, x(p[0]) - 6, y(p[1]) - 10, "epoch " + (i + 1) + ": " + p[1].toFixed(2), "endlab", "end");
    });
    var cross = el("line", { "class": "cross", y1: T, y2: H - B, opacity: 0 }, svg);
    var dot = el("circle", { r: 4.5, fill: blue, stroke: css("--raise"), "stroke-width": 2, opacity: 0 }, svg);
    var idx = rowsAll.length - 1;
    function at(i) {
      idx = Math.max(0, Math.min(rowsAll.length - 1, i));
      var r = rowsAll[idx], px = x(r[0]);
      cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("opacity", 1);
      dot.setAttribute("cx", px); dot.setAttribute("cy", y(r[2])); dot.setAttribute("opacity", 1);
      showTip("<b>Update " + r[0] + ", epoch " + r[1] + "</b><br>Running loss " + r[2].toFixed(3), px, y(r[2]), host);
    }
    function off() { cross.setAttribute("opacity", 0); dot.setAttribute("opacity", 0); hideTip(); }
    var hit = el("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", function (e) {
      var r = svg.getBoundingClientRect(), mx = (e.clientX - r.left) * W / r.width;
      var v = 1 + (mx - L) / (W - L - R) * (x1 - 1), best = 0, bd = Infinity;
      rowsAll.forEach(function (row, i) { var d = Math.abs(row[0] - v); if (d < bd) { bd = d; best = i; } });
      at(best);
    });
    hit.addEventListener("mouseleave", off);
    svg.addEventListener("focus", function () { at(idx); });
    svg.addEventListener("blur", off);
    svg.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight") { e.preventDefault(); at(idx + 5); }
      if (e.key === "ArrowLeft") { e.preventDefault(); at(idx - 5); }
    });
  }

  /* ---------------- copy buttons ---------------- */
  $$(".copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var code = b.parentNode.querySelector("pre").innerText;
      navigator.clipboard.writeText(code).then(function () {
        b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1500);
      }, function () { b.textContent = "Select and copy"; });
    });
  });

  function drawAll() { drawStrip(); drawBars(); drawCoverage(); drawCalib(); fillTable(); drawLoss(); }
  var rz, lastW = window.innerWidth;
  window.addEventListener("resize", function () {
    if (window.innerWidth === lastW) return;           // ignore mobile toolbar height changes
    lastW = window.innerWidth; clearTimeout(rz); rz = setTimeout(drawAll, 120);
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () { syncThemeLabel(); drawAll(); });
  drawAll();
})();
