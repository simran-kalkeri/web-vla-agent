/* The hero: one agent step on the recorded Wikipedia run, played on a loop.
   Look (screenshot), Shortlist (numbered element boxes), Ask, Decide (the
   JSON answer is typed out), Act (the next real screenshot). Boxes are in the
   screenshot's own 1280x720 pixels. Candidates [0] to [2] are the real
   prompt-builder output for this page; the dashed boxes stand for the rest
   of the shortlist, which goes up to [63]. */
(function () {
  "use strict";
  var eye = document.getElementById("eye");
  if (!eye) return;
  var marks = document.getElementById("marks");
  var out = document.getElementById("eye-out");
  var phases = Array.prototype.slice.call(document.querySelectorAll("#eye-phases li"));

  var W = 1280, H = 720;
  var BOXES = [
    { n: 0, r: [292, 17, 696, 49], chosen: true },
    { n: 1, r: [696, 17, 766, 49] },
    { n: 2, r: [982, 21, 1062, 45] },
    { r: [1072, 23, 1174, 43] }, { r: [1176, 23, 1220, 43] }, { r: [38, 20, 70, 46] },
    { r: [40, 99, 114, 122] }, { r: [124, 99, 156, 122] }, { r: [714, 99, 754, 122] },
    { r: [764, 99, 846, 122] }, { r: [856, 99, 938, 122] }, { r: [948, 99, 1003, 122] },
    { r: [531, 158, 650, 191] }, { r: [400, 199, 524, 219] }, { r: [554, 199, 666, 219] },
    { r: [260, 321, 517, 343] }, { r: [1038, 213, 1104, 236] }, { r: [1038, 245, 1124, 268] },
    { r: [1132, 137, 1172, 158] }, { r: [602, 428, 738, 448] }
  ];
  BOXES.forEach(function (b, i) {
    var d = document.createElement("div");
    d.className = "mark" + (b.n != null ? " num" : "") + (b.chosen ? " chosen" : "");
    d.style.left = (b.r[0] / W * 100) + "%";
    d.style.top = (b.r[1] / H * 100) + "%";
    d.style.width = ((b.r[2] - b.r[0]) / W * 100) + "%";
    d.style.height = ((b.r[3] - b.r[1]) / H * 100) + "%";
    d.style.transitionDelay = (i * 40) + "ms";
    if (b.n != null) { var t = document.createElement("b"); t.textContent = "[" + b.n + "]"; d.appendChild(t); }
    marks.appendChild(d);
  });

  var ANSWER = '{"action": "TYPE", "candidate": 0, "value": "Machine Learning"}';
  var ORDER = ["look", "list", "ask", "decide", "act"];
  var HOLD = { look: 1500, list: 1900, ask: 1300, decide: 900, act: 2600 };
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var timer = null, typing = null, step = 0, visible = true;

  function setPhase(name) {
    eye.setAttribute("data-phase", name);
    var k = ORDER.indexOf(name);
    phases.forEach(function (li, i) { li.className = i === k ? "on" : i < k ? "done" : ""; });
    if (name === "look" || name === "list") out.textContent = "";
    if (name === "ask") out.textContent = "";
  }

  function typeAnswer(done) {
    var i = 0;
    clearInterval(typing);
    typing = setInterval(function () {
      i += 2;
      out.textContent = ANSWER.slice(0, i);
      if (i >= ANSWER.length) { clearInterval(typing); typing = null; done(); }
    }, 38);
  }

  function next() {
    if (!visible) { timer = null; return; }
    var name = ORDER[step];
    setPhase(name);
    step = (step + 1) % ORDER.length;
    if (name === "decide") typeAnswer(function () { timer = setTimeout(next, HOLD.decide); });
    else timer = setTimeout(next, HOLD[name]);
  }

  if (reduce) {
    setPhase("decide");
    out.textContent = ANSWER;
    return;
  }
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(function (entries) {
      visible = entries[0].isIntersecting;
      if (visible && !timer && !typing) next();
    }).observe(eye);
  } else {
    next();
  }
})();
