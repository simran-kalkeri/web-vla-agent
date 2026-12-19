/* Web VLA Agent site. Every score comes from data.js, which
   web_vla_agent/scripts/build_site_data.py builds from results/table1. */
const D = window.VLA_DATA, root = document.documentElement, $ = (id) => document.getElementById(id);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const css = (n) => getComputedStyle(root).getPropertyValue(n).trim();
const num = (v) => new Intl.NumberFormat("en-GB").format(v), clamp = (v, a, b) => Math.min(b, Math.max(a, v));

/* ---------- the game ---------- */
const TASKS = [
  ["Search for machine learning", 0, "Type in box 0."], ["Turn on dark mode", 10, "Select 10."],
  ["See who has changed this page", 6, "Click 6."], ["Make the text bigger", 9, "Select 9."],
  ["Give Wikipedia some money", 2, "Click 2."], ["Make yourself an account", 3, "Click 3."], ["Read what people say about this page", 4, "Click 4."],
];
let claw = null, turn = 0, tries = 0, wins = 0, demo = true, names = [];
const told = $("told");
function deal() { $("task").textContent = TASKS[turn % TASKS.length][0]; }
async function play(n, auto) {
  if (!claw || claw.busy) return;
  if (demo && !auto) { demo = false; if (turn === 0) { tries = wins = 0; } }
  const [, want, how] = TASKS[turn % TASKS.length], right = n === want;
  told.dataset.s = "go"; told.textContent = auto ? "Watch one first." : `Going for ${n}…`;
  const buttons = [...$("pad").children]; buttons.forEach((b, i) => { b.disabled = true; b.classList.toggle("on", i === n); });
  const ok = await claw.pick(n, right);
  if (!auto) { tries++; if (ok) wins++; }
  told.dataset.s = ok ? "yes" : "no";
  const score = tries ? ` You're ${wins} for ${tries}.` : "";
  told.textContent = ok ? `Got it! ${how}${auto ? " Now you." : score}` : `That was "${names[n]}". It slipped.${score}`;
  if (ok) { turn++; setTimeout(deal, 700); }
  const wait = setInterval(() => { if (claw.busy) return; clearInterval(wait); buttons.forEach((b) => { b.disabled = false; b.classList.remove("on"); }); }, 120);
}
deal();

import("./claw.js?v=8").then(async (m) => {
  names = m.PRIZES.map((p) => p.label);
  $("pad").replaceChildren(...m.PRIZES.map((p) => {
    const b = document.createElement("button"); b.type = "button"; b.textContent = p.n; b.setAttribute("aria-label", `${p.n}, ${p.label}`); b.title = p.label;
    b.addEventListener("click", () => play(p.n));
    b.addEventListener("pointerenter", () => claw?.point(p.n)); b.addEventListener("pointerleave", () => claw?.point(null));
    b.addEventListener("focus", () => claw?.point(p.n)); b.addEventListener("blur", () => claw?.point(null));
    return b;
  }));
  await Promise.all([document.fonts.load("400 40px Bungee"), document.fonts.load("700 40px 'Rethink Sans'")]).catch(() => {});
  claw = m.createClaw($("machine"), window.gsap, { reduced });
  claw.setNight(root.dataset.theme === "dark"); claw.onPick((n) => play(n));
  told.textContent = "Pick a number, or click a prize.";
  let last = performance.now(), on = true;
  new IntersectionObserver((e) => { on = e[0].isIntersecting; }).observe($("machine"));
  (function loop(now) { const t = now || last, dt = Math.min(0.1, (t - last) / 1000); last = t; if (on && !document.hidden) claw.render(t / 1000, dt); requestAnimationFrame(loop); })();
  if (!reduced) setTimeout(() => { if (demo && tries === 0) play(0, true); }, 1600);
}).catch((e) => { console.warn(e); $("machine").classList.add("flat"); told.textContent = "The claw machine needs WebGL, which this browser has switched off."; });

/* ---------- 1,419 balls and a gate ---------- */
const cv = $("balls"), x = cv.getContext("2d"), cut = $("cut");
let model = "finetuned", balls = [], W = 0, H = 0, C = {}, moving = 0;
function colours() { C = { ok: css("--ok"), no: css("--no"), shade: css("--tank") }; }
function pack() {
  W = cv.clientWidth; H = cv.clientHeight; const r = Math.min(devicePixelRatio || 1, 2);
  cv.width = W * r; cv.height = H * r; x.setTransform(r, 0, 0, r, 0, 0);
  const n = D.steps[model].length; let s = Math.sqrt(W * H / n * 1.15); // hexagonal packing, filled column by column
  while (Math.floor(H / s) * Math.floor((W - s * 0.2) / (s * 0.87)) < n) s *= 0.995;
  const rows = Math.floor(H / s), dx = W / Math.ceil(n / rows);
  balls = D.steps[model].map(([p, ok], i) => {
    const c = Math.floor(i / rows), j = i % rows;
    return { ok, p, x: (c + 0.5) * dx, y: H - (j + 0.5 + (c % 2 ? 0.28 : 0)) * s - (c % 2 ? 0 : 0), r: Math.min(dx * 0.56, s * 0.48), y0: balls[i]?.y0 ?? 0, v: 0, k: balls[i]?.k ?? 1 };
  });
  wake();
}
function wake() { if (!moving) { moving = 1; requestAnimationFrame(drawBalls); } }
function drawBalls() {
  const k = Math.round(balls.length * cut.value / 100); let live = false;
  x.clearRect(0, 0, W, H);
  balls.forEach((b, i) => {
    const on = i < k ? 1 : 0; // a ball hops as the gate goes past
    if (on !== b.on) { if (b.on !== undefined && !reduced) b.v = -2.5 - Math.random() * 3.5; b.on = on; }
    b.v += 0.5; b.y0 += b.v; if (b.y0 > 0) { b.y0 = 0; b.v = b.v > 2 ? -b.v * 0.35 : 0; }
    b.k += (on - b.k) * (reduced ? 1 : 0.2);
    if (b.y0 < -0.1 || Math.abs(on - b.k) > 0.02) live = true;
    const r = b.r, y = b.y + b.y0;
    x.globalAlpha = 0.3 + 0.7 * b.k; x.fillStyle = b.ok ? C.ok : C.no; x.beginPath(); x.arc(b.x, y, r, 0, 7); x.fill();
    if (!b.ok) { x.fillStyle = C.shade; x.beginPath(); x.arc(b.x, y, r * 0.42, 0, 7); x.fill(); }
    else { x.fillStyle = "#ffffff90"; x.beginPath(); x.arc(b.x - r * 0.3, y - r * 0.32, r * 0.24, 0, 7); x.fill(); }
  });
  x.globalAlpha = 1;
  if (live) requestAnimationFrame(drawBalls); else moving = 0;
}
function odds() {
  const s = D.steps[model], n = s.length, k = Math.max(1, Math.round(n * cut.value / 100)), hits = (a) => a.reduce((t, b) => t + b[1], 0);
  const a = hits(s.slice(0, k)), b = hits(s.slice(k)), left = n - k;
  $("acts").textContent = `${(100 * a / k).toFixed(1)}%`; $("acts-s").textContent = `right, on the ${num(k)} steps it acts on`;
  $("back").textContent = left ? `${Math.round(100 * b / left)}%` : "None"; $("back-s").textContent = left ? `right, on the ${num(left)} it looks at again` : "left to look at again";
  $("gate").style.left = `${k / n * 100}%`;
  cut.setAttribute("aria-valuetext", `Acts on ${cut.value}%, ${(100 * a / k).toFixed(1)}% right`);
  wake();
}
cut.addEventListener("input", odds);
document.querySelectorAll("[data-model]").forEach((b) => b.addEventListener("click", () => {
  model = b.dataset.model; document.querySelectorAll("[data-model]").forEach((q) => q.setAttribute("aria-pressed", q === b));
  pack(); if (!reduced) balls.forEach((q, i) => { q.y0 = -60 - Math.random() * H * 0.7; q.v = 0; q.on = undefined; }); odds();
}));

/* ---------- the recorded run ---------- */
const RUN = [["Start", "Wikipedia's main page.", "Wikipedia's main page"], ["Type", "Types \"Machine Learning\" in the search box.", "Machine Learning typed in the search box"],
  ["Click", "Picks the matching suggestion.", "The search box now says Machine learning"], ["Click", "The article opens.", "The Machine learning article"]];
let at = 0, auto = !reduced;
function screen(i) {
  at = i; const im = $("shot"); im.src = `assets/run/step${i}.png`; im.alt = RUN[i][2]; $("cap").textContent = RUN[i][1];
  [...$("steps").children].forEach((b, k) => b.setAttribute("aria-pressed", k === i));
}
$("steps").append(...RUN.map(([t], i) => { const b = document.createElement("button"); b.type = "button"; b.innerHTML = `<i></i>${t}`; b.addEventListener("click", () => { auto = false; screen(i); }); return b; }));
screen(0);
let seen = false; new IntersectionObserver((e) => { seen = e[0].isIntersecting; }, { threshold: 0.5 }).observe($("shot"));
setInterval(() => { if (auto && seen && !document.hidden) screen((at + 1) % 4); }, 2600);

/* ---------- tubes of 100 ---------- */
[["test_task", "New tasks"], ["test_website", "New websites"], ["test_domain", "New kinds of website"]].forEach(([key, name]) => {
  const f = document.createElement("figure"); f.innerHTML = `<figcaption>${name}</figcaption>`;
  [["zeroshot", "before"], ["finetuned", "after"]].forEach(([tag, word]) => {
    const v = D.results[`${tag}_img_${key}`].step, full = Math.floor(v); let dots = "";
    for (let i = 0; i < 100; i++) dots += `<circle cx="${(i % 5) * 20 + 14}" cy="${396 - Math.floor(i / 5) * 19.6}" r="8.6" style="--i:${i}" class="${i < full ? "in" : i === full && v % 1 >= 0.5 ? "in half" : ""}"/>`;
    f.insertAdjacentHTML("beforeend", `<div class="tube ${word}" role="img" aria-label="${name}, ${word} training: ${v}% right"><b>${v.toFixed(1)}%</b><svg viewBox="0 0 108 412"><rect x="1.5" y="1.5" width="105" height="409" rx="20"/>${dots}</svg><span>${word}</span></div>`);
  });
  $("tubes").append(f);
});
new IntersectionObserver((e, o) => { if (e[0].isIntersecting) { $("tubes").classList.add("drop"); o.disconnect(); } }, { threshold: 0.2 }).observe($("tubes"));
$("hours").textContent = D.train.epochs.reduce((a, e) => a + e.hours, 0).toFixed(1) + " h";

$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("cmd").textContent); $("copy").textContent = "Copied"; }
  catch { getSelection().selectAllChildren($("cmd")); $("copy").textContent = "Selected"; }
  setTimeout(() => ($("copy").textContent = "Copy"), 1600);
});
function theme(t, save) {
  root.dataset.theme = t; if (save) try { localStorage.setItem("vla-theme", t); } catch {}
  $("theme").setAttribute("aria-label", t === "dark" ? "Turn the lights on" : "Turn the lights off");
  colours(); claw?.setNight(t === "dark"); wake();
}
$("theme").addEventListener("click", () => theme(root.dataset.theme === "dark" ? "light" : "dark", true));
theme(root.dataset.theme); pack(); odds();
let w0 = innerWidth; addEventListener("resize", () => { if (innerWidth !== w0) { w0 = innerWidth; pack(); odds(); } });
