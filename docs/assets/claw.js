/* The claw machine: numbered bits of a web page, and one claw to pick with. */
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const { PI, sin, cos, max, min } = Math;
let seed = 5;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

// number, label, kind, width, then x, y, z, tilt. The first three numbers match the agent's real list for this page.
export const PRIZES = [
  { n: 0, label: "Search Wikipedia", kind: "box", w: 2.75, at: [-0.62, 0.42, 0.95, 0.03] },
  { n: 1, label: "Search", kind: "btn", w: 1.35, at: [1.5, 0.4, 0.98, -0.07] },
  { n: 2, label: "Donate", kind: "heart", w: 1.6, at: [2.92, 0.46, 0.8, 0.11] },
  { n: 3, label: "Create account", kind: "link", w: 2.35, at: [-0.85, 1.08, 0.35, -0.06] },
  { n: 4, label: "Talk", kind: "link", w: 1.15, at: [0.97, 1.02, 0.4, 0.12] },
  { n: 5, label: "Log in", kind: "link", w: 1.4, at: [2.32, 1.07, 0.3, -0.05] },
  { n: 6, label: "View history", kind: "link", w: 2.0, at: [-0.85, 1.74, -0.25, 0.08] },
  { n: 7, label: "Tools", kind: "menu", w: 1.5, at: [0.95, 1.68, -0.2, -0.1] },
  { n: 8, label: "English", kind: "link", w: 1.5, at: [2.5, 1.72, -0.28, 0.07] },
  { n: 9, label: "Large", kind: "radio", w: 1.7, at: [-1.0, 2.38, -0.8, -0.09] },
  { n: 10, label: "Dark", kind: "radio", w: 1.6, at: [0.75, 2.34, -0.78, 0.06] },
  { n: 11, label: "hide", kind: "btn", w: 1.4, at: [2.3, 2.36, -0.82, -0.07] },
];
const TINT = { box: "#ffffff", btn: "#ffd43d", heart: "#ff8fa8", link: "#bff3ea", menu: "#ffb36b", radio: "#e7d7ff" };
const PH = 0.62;

function label(p) {
  const k = 170, c = document.createElement("canvas"); c.width = p.w * k; c.height = PH * k;
  const x = c.getContext("2d"), h = c.height, mid = h / 2;
  if (p.kind === "box") { x.strokeStyle = "#1b4fd1"; x.lineWidth = 7; x.beginPath(); x.roundRect(h * 0.98, 15, c.width - h * 0.98 - 16, h - 30, 12); x.stroke(); }
  x.fillStyle = "#b5122b"; x.beginPath(); x.arc(h * 0.5, mid, h * 0.36, 0, 7); x.fill();
  x.fillStyle = "#fff"; x.font = `400 ${p.n > 9 ? 36 : 46}px Bungee, sans-serif`; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(p.n, h * 0.5, mid + 3);
  x.textAlign = "left"; x.fillStyle = x.strokeStyle = "#2a0d16"; x.lineCap = "round";
  let l = h * 1.05;
  if (p.kind === "box") { l = h * 1.25; x.lineWidth = 7; x.beginPath(); x.arc(l + 10, mid - 4, 13, 0, 7); x.moveTo(l + 20, mid + 6); x.lineTo(l + 31, mid + 17); x.stroke(); l += 46; x.fillStyle = "#5a4a50"; }
  if (p.kind === "radio") { x.lineWidth = 7; x.beginPath(); x.arc(l + 16, mid, 16, 0, 7); x.stroke(); l += 46; }
  if (p.kind === "heart") { x.fillStyle = "#b5122b"; x.beginPath(); x.moveTo(l + 18, mid + 20); x.bezierCurveTo(l - 22, mid - 8, l + 4, mid - 34, l + 18, mid - 12); x.bezierCurveTo(l + 32, mid - 34, l + 58, mid - 8, l + 18, mid + 20); x.fill(); x.fillStyle = "#2a0d16"; l += 48; }
  const room = c.width - l - (p.kind === "menu" ? 62 : p.kind === "box" ? 34 : 20); let f = 44;
  do { x.font = `700 ${--f}px 'Rethink Sans', sans-serif`; } while (f > 20 && x.measureText(p.label).width > room);
  x.fillText(p.label, l, mid + 3);
  if (p.kind === "menu") { x.lineWidth = 7; x.beginPath(); x.moveTo(c.width - 48, mid - 6); x.lineTo(c.width - 36, mid + 7); x.lineTo(c.width - 24, mid - 6); x.stroke(); }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}

function wall(draw, w, h) {
  const c = document.createElement("canvas"); c.width = w; c.height = h; draw(c.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}

export function createClaw(box, gsap, { reduced }) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  box.append(renderer.domElement);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(24, 1, 0.1, 80);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(renderer), 0.03).texture;
  const sun = new THREE.DirectionalLight("#fff", 1.6); sun.position.set(-4, 9, 9); scene.add(sun);
  const lamp = new THREE.SpotLight("#fff3dc", 90, 14, 0.85, 0.6); lamp.position.set(0.4, 5.4, 1.6); lamp.target.position.set(0.4, 0, 0); lamp.castShadow = true; lamp.shadow.mapSize.set(1024, 1024); lamp.shadow.bias = -0.0006;
  scene.add(lamp, lamp.target);

  const shiny = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.26, envMapIntensity: 0.75, ...o });
  const cab = new THREE.Group(); scene.add(cab);
  const block = (w, h, d, x, y, z, mat, r = 0.12) => { const m = new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 5, r), mat); m.position.set(x, y, z); cab.add(m); return m; };
  const red = shiny("#e8213a"), deep = shiny("#a80f27"), cream = shiny("#fff1cf"), steel = new THREE.MeshStandardMaterial({ color: "#dfe6ea", metalness: 1, roughness: 0.22 });

  // body: base, four posts, top sign, and the room inside
  block(7.7, 2.5, 3.9, 0, -1.3, 0, red, 0.22);
  block(8, 0.3, 4.2, 0, -0.02, 0, cream, 0.12);
  block(8, 0.34, 4.2, 0, -2.6, 0, deep, 0.12);
  for (const x of [-3.72, 3.72]) for (const z of [-1.82, 1.82]) block(0.26, 5.3, 0.26, x, 2.6, z, cream, 0.1);
  block(8, 1.5, 4.2, 0, 5.85, 0, red, 0.25);
  const sign = wall((x, w, h) => {
    x.fillStyle = "#2a0d16"; x.beginPath(); x.roundRect(0, 0, w, h, 60); x.fill();
    x.font = "400 150px Bungee, sans-serif"; x.textAlign = "center"; x.textBaseline = "middle";
    x.fillStyle = "#ffd43d"; x.fillText("PICK ONE", w / 2, h / 2 + 10);
  }, 1300, 210);
  const signMesh = new THREE.Mesh(new THREE.PlaneGeometry(6.4, 1.03), new THREE.MeshBasicMaterial({ map: sign, transparent: true, toneMapped: false }));
  signMesh.position.set(0, 5.85, 2.12); cab.add(signMesh);
  const back = new THREE.Mesh(new THREE.PlaneGeometry(7.4, 5.2), new THREE.MeshStandardMaterial({ roughness: 0.9, map: wall((x, w, h) => {
    x.fillStyle = "#0d5f5c"; x.fillRect(0, 0, w, h);
    for (let i = 0; i < 22; i++) { x.fillStyle = i % 2 ? "#0f7370" : "#12827c"; x.beginPath(); x.moveTo(w / 2, h * 1.05); x.arc(w / 2, h * 1.05, w, PI + i * PI / 22, PI + (i + 1) * PI / 22); x.fill(); }
  }, 1024, 720) }));
  back.position.set(0, 2.6, -1.8); back.receiveShadow = true; cab.add(back);
  for (const s of [-1, 1]) { const side = new THREE.Mesh(new THREE.PlaneGeometry(3.5, 5.2), new THREE.MeshStandardMaterial({ color: "#0d6663", roughness: 0.9, transparent: true, opacity: 0.55, side: THREE.DoubleSide })); side.rotation.y = -s * PI / 2; side.position.set(s * 3.72, 2.6, 0); cab.add(side); }

  // chute: a box in the left corner, and the slot below it
  const CH = { x: -2.85, z: 0.95 };
  const pane = shiny("#8ff0e2", { transparent: true, opacity: 0.4 });
  block(0.08, 1.5, 1.8, CH.x + 0.86, 0.85, CH.z - 0.05, pane, 0.03); block(1.75, 1.5, 0.08, CH.x, 0.85, CH.z - 0.95, pane, 0.03);
  const hole = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 1.7), new THREE.MeshBasicMaterial({ color: "#1c060c" })); hole.rotation.x = -PI / 2; hole.position.set(CH.x, 0.14, CH.z); cab.add(hole);
  const slot = new THREE.Mesh(new RoundedBoxGeometry(2.5, 1.35, 0.2, 5, 0.18), cream); slot.position.set(-2.2, -1.32, 1.95); cab.add(slot);
  const mouth = new THREE.Mesh(new RoundedBoxGeometry(2.1, 0.95, 0.1, 5, 0.12), new THREE.MeshStandardMaterial({ color: "#1c060c", roughness: 1 })); mouth.position.set(-2.2, -1.32, 2.04); cab.add(mouth);
  // controls: a stick and two buttons
  const desk = block(3.6, 0.5, 1, 1.6, -0.75, 2.2, cream, 0.16); desk.rotation.x = 0.35;
  const stick = new THREE.Group(); stick.position.set(0.7, -0.72, 2.35); stick.rotation.x = 0.3; cab.add(stick);
  const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.42, 16), steel); rod.position.y = 0.21;
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.22, 32, 24), shiny("#e8213a")); ball.position.y = 0.48; stick.add(rod, ball);
  const push = [["#ffd43d", 1.9], ["#15b8a6", 2.6]].map(([c, x]) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.26, 0.2, 32), shiny(c)); m.position.set(x, -0.45, 2.3); m.rotation.x = 0.35; cab.add(m); return m; });

  // bulbs around the glass
  const spotsAt = [];
  for (let i = 0; i <= 14; i++) spotsAt.push([-3.5 + i * 0.5, 5.2, 2.02]);
  for (let i = 1; i <= 9; i++) spotsAt.push([3.72, 5.2 - i * 0.5, 1.97]);
  for (let i = 0; i <= 14; i++) spotsAt.push([3.5 - i * 0.5, 0.14, 2.14]);
  for (let i = 1; i <= 9; i++) spotsAt.push([-3.72, 0.2 + i * 0.5, 1.97]);
  const bulbs = new THREE.InstancedMesh(new THREE.SphereGeometry(0.09, 16, 12), new THREE.MeshBasicMaterial({ toneMapped: false }), spotsAt.length), M = new THREE.Matrix4(), K = new THREE.Color();
  spotsAt.forEach((p, i) => { bulbs.setMatrixAt(i, M.makeTranslation(...p)); bulbs.setColorAt(i, K.set("#fff")); }); cab.add(bulbs);

  // soft balls that fill the bin under the prizes
  const cols = ["#ffd43d", "#ff8fa8", "#15b8a6", "#ffffff", "#ff7a3d"], fill = new THREE.InstancedMesh(new THREE.SphereGeometry(0.3, 24, 18), new THREE.MeshStandardMaterial({ roughness: 0.45 }), 190);
  for (let i = 0; i < 190; i++) {
    const z = -1.45 + rnd() * 2.9, x = -1.6 + rnd() * 5, left = z < -0.05 && rnd() < 0.35, top = max(0.1, 1.5 - (z + 1.45) * 0.62);
    fill.setMatrixAt(i, M.makeTranslation(left ? -3.3 + rnd() * 1.6 : x, 0.25 + rnd() * (left ? 0.9 : top), left ? -1.4 + rnd() * 1.1 : min(z - 0.35, 0.15)));
    fill.setColorAt(i, K.set(cols[i % 5]));
  }
  fill.receiveShadow = true; cab.add(fill);

  const prizes = PRIZES.map((p) => {
    const g = new THREE.Group(), body = new THREE.Mesh(new RoundedBoxGeometry(p.w, PH, 0.5, 5, 0.14), shiny(TINT[p.kind], { roughness: 0.4 }));
    body.castShadow = body.receiveShadow = true;
    const front = new THREE.Mesh(new THREE.PlaneGeometry(p.w * 0.97, PH * 0.97), new THREE.MeshBasicMaterial({ map: label(p), transparent: true })); front.position.z = 0.256;
    g.add(body, front); g.position.set(p.at[0], p.at[1], p.at[2]); g.rotation.set(-0.12, (rnd() - 0.5) * 0.2, p.at[3]);
    g.userData = { p, home: g.position.clone(), rot: g.rotation.clone() }; body.userData.g = front.userData.g = g; cab.add(g); return g;
  });

  // the claw itself
  const REST = { x: 1.3, y: 4.35, z: 0.6 }, pos = { ...REST, grip: 0.42 };
  const rail = block(7.3, 0.12, 0.16, 0, 4.98, 0, steel, 0.05), car = block(0.8, 0.28, 0.7, 0, 4.82, 0, shiny("#ffd43d"), 0.08);
  const cable = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1, 12), steel); cab.add(cable);
  const claw = new THREE.Group(); cab.add(claw);
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.32, 0.4, 32), shiny("#e8213a")); cap.position.y = 0.1; claw.add(cap);
  const hook = new THREE.TubeGeometry(new THREE.CatmullRomCurve3([[0, 0], [0.42, -0.16], [0.62, -0.55], [0.5, -0.95], [0.2, -1.12]].map(([a, b]) => new THREE.Vector3(a, b, 0))), 30, 0.062, 12);
  const prongs = [0, 1, 2].map((i) => {
    const arm = new THREE.Group(); arm.rotation.y = i * 2 * PI / 3 + PI / 6; const j = new THREE.Group(); j.position.set(0.16, -0.05, 0);
    const m = new THREE.Mesh(hook, steel), tip = new THREE.Mesh(new THREE.SphereGeometry(0.085, 16, 12), steel); m.castShadow = true; tip.position.set(0.2, -1.12, 0); j.add(m, tip); arm.add(j); claw.add(arm); return j;
  });

  // front glass: only its shine
  const shine = new THREE.Mesh(new THREE.PlaneGeometry(7.3, 5), new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, map: wall((x, w, h) => {
    const s = (a, b, o) => { x.fillStyle = `rgba(255,255,255,${o})`; x.beginPath(); x.moveTo(a, 0); x.lineTo(b, 0); x.lineTo(b - 330, h); x.lineTo(a - 330, h); x.fill(); };
    s(250, 360, 0.11); s(390, 420, 0.11); s(1040, 1180, 0.07);
  }, 1024, 700) }));
  shine.position.set(0, 2.6, 1.95); cab.add(shine);

  let slow = 0, ratio = min(devicePixelRatio, 2);
  let held = null, busy = false, cheer = 0, swing = 0, off = 0;
  const free = () => prizes.filter((g) => !g.userData.gone);
  // Pick up a prize. A right one goes down the chute, a wrong one slips back.
  function pick(n, right) {
    const g = prizes[n]; if (busy || !g || g.userData.gone) return null;
    busy = true; const h = g.userData.home, top = h.y + 1.2;
    return new Promise((done) => {
      const tl = gsap.timeline({ onComplete: () => { busy = false; } });
      if (reduced) tl.timeScale(40);
      tl.to(pos, { x: h.x, z: min(1.1, h.z + 0.12), duration: 0.9, ease: "power2.inOut" })
        .to(stick.rotation, { z: h.x < REST.x ? 0.4 : -0.4, duration: 0.2, yoyo: true, repeat: 1, repeatDelay: 0.4 }, 0)
        .to(pos, { grip: 0.75, duration: 0.3 }, "-=0.15")
        .to(push[0].position, { y: "-=0.07", duration: 0.1, yoyo: true, repeat: 1 }, "<")
        .to(pos, { y: top, duration: 0.95, ease: "power1.inOut" })
        .to(pos, { grip: 0.2, duration: 0.35, ease: "back.out(2)" })
        .add(() => { held = g; g.userData.dy = h.y - top; })
        .to(g.rotation, { x: 0, y: 0, z: 0.05, duration: 0.5 })
        .to(pos, { y: right ? 4.1 : 3.2, duration: 1, ease: "power1.inOut" }, "<");
      if (right) {
        tl.to(pos, { x: CH.x, z: CH.z, duration: 1.1, ease: "power2.inOut" })
          .to(g.rotation, { z: p90(g), duration: 0.8 }, "<")
          .to(pos, { grip: 0.75, duration: 0.2 })
          .add(() => { held = null; g.userData.gone = true; cheer = 1; done(true); })
          .to(g.position, { y: -1.4, duration: 0.6, ease: "power2.in" })
          .add(() => { g.visible = false; })
          .to(pos, { ...REST, grip: 0.42, duration: 1, ease: "power2.inOut" })
          .add(() => { // a fresh one drops back in for the next player
            g.position.copy(g.userData.home); g.rotation.copy(g.userData.rot); g.visible = true; g.userData.gone = false;
            gsap.from(g.scale, { x: 0.01, y: 0.01, z: 0.01, duration: 0.6, ease: "back.out(1.8)" });
          }, "-=0.5");
      } else {
        tl.to(pos, { grip: 0.6, duration: 0.12 })
          .add(() => { held = null; swing = 1; done(false); })
          .to(g.position, { x: h.x, y: h.y, z: h.z, duration: 0.7, ease: "bounce.out" })
          .to(g.rotation, { x: g.userData.rot.x, y: g.userData.rot.y, z: g.userData.rot.z, duration: 0.4 }, "<")
          .to(pos, { ...REST, grip: 0.42, duration: 0.9, ease: "power2.inOut" }, "-=0.2");
      }
    });
  }
  const p90 = (g) => (g.userData.p.w > 1.6 ? 1.35 : 0.15); // long ones turn on end to fit

  const ray = new THREE.Raycaster(), m2 = new THREE.Vector2(), look = { x: 0, y: 0, tx: 0, ty: 0 };
  let hot = null;
  const hitAt = (e) => {
    const b = renderer.domElement.getBoundingClientRect();
    m2.set((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2); ray.setFromCamera(m2, camera);
    return ray.intersectObjects(free().flatMap((g) => g.children), false)[0]?.object.userData.g ?? null;
  };
  renderer.domElement.addEventListener("pointermove", (e) => { hot = busy ? null : hitAt(e); renderer.domElement.style.cursor = hot ? "pointer" : ""; });
  renderer.domElement.addEventListener("pointerleave", () => { hot = null; });
  addEventListener("pointermove", (e) => { look.tx = e.clientX / innerWidth * 2 - 1; look.ty = e.clientY / innerHeight * 2 - 1; }, { passive: true });

  const size = () => {
    const w = box.clientWidth, h = box.clientHeight; if (!w || !h) return;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    const half = Math.tan(camera.fov * PI / 360); camera.userData.d = max(5 / half, 4.75 / (half * camera.aspect)) + 2; camera.updateProjectionMatrix();
  };
  new ResizeObserver(size).observe(box); size();

  return {
    pick, get busy() { return busy; }, onPick(fn) { renderer.domElement.addEventListener("click", (e) => { const g = busy ? null : hitAt(e); if (g) fn(g.userData.p.n); }); },
    point(n) { hot = n == null || busy ? null : prizes[n]; },
    setNight(v) { sun.intensity = v ? 0.35 : 1.6; scene.environment && (renderer.toneMappingExposure = v ? 0.8 : 1.05); lamp.intensity = v ? 130 : 90; },
    render(t, dt) {
      slow = slow * 0.97 + dt * 0.03; // draw fewer pixels on slower machines
      if (slow > 0.026 && ratio > 1) { ratio = max(1, ratio - 0.25); slow = 0.016; renderer.setPixelRatio(ratio); size(); }
      look.x += (look.tx - look.x) * min(1, dt * 4); look.y += (look.ty - look.y) * min(1, dt * 4);
      const a = -0.2 + look.x * 0.12, d = camera.userData.d;
      camera.position.set(sin(a) * d, 3.1 - look.y * 0.8, cos(a) * d); camera.lookAt(0, 1.9, 0);
      swing *= Math.pow(0.2, dt); cheer = max(0, cheer - dt * 0.45);
      const sway = (reduced ? 0 : 1) * (0.05 * sin(t * 1.7) + 0.25 * swing * sin(t * 12));
      rail.position.z = car.position.z = pos.z; car.position.x = pos.x;
      claw.position.set(pos.x + sway * 0.5, pos.y, pos.z); claw.rotation.z = sway;
      cable.position.set(pos.x + sway * 0.25, (pos.y + 4.8) / 2, pos.z); cable.scale.y = max(0.05, 4.8 - pos.y);
      prongs.forEach((j) => { j.rotation.z = pos.grip; });
      if (held) held.position.set(claw.position.x, pos.y + held.userData.dy, pos.z);
      for (const g of prizes) { const k = g === hot ? 1.1 : 1, s = g.children[0].scale.x + (k - g.children[0].scale.x) * min(1, dt * 12); g.children.forEach((c) => c.scale.setScalar(s)); g.children[1].position.z = 0.256 * s + 0.002; }
      off = Math.floor(t * (cheer > 0 ? 14 : 3));
      for (let i = 0; i < spotsAt.length; i++) bulbs.setColorAt(i, K.set(cheer > 0 ? ["#ffd43d", "#ff5d73", "#5ff0dc"][(i + off) % 3] : (i + off) % 3 || reduced ? "#ffe9a6" : "#b77a2c"));
      bulbs.instanceColor.needsUpdate = true;
      renderer.render(scene, camera);
    },
  };
}
