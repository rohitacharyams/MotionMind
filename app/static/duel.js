import * as THREE from 'three';
import { Puppet } from './avatar.js';

const $ = (id) => document.getElementById(id);
const api = async (p, o) => { const r = await fetch(p, o); if (!r.ok) throw new Error(r.statusText); return r.json(); };

// ---------------- arena ----------------
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
$('stage').append(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07080c);
scene.fog = new THREE.Fog(0x07080c, 6, 16);
const camera = new THREE.PerspectiveCamera(55, innerWidth / innerHeight, 0.05, 60);
const CAM_HOME = new THREE.Vector3(0, 1.45, 3.0);
camera.position.copy(CAM_HOME);
const LOOK = new THREE.Vector3(0, 1.15, 0);
camera.lookAt(LOOK);
function fitFov() {   // keep ~50 deg horizontal view so the whole fighter fits on a portrait phone
  camera.aspect = innerWidth / innerHeight;
  const hfov = THREE.MathUtils.degToRad(50);
  camera.fov = Math.min(80, Math.max(45, THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(hfov / 2) / camera.aspect))));
  camera.updateProjectionMatrix();
}
fitFov();
addEventListener('resize', () => { fitFov(); renderer.setSize(innerWidth, innerHeight); });

scene.add(new THREE.HemisphereLight(0x9fb4ff, 0x1a1010, 0.6));
// MToon (VRM) shaders fail to compile with shadow-casting SpotLights, so the key light is directional
const spot = new THREE.DirectionalLight(0xfff0dd, 2.6);
spot.position.set(0.5, 6, 2.5); spot.target.position.set(0, 1, 0); spot.castShadow = true;
spot.shadow.mapSize.set(2048, 2048);
Object.assign(spot.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3 });
scene.add(spot, spot.target);
const rim = new THREE.DirectionalLight(0xff3d6e, 1.6); rim.position.set(-3, 2.5, -3); scene.add(rim);
const rim2 = new THREE.DirectionalLight(0x3dc2ff, 1.2); rim2.position.set(3, 2.5, -3); scene.add(rim2);
const canvas = new THREE.Mesh(new THREE.BoxGeometry(7, 0.1, 7), new THREE.MeshStandardMaterial({ color: 0x2a3550, roughness: 0.85 }));
canvas.position.y = -0.05; canvas.receiveShadow = true; scene.add(canvas);
const logo = new THREE.Mesh(new THREE.RingGeometry(1.1, 1.2, 64), new THREE.MeshBasicMaterial({ color: 0xff3d6e }));
logo.rotation.x = -Math.PI / 2; logo.position.y = 0.002; scene.add(logo);
const postMat = new THREE.MeshStandardMaterial({ color: 0xdddddd, metalness: 0.6, roughness: 0.3 });
const ropeMat = [0xff3d6e, 0xffffff, 0x3dc2ff].map((c) => new THREE.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: 0.25 }));
const P = 3.3;
for (const [x, z] of [[-P, -P], [P, -P], [P, P], [-P, P]]) {
  const post = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 1.5), postMat); post.position.set(x, 0.75, z); scene.add(post);
}
for (let i = 0; i < 3; i++) {
  const y = 0.55 + i * 0.38;
  for (const [a, b] of [[[-P, -P], [P, -P]], [[P, -P], [P, P]], [[-P, -P], [-P, P]]]) {
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const rope = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, len), ropeMat[i]);
    rope.position.set((a[0] + b[0]) / 2, y, (a[1] + b[1]) / 2);
    rope.rotation.set(Math.PI / 2, 0, Math.atan2(b[0] - a[0], b[1] - a[1]) === 0 ? 0 : 0);
    if (a[1] === b[1]) rope.rotation.set(0, 0, Math.PI / 2); else rope.rotation.set(Math.PI / 2, 0, 0);
    scene.add(rope);
  }
}
// crowd: dim silhouettes behind the ropes
const crowdMat = new THREE.MeshStandardMaterial({ color: 0x0d0f16, roughness: 1 });
for (let i = 0; i < 70; i++) {
  const h = 1.3 + Math.random() * 0.5, ang = Math.PI * (0.15 + 0.7 * Math.random()), r = 5 + Math.random() * 3;
  const m = new THREE.Mesh(new THREE.CapsuleGeometry(0.22, h - 0.44, 4, 8), crowdMat);
  m.position.set(Math.cos(ang) * r * (Math.random() < 0.5 ? -1 : 1), h / 2, -Math.sin(ang) * r);
  scene.add(m);
}

const opp = new Puppet(scene);
opp.lookTarget = camera;

// ---------------- game state ----------------
let attacks = [], motions = {}, guard = null;
const G = { running: false, level: 1, score: 0, combo: 0, hpYou: 100, hpOpp: 100, time: 0, roundLen: 45,
  phase: 'idle', wait: 1.5, atk: null, atkStart: 0, hitIdx: 0, counterUntil: 0, events: [], stats: {},
  focus: null, input: 'keys', knock: 0 };
let defence = null, defenceSince = 0, punchQueued = false;

function setDefence(d) { if (d !== defence) { defence = d; defenceSince = G.time; } }
function stanceText() { $('stance').textContent = defence ? defence.toUpperCase() : (G.input === 'camera' ? 'ready' : '-'); }

function pickAttack() {
  const w = attacks.map((a) => {
    const s = G.stats[a.id] || { n: 0, miss: 0 };
    return (1 + 3 * (s.miss / (s.n + 1))) * (a.id === G.focus ? 2 : 1);   // hunt the player's weak spots
  });
  let r = Math.random() * w.reduce((x, y) => x + y, 0);
  for (let i = 0; i < attacks.length; i++) { r -= w[i]; if (r <= 0) return attacks[i]; }
  return attacks[0];
}
const speed = () => 1 + 0.12 * (G.level - 1);

function call(text, color = '#fff', ms = 700) {
  const el = $('call'); el.textContent = text; el.style.color = color; el.style.opacity = 1;
  clearTimeout(call.t); call.t = setTimeout(() => (el.style.opacity = 0), ms);
}
function hud() {
  $('hpYou').style.width = `${Math.max(0, G.hpYou)}%`; $('hpOpp').style.width = `${Math.max(0, G.hpOpp)}%`;
  $('score').textContent = G.score.toLocaleString();
  $('meta').textContent = `Level ${G.level} - ${Math.max(0, Math.ceil(G.roundLen - G.time))}s`;
  const c = $('combo'); c.textContent = G.combo >= 2 ? `${G.combo}x COMBO` : ''; c.style.opacity = G.combo >= 2 ? 1 : 0;
  stanceText();
}

function startAttack() {
  G.atk = pickAttack(); G.phase = 'attack'; G.atkStart = G.time; G.hitIdx = 0; G.warned = false;
  opp.play(motions[G.atk.id], { speed: speed(), onEnd: () => { G.phase = 'idle'; G.wait = Math.max(0.5, 1.6 - 0.1 * G.level) * (0.7 + Math.random() * 0.6); toGuard(); } });
}
function toGuard() { if (guard) { opp.play(guard, { speed: 0, loop: true }); opp.t = 0.15; } }

function resolveImpact(imp) {
  const s = (G.stats[G.atk.id] ||= { n: 0, miss: 0 });
  s.n++;
  const fresh = defence && G.time - defenceSince < 1.8;              // no turtling: a held guard tires
  const ok = defence && fresh && G.atk.defences.includes(defence);
  const reaction = defence ? Math.round((defenceSince - G.atkStart) * 1000) : null;
  G.events.push({ attack: G.atk.id, defence: defence || 'none', result: ok ? 'defended' : 'hit', reaction_ms: reaction, level: G.level });
  if (ok) {
    G.combo++; G.score += 100 * G.combo * G.level;
    call(defence === 'block' ? 'BLOCKED' : defence === 'duck' ? 'DUCKED' : 'SLIPPED', '#36e0a0');
    G.counterUntil = G.time + 0.9; punchQueued = false;
  } else {
    s.miss++; G.combo = 0;
    const dmg = imp.limb.includes('Foot') ? 18 : 12;
    G.hpYou -= dmg; G.shake = 0.35;
    $('flash').style.opacity = 1; setTimeout(() => ($('flash').style.opacity = 0), 160);
    call(defence && !fresh ? 'TOO EARLY' : defence ? `WRONG - ${G.atk.defences[0].toUpperCase()}` : 'HIT', '#ff3d6e');
  }
}

function tick(dt) {
  if (!G.running) return;
  G.time += dt;
  if (G.phase === 'idle') { G.wait -= dt; if (G.wait <= 0) startAttack(); }
  if (G.phase === 'attack' && G.atk) {
    const imp = G.atk.impacts[G.hitIdx];
    if (imp) {
      const lead = (imp.t - opp.t) / speed();
      if (G.level <= 2 && !G.warned && lead < 0.6) { G.warned = true; $('warn').style.display = 'block'; setTimeout(() => ($('warn').style.display = 'none'), 500); }
      if (opp.t >= imp.t) { resolveImpact(imp); G.hitIdx++; }
    }
  }
  if (punchQueued) {
    punchQueued = false;
    if (G.time < G.counterUntil) {
      G.counterUntil = 0; G.hpOpp -= 12; G.score += 150 * G.level; G.knock = 0.25;
      call('COUNTER!', '#ffd23d');
      G.events.push({ attack: 'counter', defence: 'punch', result: 'landed', reaction_ms: null });
    }
  }
  G.knock = Math.max(0, G.knock - dt);
  opp.offset.set(Math.sin(G.time * 2.1) * 0.05, 0, -G.knock * 0.9);
  if (G.hpOpp <= 0) { G.hpOpp = 0; endRound(true); }
  else if (G.hpYou <= 0) { G.hpYou = 0; endRound(false); }
  else if (G.time >= G.roundLen) endRound(G.hpOpp < G.hpYou);
  hud();
}

// ---------------- input: keyboard ----------------
const KEYMAP = { ArrowLeft: 'slip', ArrowRight: 'slip', ArrowDown: 'duck', ArrowUp: 'block' };
addEventListener('keydown', (e) => {
  if (KEYMAP[e.key]) { setDefence(KEYMAP[e.key]); e.preventDefault(); }
  if (e.code === 'Space') { punchQueued = true; e.preventDefault(); }
});
addEventListener('keyup', (e) => { if (KEYMAP[e.key] && defence === KEYMAP[e.key]) setDefence(null); });

// ---------------- input: camera (MediaPipe pose in the browser) ----------------
let lm = null, base = null;
async function startCamera() {
  const vision = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
  const files = await vision.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
  lm = await vision.PoseLandmarker.createFromOptions(files, { baseOptions: {
    modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
    delegate: 'GPU' }, runningMode: 'VIDEO', numPoses: 1 });
  const cam = $('cam'), ov = $('camOv');
  cam.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 640, height: 480 }, audio: false });
  await cam.play();
  cam.style.display = ov.style.display = 'block';
  ov.width = cam.videoWidth; ov.height = cam.videoHeight;
  base = null;
  const calib = [];
  let lastPunch = 0;
  const loop = () => {
    if (!cam.srcObject) return;
    const r = lm.detectForVideo(cam, performance.now());
    const p = r.landmarks?.[0], w = r.worldLandmarks?.[0];
    const ctx = ov.getContext('2d'); ctx.clearRect(0, 0, ov.width, ov.height);
    if (p) {
      ctx.fillStyle = '#36e0a0';
      for (const k of [0, 11, 12, 13, 14, 15, 16]) { ctx.beginPath(); ctx.arc(p[k].x * ov.width, p[k].y * ov.height, 5, 0, 7); ctx.fill(); }
      const sw = Math.abs(p[11].x - p[12].x) || 0.2;
      if (!base) {
        calib.push([p[0].x, p[0].y, sw]);
        $('stance').textContent = `hold still... ${Math.round(calib.length / 0.45)}%`;
        if (calib.length >= 45) base = calib.reduce((a, c) => a.map((v, i) => v + c[i] / calib.length), [0, 0, 0]);
      } else {
        const [bx, by, bsw] = base;
        const shY = (p[11].y + p[12].y) / 2;
        const handsUp = [15, 16].every((k) => p[k].y < shY + 0.1 * bsw && Math.abs(p[k].x - p[0].x) < 1.0 * bsw);
        let d = null;
        if (handsUp) d = 'block';
        else if (p[0].y - by > 0.5 * bsw) d = 'duck';
        else if (Math.abs(p[0].x - bx) > 0.45 * bsw) d = 'slip';
        setDefence(d);
        if (w) {   // punch: a wrist shoots toward the camera with a straight arm
          const now = performance.now();
          for (const [s, e, wr] of [[11, 13, 15], [12, 14, 16]]) {
            if (w[wr].z - w[s].z < -0.38 && now - lastPunch > 350) { punchQueued = true; lastPunch = now; }
          }
        }
      }
    }
    requestAnimationFrame(loop);
  };
  loop();
}

// ---------------- rounds ----------------
async function startRound() {
  Object.assign(G, { running: true, score: G.level === 1 ? 0 : G.score, combo: 0, hpYou: 100, hpOpp: 100, time: 0,
    phase: 'idle', wait: 2.0, events: [] });
  $('result').style.display = 'none'; $('menu').style.display = 'none';
  call(`ROUND ${G.level}`, '#fff', 1200);
  toGuard();
}

function say(text) {
  if (!('speechSynthesis' in window)) return;
  speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(text); u.rate = 1.05; speechSynthesis.speak(u);
}

async function endRound(won) {
  G.running = false; G.phase = 'idle'; toGuard();
  const ev = G.events.filter((e) => e.attack !== 'counter');
  const def = ev.filter((e) => e.result === 'defended').length;
  const rts = ev.filter((e) => e.result === 'defended' && e.reaction_ms != null).map((e) => e.reaction_ms).sort((a, b) => a - b);
  $('resTitle').textContent = won ? 'You win the round' : 'Round lost';
  $('resStats').textContent = `Score ${G.score.toLocaleString()} - defended ${def}/${ev.length}` +
    (rts.length ? ` - median reaction ${rts[rts.length >> 1]} ms` : '');
  $('resTips').innerHTML = '<li>Your corner coach is reviewing the round...</li>';
  $('result').style.display = 'grid';
  $('again').textContent = won ? `Level ${G.level + 1}` : 'Retry';
  $('again').onclick = () => { if (won) G.level++; startRound(); };
  if (!G.events.length) { $('resTips').innerHTML = '<li>No attacks reached you this round.</li>'; return; }
  try {
    const c = await api('/api/game/coach', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ level: G.level, score: G.score, events: G.events }) });
    G.focus = c.next_focus;
    $('resTips').innerHTML = '';
    const h = document.createElement('li'); h.innerHTML = `<b></b>`; h.firstChild.textContent = c.headline; $('resTips').append(h);
    for (const t of c.tips) { const li = document.createElement('li'); li.textContent = t; $('resTips').append(li); }
    say(`${c.headline}. ${c.tips.join(' ')}`);
  } catch { $('resTips').innerHTML = '<li>Coach unavailable - keep your eyes on the shoulders.</li>'; }
}
$('toMenu').onclick = () => { $('result').style.display = 'none'; $('menu').style.display = 'grid'; };

// ---------------- boot ----------------
const clock = new THREE.Clock();
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.05);
  frame(dt);
});
function frame(dt) {
  tick(dt);
  opp.update(dt);
  G.shake = Math.max(0, (G.shake || 0) - dt);
  camera.position.copy(CAM_HOME).add(new THREE.Vector3((Math.random() - 0.5) * G.shake * 0.15, (Math.random() - 0.5) * G.shake * 0.15, 0));
  if (defence === 'duck') camera.position.y -= 0.3; else if (defence === 'slip') camera.position.x += 0.25;
  camera.lookAt(LOOK);
  renderer.render(scene, camera);
}
window.duel = { G, frame, key: (d) => setDefence(d), punch: () => (punchQueued = true), state: () => ({ ...G, defence }) };

(async () => {
  const [avs, atk] = await Promise.all([api('/api/avatars'), api('/api/game/attacks')]);
  attacks = atk;
  const sel = $('opp');
  for (const a of avs) { const o = document.createElement('option'); o.value = a.url; o.textContent = `Opponent: ${a.name}`; sel.append(o); }
  const ms = await Promise.all(attacks.map((a) => api(`/api/motion/${a.id}`)));
  attacks.forEach((a, i) => (motions[a.id] = ms[i]));
  guard = motions.jab || ms[0];
  await opp.load(sel.value);
  toGuard();
  sel.onchange = () => opp.load(sel.value).then(toGuard);
  $('startKeys').onclick = () => { G.input = 'keys'; G.level = 1; startRound(); };
  $('startCam').onclick = async () => {
    G.input = 'camera';
    try { await startCamera(); } catch (e) { alert(`Camera unavailable (${e.message}). Use the keyboard instead.`); return; }
    G.level = 1; startRound();
  };
  window.duel.ready = true;
})();
