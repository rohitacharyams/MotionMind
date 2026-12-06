// MotionMind Village: AI villagers that live on their own. Each has needs (energy, social, fun), a goal
// (build a home from wood they gather), memories (a diary), relationships, and a utility-based brain that
// picks what to do next. Bodies are animated with MotionMind motions on VRM avatars.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Puppet } from './avatar.js';

const $ = (s) => document.querySelector(s);
const STATIC = !!document.querySelector('meta[name="mm-static"]');
const getJSON = async (p) => (await fetch(STATIC ? `api/${p}.json` : `/api/${p}`)).json();
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const rnd = (a, b) => a + Math.random() * (b - a);
const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
const MOTIONS = ['walk', 'squat', 'lift_box', 'wave_hello', 'sit_to_stand', 'hip_hop_groove', 'sweep_floor'];
const NAMES = ['Asha', 'Ravi', 'Mei', 'Leo', 'Zara', 'Kai'];
const TRAITS = ['hard-working', 'chatty', 'playful', 'calm', 'curious', 'tidy'];
const STAGES = 6;                // floor, 4 walls, roof
const DAY = 240;                 // seconds of sim time per day

// ---------- scene ----------
const host = $('#viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.shadowMap.enabled = true;
renderer.outputColorSpace = THREE.SRGBColorSpace; renderer.toneMapping = THREE.ACESFilmicToneMapping;
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200); camera.position.set(0, 14, 20);
const controls = new OrbitControls(camera, renderer.domElement); controls.target.set(0, 0.8, 0); controls.maxPolarAngle = Math.PI * 0.47;
const hemi = new THREE.HemisphereLight(0xcfe6ff, 0x3a4a2a, 1.0); scene.add(hemi);
const sun = new THREE.DirectionalLight(0xfff1d6, 2.2); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -18, right: 18, top: 18, bottom: -18 }); scene.add(sun);
const ground = new THREE.Mesh(new THREE.CircleGeometry(30, 64), new THREE.MeshStandardMaterial({ color: 0x5c8a3e, roughness: 1 }));
ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);
const plaza = new THREE.Mesh(new THREE.CircleGeometry(2.2, 40), new THREE.MeshStandardMaterial({ color: 0xb8a27a }));
plaza.rotation.x = -Math.PI / 2; plaza.position.y = 0.01; scene.add(plaza);
function resize() { const w = host.clientWidth, h = host.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
new ResizeObserver(resize).observe(host);

// trees (wood source, regrow)
const trees = [];
const trunkMat = new THREE.MeshStandardMaterial({ color: 0x6b4a2b }), leafMat = new THREE.MeshStandardMaterial({ color: 0x2f6b2f });
for (let i = 0; i < 16; i++) {
  const a = (i / 16) * Math.PI * 2 + rnd(-0.12, 0.12), r = rnd(12, 16);
  const g = new THREE.Group(); g.position.set(Math.cos(a) * r, 0, Math.sin(a) * r);
  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.22, 1.6, 8), trunkMat); trunk.position.y = 0.8;
  const top = new THREE.Mesh(new THREE.ConeGeometry(0.9, 2.2, 10), leafMat); top.position.y = 2.4;
  [trunk, top].forEach((m) => { m.castShadow = true; g.add(m); }); scene.add(g);
  trees.push({ g, stock: 3, regrow: 0, claimed: null });
}

// ---------- villagers ----------
const people = [];
const motions = {};
let avatars = [];
const woodMat = new THREE.MeshStandardMaterial({ color: 0x8a5a2b });
const wallMat = new THREE.MeshStandardMaterial({ color: 0xd9c7a1 }), roofMat = new THREE.MeshStandardMaterial({ color: 0xa4483a });

function makeHouse(home, angle) {
  const g = new THREE.Group(); g.position.copy(home); g.rotation.y = -angle + Math.PI / 2; scene.add(g);
  const parts = [
    () => { const m = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.12, 2.4), woodMat); m.position.y = 0.06; return m; },
    () => { const m = new THREE.Mesh(new THREE.BoxGeometry(2.4, 1.6, 0.1), wallMat); m.position.set(0, 0.9, -1.15); return m; },
    () => { const m = new THREE.Mesh(new THREE.BoxGeometry(0.1, 1.6, 2.4), wallMat); m.position.set(-1.15, 0.9, 0); return m; },
    () => { const m = new THREE.Mesh(new THREE.BoxGeometry(0.1, 1.6, 2.4), wallMat); m.position.set(1.15, 0.9, 0); return m; },
    () => { const gg = new THREE.Group(); for (const x of [-0.75, 0.75]) { const m = new THREE.Mesh(new THREE.BoxGeometry(0.9, 1.6, 0.1), wallMat); m.position.set(x, 0.9, 1.15); gg.add(m); } return gg; },
    () => { const m = new THREE.Mesh(new THREE.ConeGeometry(2.0, 1.2, 4), roofMat); m.position.y = 2.3; m.rotation.y = Math.PI / 4; return m; },
  ];
  return { g, parts, built: 0 };
}
function buildStep(h) { const m = h.parts[h.built](); m.traverse((o) => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; } }); h.g.add(m); h.built++; }

const STAGE_NAMES = ['floor', 'back wall', 'left wall', 'right wall', 'front wall with a door', 'roof'];
function log(html) { const li = document.createElement('li'); li.innerHTML = `<b>${clockText()}</b> ${html}`; $('#news').prepend(li); while ($('#news').children.length > 60) $('#news').lastChild.remove(); }
function remember(p, text) { p.diary.unshift(`${clockText()} - ${text}`); if (p.diary.length > 40) p.diary.pop(); if (p === followed) renderDiary(); }

async function spawn(i, n) {
  const angle = (i / n) * Math.PI * 2, home = new THREE.Vector3(Math.cos(angle) * 7, 0, Math.sin(angle) * 7);
  const pup = new Puppet(scene); pup.inPlace = true;
  await pup.load(avatars[i % avatars.length].url);
  pup.root.position.copy(home).multiplyScalar(0.6); pup.root.rotation.order = 'YXZ';
  const carry = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.18, 0.18), woodMat); carry.position.set(0, 1.0, 0.35); carry.visible = false; pup.root.add(carry);
  const tag = document.createElement('div'); tag.className = 'tagname'; tag.innerHTML = `<span class="say"></span>${esc(NAMES[i])}`; $('#overlay').appendChild(tag);
  const p = { name: NAMES[i], trait: TRAITS[i % TRAITS.length], pup, home, house: makeHouse(home, angle), carry, tag,
    needs: { energy: rnd(0.6, 1), social: rnd(0.3, 0.9), fun: rnd(0.4, 0.9) }, wood: 0, friends: {},
    action: null, anim: '', diary: [], sayT: 0 };
  remember(p, `Woke up in the village. I'm ${p.trait}. My goal: build a home.`);
  people.push(p); return p;
}

function anim(p, id, speed = 1) { if (p.anim === id && p.pup.speed === speed) return; p.anim = id; p.pup.play(motions[id], { loop: true }); p.pup.speed = speed; }
function say(p, text, secs = 3) { p.tag.querySelector('.say').textContent = text; p.sayT = secs; }

// ---------- brain: score every possible action by current needs, do the best one ----------
function choose(p) {
  const n = p.needs, night = isNight(), done = p.house.built >= STAGES, tr = p.trait;
  const opts = [
    ['rest', (1 - n.energy) ** 2 * 3 + (night ? 1.2 : 0)],
    ['socialize', (1 - n.social) ** 1.5 * (tr === 'chatty' ? 2.2 : 1.5)],
    ['dance', (1 - n.fun) * (tr === 'playful' ? 1.4 : 0.9)],
    ['build', !done && p.wood > 0 ? (tr === 'hard-working' ? 1.3 : 1.0) : 0],
    ['gather', !done && p.wood < 2 && trees.some((t) => t.stock > 0 && !t.claimed) ? (tr === 'hard-working' ? 1.1 : 0.85) : 0],
    ['tidy', done ? (tr === 'tidy' ? 0.35 : 0.15) : 0],
  ].map(([k, v]) => [k, v * rnd(0.9, 1.1)]);
  opts.sort((a, b) => b[1] - a[1]);
  const kind = opts[0][0];
  const a = { kind, phase: 'move', t: 0 };
  if (kind === 'gather') {
    const free = trees.filter((t) => t.stock > 0 && !t.claimed);
    a.tree = free.reduce((x, y) => (x.g.position.distanceTo(p.pup.root.position) < y.g.position.distanceTo(p.pup.root.position) ? x : y));
    a.tree.claimed = p; a.to = a.tree.g.position.clone().multiplyScalar(0.93); a.dur = 3;
  } else if (kind === 'socialize') {
    const others = people.filter((o) => o !== p && o.action?.kind !== 'socialize' && o.action?.kind !== 'rest');
    if (!others.length) { a.kind = 'dance'; a.to = p.home.clone().multiplyScalar(0.75); a.dur = 4; return a; }
    a.with = others.reduce((x, y) => ((p.friends[y.name] || 0) > (p.friends[x.name] || 0) || Math.random() < 0.3 ? y : x));
    a.dur = 3.5;
  } else if (kind === 'rest') { a.to = p.home.clone(); a.dur = 6; }
  else if (kind === 'build') { a.to = p.home.clone().multiplyScalar(0.8); a.dur = 3.5; }
  else if (kind === 'dance') { a.to = new THREE.Vector3(rnd(-1.2, 1.2), 0, rnd(-1.2, 1.2)); a.dur = 5; }
  else { a.to = p.home.clone().multiplyScalar(0.78); a.dur = 4; }
  return a;
}

const LINES = {
  greet: ['Hey {o}!', 'Hi {o}, how are you?', 'Morning, {o}!'],
  house: ['My house has {n} of 6 parts now.', 'I just finished my {s}!', 'Wood is hard to find today.'],
  done: ['My home is finished!', 'Come visit my house sometime.'],
  reply: ['Nice! Keep going.', 'Wow, that is fast.', 'I need more wood too.', 'See you at the plaza!'],
};
const fill = (s, p, o) => s.replace('{o}', o?.name || '').replace('{n}', p.house.built).replace('{s}', STAGE_NAMES[Math.max(0, p.house.built - 1)]);

function walkTo(p, to, dt) {
  const r = p.pup.root.position, d = to.clone().sub(r).setY(0), L = d.length();
  if (L < 0.45) return true;
  r.addScaledVector(d.normalize(), Math.min(L, 1.25 * dt)); p.pup.root.rotation.y = Math.atan2(d.x, d.z);
  anim(p, 'walk', 1.05); return false;
}

function step(p, dt) {
  const n = p.needs, a = p.action;
  n.energy = Math.max(0, n.energy - dt * (a && ['gather', 'build'].includes(a.kind) ? 0.010 : 0.004));
  n.social = Math.max(0, n.social - dt * 0.006); n.fun = Math.max(0, n.fun - dt * 0.004);
  p.carry.visible = p.wood > 0;
  if (!a) { p.action = choose(p); return; }
  if (a.kind === 'socialize' && a.phase === 'move') a.to = a.with.pup.root.position.clone().lerp(p.pup.root.position, 0.35);
  if (a.phase === 'move') { if (walkTo(p, a.to, dt) || (a.kind === 'socialize' && p.pup.root.position.distanceTo(a.with.pup.root.position) < 1.3)) start(p, a); return; }
  a.t += dt;
  if (a.kind === 'socialize') { const d = a.with.pup.root.position.clone().sub(p.pup.root.position); p.pup.root.rotation.y = Math.atan2(d.x, d.z); }
  if (a.t >= a.dur) finish(p, a);
}

function start(p, a) {
  a.phase = 'do';
  if (a.kind === 'gather') { anim(p, 'squat', 1.2); say(p, 'Chopping wood...', 2); }
  if (a.kind === 'build') { anim(p, 'lift_box', 1); say(p, `Building my ${STAGE_NAMES[p.house.built]}`, 2.5); }
  if (a.kind === 'rest') { anim(p, 'sit_to_stand', 0.35); say(p, 'Zzz...', 2); }
  if (a.kind === 'dance') { anim(p, 'hip_hop_groove', 1); say(p, pick(['This is fun!', 'Dance break!', 'Woo!']), 2); }
  if (a.kind === 'tidy') { anim(p, 'sweep_floor', 1); say(p, 'Keeping my home tidy.', 2); }
  if (a.kind === 'socialize') {
    const o = a.with; anim(p, 'wave_hello', 1);
    say(p, fill(pick(LINES.greet), p, o) + ' ' + fill(pick(p.house.built >= STAGES ? LINES.done : LINES.house), p, o), 3.5);
    if (!o.action || o.action.phase === 'move' || o.action.kind === 'dance' || o.action.kind === 'tidy') {
      o.action = { kind: 'chat', phase: 'do', t: 0, dur: 3.5, with: p }; anim(o, 'wave_hello', 1);
      const d = p.pup.root.position.clone().sub(o.pup.root.position); o.pup.root.rotation.y = Math.atan2(d.x, d.z);
      setTimeout(() => say(o, pick(LINES.reply), 2.5), 1200);
    }
  }
  if (a.kind === 'chat') anim(p, 'wave_hello', 1);
}

function finish(p, a) {
  const n = p.needs;
  if (a.kind === 'gather') {
    a.tree.claimed = null;
    if (a.tree.stock > 0) { a.tree.stock--; p.wood++; remember(p, 'Chopped some wood.');
      if (!a.tree.stock) { a.tree.g.scale.setScalar(0.3); a.tree.regrow = 60; } }
  }
  if (a.kind === 'build' && p.wood > 0 && p.house.built < STAGES) {
    p.wood--; buildStep(p.house); remember(p, `Built the ${STAGE_NAMES[p.house.built - 1]} of my house.`);
    if (p.house.built === STAGES) { remember(p, 'My home is finished! I feel proud.'); log(`<b>${esc(p.name)}</b> finished building a home!`); say(p, 'My home is finished!', 4); n.fun = Math.min(1, n.fun + 0.4); }
  }
  if (a.kind === 'rest') { n.energy = Math.min(1, n.energy + 0.55); remember(p, 'Rested at home.'); }
  if (a.kind === 'dance') { n.fun = Math.min(1, n.fun + 0.6); remember(p, 'Danced at the plaza.'); }
  if (a.kind === 'tidy') { n.fun = Math.min(1, n.fun + 0.15); }
  if (a.kind === 'socialize' || a.kind === 'chat') {
    const o = a.with; n.social = Math.min(1, n.social + 0.6);
    p.friends[o.name] = (p.friends[o.name] || 0) + 1;
    const f = p.friends[o.name];
    remember(p, `Talked with ${o.name}${f === 3 ? ' - we are becoming friends.' : '.'}`);
    if (a.kind === 'socialize' && f === 3) log(`<b>${esc(p.name)}</b> and <b>${esc(o.name)}</b> became friends.`);
  }
  p.action = null;
}

// ---------- time ----------
let simT = DAY * 0.33, speed = 1;
const clockText = () => { const day = Math.floor(simT / DAY) + 1, h = (simT % DAY) / DAY * 24; return `Day ${day}, ${String(Math.floor(h)).padStart(2, '0')}:${String(Math.floor((h % 1) * 60)).padStart(2, '0')}`; };
const isNight = () => { const h = (simT % DAY) / DAY * 24; return h < 6 || h > 21; };
function lighting() {
  const h = (simT % DAY) / DAY, s = Math.max(0, Math.sin((h - 0.25) * Math.PI * 2));
  sun.position.set(Math.cos(h * Math.PI * 2) * 20, 4 + s * 22, 8); sun.intensity = 0.25 + s * 2.2; hemi.intensity = 0.25 + s * 0.85;
  const sky = new THREE.Color(0x0b1026).lerp(new THREE.Color(0x87b8e8), s); scene.background = sky; scene.fog = new THREE.Fog(sky, 30, 70);
}
$('#speed').addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; speed = +b.dataset.s; for (const x of $('#speed').children) x.classList.toggle('on', x === b); });

// ---------- UI ----------
let followed = null;
const DOING = { gather: 'gathering wood', build: 'building', rest: 'resting', dance: 'dancing', tidy: 'tidying up', socialize: 'chatting', chat: 'chatting' };
function renderPeople() {
  const bar = (v, c) => `<i><b style="width:${Math.round(v * 100)}%;background:${c}"></b></i>`;
  $('#people').innerHTML = people.map((p, i) => `<li data-i="${i}" class="${p === followed ? 'sel' : ''}">
    <div class="row1"><span>${esc(p.name)} <small class="muted">(${p.trait})</small></span><span>🏠 ${p.house.built}/${STAGES}</span></div>
    <div class="doing">${p.action ? (p.action.phase === 'move' ? 'walking to ' : '') + DOING[p.action.kind] + (p.action.with ? ' with ' + esc(p.action.with.name) : '') : 'thinking...'}${p.wood ? ` · carrying ${p.wood} wood` : ''}</div>
    <div class="bars"><div>energy${bar(p.needs.energy, '#4aa3ff')}</div><div>social${bar(p.needs.social, '#ff8bd1')}</div><div>fun${bar(p.needs.fun, '#ffd84a')}</div><div>home${bar(p.house.built / STAGES, '#7bd389')}</div></div></li>`).join('');
}
function renderDiary() { $('#diaryTitle').textContent = followed ? `${followed.name}'s diary` : 'Diary'; $('#diary').innerHTML = (followed?.diary || []).map((d) => `<li>${esc(d)}</li>`).join(''); }
$('#people').addEventListener('click', (e) => { const li = e.target.closest('li[data-i]'); if (!li) return; const p = people[+li.dataset.i]; followed = followed === p ? null : p; renderDiary(); renderPeople(); });

// ---------- loop ----------
const clock = new THREE.Clock(), v = new THREE.Vector3();
let uiT = 0;
renderer.setAnimationLoop(() => {
  const real = Math.min(clock.getDelta(), 0.05);
  for (let k = 0; k < speed; k++) {
    const dt = real; simT += dt;
    for (const t of trees) if (t.regrow > 0 && (t.regrow -= dt) <= 0) { t.stock = 3; t.g.scale.setScalar(1); }
    for (const p of people) step(p, dt);
  }
  lighting();
  for (const p of people) {
    p.pup.update(real * speed);
    if (p.sayT > 0 && (p.sayT -= real * speed) <= 0) p.tag.querySelector('.say').textContent = '';
    v.copy(p.pup.bonePos('head') || p.pup.root.position); v.y += 0.35; v.project(camera);
    p.tag.style.left = `${(v.x * 0.5 + 0.5) * host.clientWidth}px`; p.tag.style.top = `${(-v.y * 0.5 + 0.5) * host.clientHeight}px`;
    p.tag.style.display = v.z < 1 ? '' : 'none';
  }
  if (followed) { const t = followed.pup.root.position; controls.target.lerp(new THREE.Vector3(t.x, 0.9, t.z), 0.08); }
  controls.update(); renderer.render(scene, camera);
  if ((uiT += real) > 0.4) { uiT = 0; renderPeople(); $('#clock').textContent = clockText(); }
});

window.MMV = { people, trees, get simT() { return simT; } };
(async () => {
  avatars = await getJSON('avatars');
  if (STATIC) avatars.forEach((a) => (a.url = a.url.replace(/^\//, '')));
  await Promise.all(MOTIONS.map(async (id) => (motions[id] = await getJSON(`motion/${id}`))));
  for (let i = 0; i < NAMES.length; i++) await spawn(i, NAMES.length);
  $('#loading').remove(); log('The villagers woke up. Each one wants to build a home.');
})();
