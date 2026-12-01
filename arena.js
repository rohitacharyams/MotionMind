// MotionMind Arena: build a team of 3D characters, train their stats, and battle AI teams.
// Fighters use MotionMind motions (walk, jabs, kicks, uppercuts) on any VRM avatar.
import * as THREE from 'three';
import { Puppet } from './avatar.js';

const $ = (s) => document.querySelector(s);
const STATIC = !!document.querySelector('meta[name="mm-static"]');
const url = (p) => (STATIC ? `api/${p}.json` : `/api/${p}`);
const getJSON = async (p) => (await fetch(url(p))).json();
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const ATTACKS = ['jab', 'jab_cross', 'front_kick', 'roundhouse_kick', 'uppercut'];
const POWER = { jab: 0.8, jab_cross: 1.1, front_kick: 1.2, roundhouse_kick: 1.5, uppercut: 1.3 };
const REACH = 0.95, UPGRADE_COST = 10;

// ---------- persistent profile (this browser) ----------
const KEY = 'mm_arena_v1';
const profile = JSON.parse(localStorage.getItem(KEY) || 'null') || {
  team: 'My Team', points: 30, wins: 0, losses: 0,
  fighters: [0, 1, 2].map((i) => ({ name: ['Ace', 'Blaze', 'Nova'][i], avatar: i, pow: 0, grd: 0, vit: 0 })),
};
const save = () => localStorage.setItem(KEY, JSON.stringify(profile));
const AI_TEAMS = ['Iron Lotus', 'Night Owls', 'Storm Kickers', 'Red Dragons', 'Pixel Ninjas', 'Bollywood Brawlers', 'Steel Tigers'];
const board = JSON.parse(localStorage.getItem(KEY + '_board') || 'null') || Object.fromEntries(AI_TEAMS.map((t, i) => [t, 120 - i * 15]));

// ---------- scene ----------
const host = $('#viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.shadowMap.enabled = true;
renderer.outputColorSpace = THREE.SRGBColorSpace; renderer.toneMapping = THREE.ACESFilmicToneMapping;
host.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x141826); scene.fog = new THREE.Fog(0x141826, 10, 24);
const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 100); camera.position.set(0, 3.2, 7.2); camera.lookAt(0, 0.9, 0);
scene.add(new THREE.HemisphereLight(0xffffff, 0x303446, 1.0));
const key = new THREE.DirectionalLight(0xffffff, 2.4); key.position.set(3, 7, 4); key.castShadow = true; key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, { left: -6, right: 6, top: 6, bottom: -6 }); scene.add(key);
const ring = new THREE.Mesh(new THREE.CylinderGeometry(4.2, 4.4, 0.2, 64), new THREE.MeshStandardMaterial({ color: 0x2a2f45, roughness: 0.8 }));
ring.position.y = -0.1; ring.receiveShadow = true; scene.add(ring);
const edge = new THREE.Mesh(new THREE.TorusGeometry(4.2, 0.05, 8, 96), new THREE.MeshStandardMaterial({ color: 0xff3d8b, emissive: 0x661030 }));
edge.rotation.x = Math.PI / 2; edge.position.y = 0.01; scene.add(edge);
const floor = new THREE.Mesh(new THREE.CircleGeometry(30, 64), new THREE.MeshStandardMaterial({ color: 0x10131c }));
floor.rotation.x = -Math.PI / 2; floor.position.y = -0.2; scene.add(floor);
function resize() { const w = host.clientWidth, h = host.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
new ResizeObserver(resize).observe(host);

// ---------- data ----------
let avatars = [];
const motions = {};
const loadMotion = async (id) => (motions[id] ||= await getJSON(`motion/${id}`));

// ---------- UI ----------
function renderProfile() {
  $('#pPoints').textContent = profile.points;
  $('#pRecord').textContent = `${profile.wins}W ${profile.losses}L`;
  $('#teamName').value = profile.team;
  $('#roster').innerHTML = profile.fighters.map((f, i) => `<li data-i="${i}">
    <div class="top"><input class="fname" value="${esc(f.name)}" maxlength="12" style="width:90px;background:#0b0d12;border:1px solid var(--line);border-radius:6px;padding:4px 6px;color:var(--text)">
      <select class="fav">${avatars.map((a, k) => `<option value="${k}" ${k === f.avatar ? 'selected' : ''}>${esc(a.name)}</option>`).join('')}</select>
      <span class="lvl">Lv ${1 + f.pow + f.grd + f.vit}</span></div>
    <div class="stats">${[['pow', 'Power'], ['grd', 'Guard'], ['vit', 'Vitality']].map(([k, n]) =>
      `<div>${n}<b>${f[k]}</b><button data-up="${k}" ${profile.points < UPGRADE_COST ? 'disabled' : ''}>Train +1</button></div>`).join('')}</div></li>`).join('');
  const entries = Object.entries({ ...board, [profile.team]: profile.wins * 25 + profile.points });
  $('#board').innerHTML = entries.sort((a, b) => b[1] - a[1]).map(([t, s]) => `<li class="${t === profile.team ? 'me' : ''}"><span>${esc(t)}</span><b>${s}</b></li>`).join('');
}
$('#teamName').onchange = (e) => { profile.team = e.target.value.trim().slice(0, 24) || 'My Team'; save(); renderProfile(); };
$('#roster').addEventListener('change', (e) => {
  const li = e.target.closest('li[data-i]'); if (!li) return; const f = profile.fighters[+li.dataset.i];
  if (e.target.classList.contains('fname')) f.name = e.target.value.trim().slice(0, 12) || f.name;
  if (e.target.classList.contains('fav')) f.avatar = +e.target.value;
  save(); renderProfile(); if (!fighting) setupPreview();
});
$('#roster').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-up]'); if (!b || profile.points < UPGRADE_COST) return;
  profile.fighters[+b.closest('li').dataset.i][b.dataset.up]++; profile.points -= UPGRADE_COST; save(); renderProfile();
});
const log = (html) => { const li = document.createElement('li'); li.innerHTML = html; $('#log').prepend(li); };

// ---------- fighters ----------
const fighters = [];
function stats(f) { return { hp: 100 + 15 * f.vit, atk: 12 + 3 * f.pow, def: 2 + 2 * f.grd, spd: 1 + 0.04 * (f.pow + f.grd) }; }
async function spawn(def, team, x, z) {
  const p = new Puppet(scene); p.inPlace = true;
  await p.load(avatars[def.avatar % avatars.length].url);
  p.root.position.set(x, 0, z); p.root.rotation.order = 'YXZ'; p.root.rotation.y = team === 'blue' ? Math.PI / 2 : -Math.PI / 2;
  const disc = new THREE.Mesh(new THREE.RingGeometry(0.28, 0.4, 40), new THREE.MeshBasicMaterial({ color: team === 'blue' ? 0x4aa3ff : 0xff4d6d, transparent: true, opacity: 0.85 }));
  disc.rotation.x = -Math.PI / 2; disc.position.y = 0.015; p.root.add(disc);
  const s = stats(def);
  const f = { ...s, maxHp: s.hp, name: def.name, team, p, state: 'idle', cd: 0.5 + Math.random(), target: null, fall: 0 };
  const hp = document.createElement('div'); hp.className = `hp ${team}`; hp.innerHTML = `${esc(def.name)}<i><b style="width:100%"></b></i>`;
  $('#overlay').appendChild(hp); f.hpEl = hp;
  idle(f); fighters.push(f); return f;
}
function clearFighters() { for (const f of fighters) { scene.remove(f.p.root); f.hpEl.remove(); } fighters.length = 0; }
function idle(f) { if (f.p.motion === motions.walk && f.p.speed === 0) return; f.p.play(motions.walk, { loop: true, snap: true }); f.p.speed = 0; }
function moveAnim(f) { if (f.p.motion !== motions.walk || f.p.speed === 0) { f.p.play(motions.walk, { loop: true }); } f.p.speed = 1.1 * f.spd; }

function attack(f, foe) {
  const id = ATTACKS[Math.floor(Math.random() * ATTACKS.length)], m = motions[id];
  f.state = 'attack'; f.p.play(m, { loop: false, speed: 1.15 * f.spd, onEnd: () => { if (f.state === 'attack') { f.state = 'idle'; f.cd = 0.35 + Math.random() * 0.5 / f.spd; idle(f); } } });
  f.p.speed = 1.15 * f.spd;
  setTimeout(() => {                                         // hit lands mid-move
    if (!fighting || f.state !== 'attack' || foe.state === 'down') return;
    if (f.p.root.position.distanceTo(foe.p.root.position) > REACH + 0.35) return log(`${esc(f.name)}'s ${id.replace('_', ' ')} missed`);
    const dmg = Math.max(3, Math.round(f.atk * POWER[id] * (0.8 + Math.random() * 0.4) - foe.def));
    foe.hp = Math.max(0, foe.hp - dmg); popDamage(foe, dmg);
    const push = foe.p.root.position.clone().sub(f.p.root.position).setY(0).normalize().multiplyScalar(0.28);
    foe.p.root.position.add(push); foe.flash = 0.25;
    if (foe.hp <= 0) { foe.state = 'down'; foe.fall = 0.001; foe.p.speed = 0; log(`<b>${esc(f.name)}</b> knocked out <b>${esc(foe.name)}</b> with ${/^[aeiou]/.test(id) ? 'an' : 'a'} ${id.replace('_', ' ')}!`); }
  }, (m.duration_s * 0.45 * 1000) / (1.15 * f.spd));
}

const v = new THREE.Vector3();
function project(f) { const h = f.p.bonePos('head') || f.p.root.position; v.copy(h); v.y += 0.32; v.project(camera);
  return [(v.x * 0.5 + 0.5) * host.clientWidth, (-v.y * 0.5 + 0.5) * host.clientHeight]; }
function popDamage(f, n) { const [x, y] = project(f); const d = document.createElement('div'); d.className = 'dmg'; d.textContent = `-${n}`;
  d.style.left = `${x - 12}px`; d.style.top = `${y}px`; $('#overlay').appendChild(d); setTimeout(() => d.remove(), 900); }

// ---------- battle ----------
let fighting = false, onFinish = null;
function step(dt) {
  for (const f of fighters) {
    if (f.state === 'down') { if (f.fall < 1) { f.fall = Math.min(1, f.fall + dt * 2.2); f.p.root.rotation.x = -Math.PI / 2 * f.fall * f.fall; } continue; }
    if (!fighting || f.state === 'attack' || f.state === 'win') continue;
    const foes = fighters.filter((o) => o.team !== f.team && o.state !== 'down');
    if (!foes.length) continue;
    f.target = foes.reduce((a, b) => (a.p.root.position.distanceTo(f.p.root.position) < b.p.root.position.distanceTo(f.p.root.position) ? a : b));
    const d = f.target.p.root.position.clone().sub(f.p.root.position).setY(0), dist = d.length();
    f.p.root.rotation.y = Math.atan2(d.x, d.z);
    f.cd -= dt;
    if (dist > REACH) { moveAnim(f); f.p.root.position.addScaledVector(d.normalize(), Math.min(dist - REACH, 1.0 * f.spd * dt)); }
    else if (f.cd <= 0) attack(f, f.target);
    else idle(f);
  }
  for (let i = 0; i < fighters.length; i++) for (let j = i + 1; j < fighters.length; j++) {   // keep bodies apart
    const a = fighters[i], b = fighters[j]; if (a.state === 'down' || b.state === 'down') continue;
    const d = a.p.root.position.clone().sub(b.p.root.position).setY(0), L = d.length();
    if (L < 0.6 && L > 1e-4) { d.multiplyScalar((0.6 - L) / L / 2); a.p.root.position.add(d); b.p.root.position.sub(d); }
  }
  for (const f of fighters) { const r = f.p.root.position, L = Math.hypot(r.x, r.z); if (L > 3.9) { r.x *= 3.9 / L; r.z *= 3.9 / L; } }
  if (fighting) {
    const alive = (t) => fighters.some((f) => f.team === t && f.state !== 'down');
    if (!alive('blue') || !alive('red')) { fighting = false; onFinish?.(alive('blue')); }
  }
}

async function setupPreview() {
  clearFighters();
  for (let i = 0; i < profile.fighters.length; i++) await spawn(profile.fighters[i], 'blue', -1.2, (i - 1) * 1.3);
}

function makeOpponent() {
  const lvl = profile.fighters.reduce((s, f) => s + f.pow + f.grd + f.vit, 0) / 3 + profile.wins * 0.6;
  const name = AI_TEAMS[Math.floor(Math.random() * AI_TEAMS.length)];
  const fs = ['Rex', 'Kira', 'Zed'].map((n, i) => {
    const pts = Math.max(0, Math.round(lvl + (Math.random() * 2 - 1))); const a = Math.floor(Math.random() * (pts + 1)), b = Math.floor(Math.random() * (pts - a + 1));
    return { name: n, avatar: (i + 1 + profile.wins) % avatars.length, pow: a, grd: b, vit: pts - a - b };
  });
  return { name, fs };
}

$('#fightBtn').onclick = async () => {
  if (fighting) return;
  $('#fightBtn').disabled = true; $('#banner').hidden = true;
  const opp = makeOpponent();
  $('#vs').textContent = `${profile.team} vs ${opp.name}`;
  clearFighters();
  for (let i = 0; i < 3; i++) await spawn(profile.fighters[i], 'blue', -2.2, (i - 1) * 1.3);
  for (let i = 0; i < 3; i++) await spawn(opp.fs[i], 'red', 2.2, (i - 1) * 1.3);
  log(`<b>${esc(profile.team)}</b> vs <b>${esc(opp.name)}</b>: fight!`);
  banner('FIGHT!', 1000);
  fighting = true;
  onFinish = async (won) => {
    const prize = won ? 20 + 5 * profile.wins : 5;
    if (won) { profile.wins++; board[opp.name] = Math.max(0, (board[opp.name] || 50) - 10); } else { profile.losses++; board[opp.name] = (board[opp.name] || 50) + 15; }
    profile.points += prize; save(); localStorage.setItem(KEY + '_board', JSON.stringify(board));
    for (const f of fighters) if (f.state !== 'down') { f.state = 'win'; f.p.play(motions.hip_hop_groove, { loop: true }); f.p.speed = 1; }
    banner(won ? `VICTORY +${prize} pts` : `DEFEAT +${prize} pts`, 0);
    log(won ? `<b>${esc(profile.team)} won!</b> +${prize} points` : `${esc(opp.name)} won. +${prize} points for trying`);
    renderProfile(); $('#fightBtn').disabled = false;
  };
};
function banner(text, ms) { const b = $('#banner'); b.textContent = text; b.hidden = false; if (ms) setTimeout(() => (b.hidden = true), ms); }

// ---------- loop ----------
const clock = new THREE.Clock();
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.05), t = clock.elapsedTime;
  step(dt);
  for (const f of fighters) {
    f.p.update(dt);
    const [x, y] = project(f); f.hpEl.style.left = `${x}px`; f.hpEl.style.top = `${y - 26}px`;
    f.hpEl.style.opacity = f.state === 'down' ? 0.35 : 1; f.hpEl.querySelector('b').style.width = `${(100 * f.hp) / f.maxHp}%`;
  }
  camera.position.x = Math.sin(t * 0.12) * 1.2; camera.lookAt(0, 0.9, 0);
  renderer.render(scene, camera);
});

window.MMA = { fighters, profile, step, get fighting() { return fighting; } };
(async () => {
  avatars = await getJSON('avatars');
  if (STATIC) avatars.forEach((a) => (a.url = a.url.replace(/^\//, '')));
  await Promise.all(['walk', 'hip_hop_groove', ...ATTACKS].map(loadMotion));
  renderProfile(); await setupPreview(); $('#loading').remove();
})();
