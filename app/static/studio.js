// MotionMind Studio: build a scene with several characters, give each one a motion, play / scrub,
// export the animated scene as GLB (Blender, Unity, Unreal) or record a reel straight from the viewport.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { Puppet } from './avatar.js';

const $ = (s) => document.querySelector(s);
// Static mode (free static hosting): motions/avatars are precomputed JSON files, there is no server.
const STATIC = !!document.querySelector('meta[name="mm-static"]');
const staticUrl = (u) => u.replace(/^\/api\/(.*)$/, 'api/$1.json').replace(/^\/avatars\//, 'avatars/');
const api = async (u, o) => {
  if (STATIC) {
    if (u === '/api/avatars/upload') { const f = o.body.get('file'); return { id: 'local_' + Date.now(), name: f.name.replace(/\.vrm$/i, '').slice(0, 40), license: 'Your file (stays on your device)', url: URL.createObjectURL(f) }; }
    if (u === '/api/generate') throw new Error('Text-to-motion generation is not live on this free demo yet. Pick from the library, or run MotionMind locally with a GPU.');
    u = staticUrl(u);
  }
  const r = await fetch(u, o); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json();
};
const toast = (m, ms = 3500) => { const t = $('#toast'); t.textContent = m; t.hidden = false; clearTimeout(toast.h); toast.h = setTimeout(() => (t.hidden = true), ms); };
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

// ---------- renderer / scene ----------
const host = $('#viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace; renderer.toneMapping = THREE.ACESFilmicToneMapping;
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 100);
camera.position.set(0, 1.5, 5.2);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.95, 0); controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.495;
const hemi = new THREE.HemisphereLight(0xffffff, 0x2a2f3a, 1.1); scene.add(hemi);
const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(3, 6, 4); key.castShadow = true;
key.shadow.mapSize.set(2048, 2048); Object.assign(key.shadow.camera, { left: -6, right: 6, top: 6, bottom: -6 }); scene.add(key);
const rim = new THREE.DirectionalLight(0x9db8ff, 1.2); rim.position.set(-4, 3, -5); scene.add(rim);
const floor = new THREE.Mesh(new THREE.CircleGeometry(12, 64), new THREE.MeshStandardMaterial({ roughness: 0.85 }));
floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
const grid = new THREE.GridHelper(24, 48, 0x000000, 0x000000); grid.material.opacity = 0.08; grid.material.transparent = true; scene.add(grid);
const BACKDROPS = { studio: [0xd9dce4, 0xc9ccd5], stage: [0x101320, 0x1b1f2e], dusk: [0x2b1d3a, 0x3a2a3f] };
function setBackdrop(k) { const [bg, fl] = BACKDROPS[k]; scene.background = new THREE.Color(bg); scene.fog = new THREE.Fog(bg, 9, 22); floor.material.color.set(fl); }
setBackdrop('studio');

function resize() { const w = host.clientWidth, h = host.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); }
new ResizeObserver(resize).observe(host);

// ---------- state ----------
let avatars = [], motions = [], selected = null, playing = true, T = 0;
const actors = [];
const motionCache = new Map();
const getMotion = async (id) => { if (!motionCache.has(id)) motionCache.set(id, api(`/api/motion/${id}`)); return motionCache.get(id); };
// Each character owns an independent motion TRACK: an ordered list of clips, each with its own speed.
const clipLen = (c) => c.motion.duration_s / c.speed;
const trackLen = (a) => a.clips.reduce((s, c) => s + clipLen(c), 0);
const sceneLength = () => Math.max(2, ...actors.map((a) => (a.clips.length ? trackLen(a) + a.delay : 0)));

// Chain root travel so clip N+1 starts where clip N ended (no teleporting between clips).
function recomputeOffsets(a) {
  const p = a.puppet; if (!p.vrm) return;
  const sign = p.isVrm0 ? -1 : 1; let ax = 0, az = 0;
  for (const c of a.clips) {
    const v = c.motion.vrm, s = p.hipsY / v.hips_rest_height, h0 = v.hips[0], h1 = v.hips[v.hips.length - 1];
    c.offset = new THREE.Vector3(ax - h0[0] * s * sign, 0, az - h0[2] * s * sign);
    ax = c.offset.x + h1[0] * s * sign; az = c.offset.z + h1[2] * s * sign;
  }
}

async function addActor(avatarIdx = actors.length % Math.max(1, avatars.length), motionIds = ['walk'], from = null) {
  const a = { id: crypto.randomUUID(), puppet: new Puppet(scene), avatar: from?.avatar || avatars[avatarIdx], clips: [], delay: from?.delay || 0, inPlace: from?.inPlace || false, loop: true };
  a.puppet.root.position.set((actors.length % 2 ? 1 : -1) * Math.ceil(actors.length / 2) * 1.1, 0, 0);
  if (from) a.puppet.root.rotation.y = from.puppet.root.rotation.y;
  actors.push(a); select(a); renderActors();
  await setAvatar(a, a.avatar);
  for (const id of motionIds) if (motions.some((m) => m.id === id)) await addClip(a, id, from?.clips.find((c) => c.id === id)?.speed);
}
async function setAvatar(a, av) {
  a.avatar = av; renderActors();
  try { await a.puppet.load(av.url); } catch (e) { toast(`Could not load ${av.name}: ${e.message}`); }
  recomputeOffsets(a);
}
async function addClip(a, id, speed = 1) {
  let motion; try { motion = await getMotion(id); } catch (e) { return toast(`Motion failed: ${e.message}`); }
  a.clips.push({ key: crypto.randomUUID(), id, motion, speed });
  recomputeOffsets(a); renderActors(); renderProps(); renderLibrary();
}
function editTrack(a) { recomputeOffsets(a); renderActors(); renderProps(); renderLibrary(); }
function removeActor(a) {
  const i = actors.indexOf(a); if (i < 0) return;
  scene.remove(a.puppet.root); actors.splice(i, 1);
  select(actors[0] || null); renderActors();
}
function select(a) { selected = a; renderActors(); renderProps(); renderLibrary(); }

// ---------- UI ----------
function renderActors() {
  $('#actors').innerHTML = actors.map((a, i) => `<li data-id="${a.id}" class="${a === selected ? 'sel' : ''}">
    <span class="dot">${i + 1}</span><span>${esc(a.avatar?.name || '...')}<small>${esc(a.clips.map((c) => c.motion.title).join(' → ') || 'no motion yet')}</small></span></li>`).join('')
    || '<li class="muted">Add a character to start your scene.</li>';
}
function renderProps() {
  const a = selected; $('#props').hidden = !a; if (!a) return;
  $('#pAvatar').innerHTML = avatars.map((v, i) => `<option value="${i}" ${v === a.avatar ? 'selected' : ''}>${esc(v.name)} - ${esc(v.license)}</option>`).join('');
  $('#track').innerHTML = a.clips.map((c, i) => `<li data-k="${c.key}"><span class="n">${i + 1}</span><span class="t">${esc(c.motion.title)}<small>${clipLen(c).toFixed(1)}s</small></span>
    <select data-act="speed" title="Speed">${[0.5, 0.75, 1, 1.25, 1.5, 2].map((s) => `<option ${s === c.speed ? 'selected' : ''} value="${s}">${s}x</option>`).join('')}</select>
    <button data-act="up" title="Move earlier" ${i ? '' : 'disabled'}>&uarr;</button><button data-act="down" title="Move later" ${i < a.clips.length - 1 ? '' : 'disabled'}>&darr;</button><button data-act="del" title="Remove">&times;</button></li>`).join('')
    || '<li class="muted">Empty. Click motions in the library to add them here.</li>';
  $('#trackLen').textContent = a.clips.length ? `${trackLen(a).toFixed(1)}s` : '';
  $('#pX').value = a.puppet.root.position.x; $('#pZ').value = a.puppet.root.position.z;
  $('#pRot').value = Math.round(THREE.MathUtils.radToDeg(a.puppet.root.rotation.y));
  $('#pDelay').value = a.delay; $('#pInPlace').checked = a.inPlace; $('#pLoop').checked = a.loop;
  const others = actors.filter((x) => x !== a);
  $('#iPartner').innerHTML = '<option value="">Nobody</option>' + others.map((x) => `<option value="${x.id}" ${a.interact?.partner === x.id ? 'selected' : ''}>#${actors.indexOf(x) + 1} ${esc(x.avatar?.name || '')}</option>`).join('');
  $('#iKind').value = a.interact?.kind || 'handshake';
  $('#iFrom').value = a.interact?.from ?? 1; $('#iTo').value = a.interact?.to ?? 3;
  $('#interactBox').classList.toggle('off', !a.interact);
}
function renderLibrary() {
  const q = $('#search').value.trim().toLowerCase();
  const cats = {};
  for (const m of motions) if (!q || m.title.toLowerCase().includes(q) || m.category.toLowerCase().includes(q)) (cats[m.category] ||= []).push(m);
  $('#library').innerHTML = Object.entries(cats).map(([c, ms]) => `<div class="cat">${esc(c)}</div><div class="chips">${
    ms.map((m) => `<button data-m="${esc(m.id)}" class="${selected?.clips.some((c) => c.id === m.id) ? 'on' : ''}" title="Add to the selected character's track">${esc(m.title)}</button>`).join('')}</div>`).join('')
    || '<p class="muted">No match. Describe it above and generate it.</p>';
}

$('#actors').addEventListener('click', (e) => { const li = e.target.closest('li[data-id]'); if (li) select(actors.find((a) => a.id === li.dataset.id)); });
$('#addActor').onclick = () => addActor();
$('#delActor').onclick = () => selected && removeActor(selected);
$('#pAvatar').onchange = (e) => selected && setAvatar(selected, avatars[+e.target.value]);
$('#pX').oninput = (e) => selected && (selected.puppet.root.position.x = +e.target.value);
$('#pZ').oninput = (e) => selected && (selected.puppet.root.position.z = +e.target.value);
$('#pRot').oninput = (e) => selected && (selected.puppet.root.rotation.y = THREE.MathUtils.degToRad(+e.target.value));
$('#pDelay').onchange = (e) => selected && (selected.delay = Math.max(0, +e.target.value || 0));
$('#pInPlace').onchange = (e) => selected && (selected.inPlace = e.target.checked);
$('#pLoop').onchange = (e) => selected && (selected.loop = e.target.checked);
function readInteract() {
  if (!selected) return;
  const partner = $('#iPartner').value;
  for (const x of actors) if (x !== selected && x.interact?.partner === selected.id) x.interact = null;   // one pair per character
  selected.interact = partner ? { partner, kind: $('#iKind').value, from: +$('#iFrom').value || 0, to: Math.max(+$('#iTo').value || 0, (+$('#iFrom').value || 0) + 0.2) } : null;
  $('#interactBox').classList.toggle('off', !selected.interact);
}
for (const id of ['#iPartner', '#iKind', '#iFrom', '#iTo']) $(id).onchange = readInteract;
$('#dupActor').onclick = () => selected && addActor(0, selected.clips.map((c) => c.id), selected);
$('#track').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-act]'), li = e.target.closest('li[data-k]'); if (!b || !li || !selected) return;
  const cs = selected.clips, i = cs.findIndex((c) => c.key === li.dataset.k);
  if (b.dataset.act === 'del') cs.splice(i, 1);
  else { const j = b.dataset.act === 'up' ? i - 1 : i + 1; [cs[i], cs[j]] = [cs[j], cs[i]]; }
  editTrack(selected);
});
$('#track').addEventListener('change', (e) => {
  const li = e.target.closest('li[data-k]'); if (!li || !selected) return;
  selected.clips.find((c) => c.key === li.dataset.k).speed = +e.target.value; editTrack(selected);
});
$('#library').addEventListener('click', (e) => { const b = e.target.closest('button[data-m]'); if (!b) return; if (!selected) return toast('Add a character first'); addClip(selected, b.dataset.m); });
$('#search').oninput = renderLibrary;
$('#backdrop').onchange = (e) => setBackdrop(e.target.value);
$('#aspect').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  for (const x of $('#aspect').children) x.classList.toggle('on', x === b);
  $('#frame').className = 'frame' + ({ '16/9': ' r169', '9/16': ' r916' }[b.dataset.a] || '');
});
$('#vrmUpload').onchange = async (e) => {
  const f = e.target.files[0]; if (!f || !selected) return;
  const fd = new FormData(); fd.append('file', f);
  try { const av = await api('/api/avatars/upload', { method: 'POST', body: fd }); avatars.push(av); await setAvatar(selected, av); renderProps(); toast(`${av.name} added`); }
  catch (err) { toast(err.message); }
  e.target.value = '';
};
$('#genForm').onsubmit = async (e) => {
  e.preventDefault();
  const prompt = $('#prompt').value.trim(); if (prompt.length < 3) return;
  $('#genMsg').textContent = 'Sending to the motion generator...';
  try {
    const r = await api('/api/generate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt }) });
    if (r.motion_id) { motions = await api('/api/motions'); renderLibrary(); if (selected) await addClip(selected, r.motion_id); $('#genMsg').textContent = 'Done - added to the selected character.'; }
    else $('#genMsg').textContent = `Queued (#${r.position}). Generated motions appear in the library when the GPU batch finishes.`;
  } catch (err) { $('#genMsg').textContent = err.message; }
};

// ---------- timeline ----------
const playBtn = $('#playBtn');
playBtn.onclick = () => { playing = !playing; playBtn.innerHTML = playing ? '&#10074;&#10074;' : '&#9654;'; };
$('#scrub').oninput = (e) => { T = +e.target.value * sceneLength(); playing = false; playBtn.innerHTML = '&#9654;'; };

const BLEND_S = 0.3;
function poseActor(a, t, dt, deferUpdate = false) {
  const p = a.puppet; if (!p.vrm) return;
  if (!a.clips.length) { if (!deferUpdate) p.vrm.update(dt); return; }
  const L = trackLen(a); let lt = Math.max(0, t - a.delay);
  lt = a.loop && $('#loopChk').checked ? lt % L : Math.min(lt, L - 1e-3);
  let i = 0, start = 0;
  while (i < a.clips.length - 1 && lt >= start + clipLen(a.clips[i])) { start += clipLen(a.clips[i]); i++; }
  const c = a.clips[i], local = (lt - start) * c.speed;
  p.inPlace = a.inPlace; p.snap = true; p.blend = 0;
  const off = (k) => (a.inPlace ? p.offset.set(0, 0, 0) : p.offset.copy(a.clips[k].offset));
  if (i > 0 && local < BLEND_S) {                       // crossfade from the end of the previous clip
    const pc = a.clips[i - 1]; p.motion = pc.motion; p.t = pc.motion.duration_s - 1e-3; off(i - 1); p.pose();
    p.prev = {}; for (const b of HUMAN_BONES) { const n = p.vrm.humanoid.getNormalizedBoneNode(b); if (n) p.prev[b] = n.quaternion.clone(); }
    p.prevHips = p.vrm.humanoid.getNormalizedBoneNode('hips').position.clone();
    p.blend = 1 - local / BLEND_S;
  }
  p.motion = c.motion; p.t = Math.min(local, c.motion.duration_s - 1e-3); off(i); p.pose();
  if (!deferUpdate) p.vrm.update(dt);
}
function poseAt(t, dt = 0) {
  for (const a of actors) poseActor(a, t, dt, true);
  applyInteractions(t);
  for (const a of actors) a.puppet.vrm?.update(dt);
}

// ---------- interactions (two characters) ----------
// Each character keeps its own motion track; an interaction adds a contact constraint on top of it, solved with
// arm IK and blended in/out over the chosen time window. Kinds: face (turn to each other), handshake, highfive, holdhands.
const _v = new THREE.Vector3(), _w = new THREE.Vector3(), _q = new THREE.Quaternion(), _pq = new THREE.Quaternion();
const smooth = (x) => x * x * (3 - 2 * x);
function weightAt(it, t) {
  const r = 0.35; if (t < it.from - r || t > it.to + r) return 0;
  return smooth(Math.min(1, Math.max(0, (t - (it.from - r)) / r), Math.max(0, ((it.to + r) - t) / r)));
}
function reach(p, side, target, w) {                       // CCD two-bone IK on the normalized arm, weighted
  const H = p.vrm.humanoid, hand = H.getNormalizedBoneNode(`${side}Hand`);
  const chain = [H.getNormalizedBoneNode(`${side}LowerArm`), H.getNormalizedBoneNode(`${side}UpperArm`)];
  if (!hand || chain.some((b) => !b)) return;
  const goal = hand.getWorldPosition(new THREE.Vector3()).lerp(target, w);
  for (let it = 0; it < 10; it++) {
    for (const b of chain) {
      p.vrm.scene.updateMatrixWorld(true);
      const bp = b.getWorldPosition(new THREE.Vector3()), e = hand.getWorldPosition(_v).sub(bp).normalize(), g = _w.copy(goal).sub(bp).normalize();
      const rot = _q.setFromUnitVectors(e, g); b.parent.getWorldQuaternion(_pq);
      b.quaternion.premultiply(_pq.clone().invert().multiply(rot).multiply(_pq));
    }
    p.vrm.scene.updateMatrixWorld(true);
    if (hand.getWorldPosition(_v).distanceTo(goal) < 0.01) break;
  }
}
function applyInteractions(t) {
  for (const a of actors) {
    const it = a.interact, b = it && actors.find((x) => x.id === it.partner);
    if (!it || !b || !a.puppet.vrm || !b.puppet.vrm) continue;
    const w = weightAt(it, t); if (!w) continue;
    const pa = a.puppet, pb = b.puppet, ha = pa.bonePos('hips'), hb = pb.bonePos('hips');
    if (it.kind !== 'holdhands') {                         // turn to face each other
      const ya = Math.atan2(hb.x - ha.x, hb.z - ha.z), yb = Math.atan2(ha.x - hb.x, ha.z - hb.z);
      for (const [p, y] of [[pa, ya], [pb, yb]]) {
        const hips = p.vrm.humanoid.getNormalizedBoneNode('hips');
        // Facing from the body itself (character's left hip minus right hip, crossed with up), not from the hip
        // bone's rotation: VRM0 and VRM1 rigs have opposite bone forward axes, which turned one character away.
        p.vrm.scene.updateMatrixWorld(true);
        const side = p.bonePos('leftUpperLeg').sub(p.bonePos('rightUpperLeg'));
        const cur = Math.atan2(-side.z, side.x);
        let d = y - cur; d = Math.atan2(Math.sin(d), Math.cos(d));
        hips.quaternion.premultiply(_q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), d * w));
      }
      pa.vrm.scene.updateMatrixWorld(true); pb.vrm.scene.updateMatrixWorld(true);
    }
    if (it.kind === 'face') continue;
    const [sa, sb] = it.kind === 'holdhands' ? ['left', 'right'] : ['right', 'right'];
    const A = pa.bonePos(`${sa}Hand`), B = pb.bonePos(`${sb}Hand`), mid = A.clone().add(B).multiplyScalar(0.5);
    const hipY = (ha.y + hb.y) / 2, headY = (pa.bonePos('head').y + pb.bonePos('head').y) / 2;
    mid.y = it.kind === 'highfive' ? headY + 0.15 : it.kind === 'handshake' ? hipY + 0.15 : hipY - 0.02;
    reach(pa, sa, mid, w); reach(pb, sb, mid, w);
  }
}

// ---------- export GLB ----------
const HUMAN_BONES = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head', 'leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand',
  'rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'leftToes', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 'rightToes'];
$('#exportBtn').onclick = async () => {
  if (!actors.some((a) => a.clips.length)) return toast('Give at least one character a motion first');
  const fps = 30, len = sceneLength(), n = Math.ceil(len * fps) + 1, times = Float32Array.from({ length: n }, (_, i) => i / fps);
  const tracks = [];
  const nodes = actors.filter((a) => a.puppet.vrm).flatMap((a) => HUMAN_BONES.map((b) => a.puppet.vrm.humanoid.getRawBoneNode(b)).filter(Boolean));
  const qs = nodes.map(() => new Float32Array(n * 4)), hp = nodes.map(() => new Float32Array(n * 3));
  for (let i = 0; i < n; i++) { poseAt(i / fps); nodes.forEach((nd, k) => { nd.quaternion.toArray(qs[k], i * 4); nd.position.toArray(hp[k], i * 3); }); }
  nodes.forEach((nd, k) => tracks.push(new THREE.QuaternionKeyframeTrack(`${nd.uuid}.quaternion`, times, qs[k])));
  for (const a of actors) {
    const h = a.puppet.vrm?.humanoid.getRawBoneNode('hips'); if (!h) continue;
    const k = nodes.indexOf(h); tracks.push(new THREE.VectorKeyframeTrack(`${h.uuid}.position`, times, hp[k]));
  }
  const clip = new THREE.AnimationClip('MotionMindScene', len, tracks);
  // MToon is a custom shader; swap to standard PBR materials for a portable file, then restore.
  const swapped = [];
  const root = new THREE.Group(); root.name = 'MotionMindScene';
  for (const a of actors) {
    a.puppet.root.traverse((o) => { if (!o.isMesh) return; const ms = Array.isArray(o.material) ? o.material : [o.material];
      const std = ms.map((m) => new THREE.MeshStandardMaterial({ map: m.map || m.uniforms?.map?.value || null, color: m.color || m.uniforms?.litFactor?.value || 0xffffff, transparent: m.transparent, alphaTest: m.alphaTest, side: m.side }));
      swapped.push([o, o.material]); o.material = Array.isArray(o.material) ? std : std[0]; });
  }
  const parents = actors.map((a) => [a.puppet.root, a.puppet.root.parent]);
  parents.forEach(([r]) => root.add(r));
  try {
    const glb = await new GLTFExporter().parseAsync(root, { binary: true, animations: [clip] });
    const url = URL.createObjectURL(new Blob([glb], { type: 'model/gltf-binary' }));
    Object.assign(document.createElement('a'), { href: url, download: 'motionmind_scene.glb' }).click();
    toast('Exported motionmind_scene.glb - import into Blender, Unity or Unreal');
  } catch (e) { toast(`Export failed: ${e.message}`); }
  finally { parents.forEach(([r, p]) => p.add(r)); swapped.forEach(([o, m]) => (o.material = m)); poseAt(T); }
};

// ---------- record reel ----------
// Frame-exact: we pose + render every frame ourselves and push it with requestFrame(), so the video is complete
// and correctly timed even if the browser throttles animation frames.
let recording = false;
$('#recordBtn').onclick = async () => {
  if (recording) return;
  if (!actors.some((a) => a.clips.length)) return toast('Give at least one character a motion first');
  const type = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find((t) => MediaRecorder.isTypeSupported(t));
  if (!type) return toast('This browser cannot record video');
  const stream = renderer.domElement.captureStream(0), track = stream.getVideoTracks()[0];
  const rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 8e6 }), chunks = [];
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  const done = new Promise((r) => (rec.onstop = r));
  recording = true; playing = false; $('#rec').hidden = false; rec.start(250);
  const fps = 30, n = Math.round(sceneLength() * fps), t0 = performance.now();
  // MessageChannel ticks are not throttled like setTimeout in background tabs, so frames keep real-time spacing.
  const tick = () => new Promise((r) => { const ch = new MessageChannel(); ch.port1.onmessage = r; ch.port2.postMessage(0); });
  for (let i = 0; i < n; i++) {
    poseAt(i / fps, 1 / fps); controls.update(); renderer.render(scene, camera); track.requestFrame();
    $('#time').textContent = `REC ${Math.round((100 * i) / n)}%`;
    while (performance.now() - t0 < ((i + 1) * 1000) / fps) await tick();
  }
  rec.stop(); await done; recording = false; $('#rec').hidden = true; playing = true;
  if (!chunks.length) return toast('Recording failed: no frames captured');
  const ext = type.includes('mp4') ? 'mp4' : 'webm';
  Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob(chunks, { type })), download: `motionmind_reel.${ext}` }).click();
  toast(`Reel saved (${ext.toUpperCase()}, ${(n / fps).toFixed(1)}s)`);
};

// ---------- loop ----------
const clock = new THREE.Clock();
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.05);
  if (recording) return;
  if (playing) { T += dt; if (!$('#loopChk').checked && T > sceneLength()) T = sceneLength(); }
  poseAt(T, dt);
  const L = sceneLength(); $('#scrub').value = (T % L) / L; $('#time').textContent = `${(T % L).toFixed(1)}s`;
  controls.update(); renderer.render(scene, camera);
});

// ---------- boot ----------
// Deterministic hook used by automated checks and frame-exact rendering: pose the scene at time t and render.
window.MM = {
  actors, sceneLength, camera, controls, addActor, addClip, setBackdrop,
  seek(t) { playing = false; T = t; poseAt(t, 0); controls.update(); renderer.render(scene, camera); return renderer.domElement; },
  boundaries(a) { let s = a.delay, out = []; for (const c of a.clips.slice(0, -1)) { s += clipLen(c); out.push(s); } return out; },
};
(async () => {
  try { [avatars, motions] = await Promise.all([api('/api/avatars'), api('/api/motions')]); }
  catch (e) { return toast(`Server not reachable: ${e.message}`, 8000); }
  if (STATIC) avatars.forEach((a) => (a.url = staticUrl(a.url)));
  renderLibrary();
  if (avatars.length) await addActor(Math.max(0, avatars.findIndex((v) => v.id.includes('Twist'))), ['walk', 'hip_hop_groove']);
  $('#loading')?.remove();
})();
