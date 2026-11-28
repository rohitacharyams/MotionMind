// MotionMind Studio: build a scene with several characters, give each one a motion, play / scrub,
// export the animated scene as GLB (Blender, Unity, Unreal) or record a reel straight from the viewport.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { Puppet } from './avatar.js';

const $ = (s) => document.querySelector(s);
const api = async (u, o) => { const r = await fetch(u, o); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); };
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
const sceneLength = () => Math.max(2, ...actors.map((a) => (a.motion ? a.motion.duration_s + a.delay : 0)));

async function addActor(avatarIdx = actors.length % Math.max(1, avatars.length), motionId = 'walk') {
  const a = { id: crypto.randomUUID(), puppet: new Puppet(scene), avatar: avatars[avatarIdx], motion: null, delay: 0 };
  a.puppet.root.position.set((actors.length % 2 ? 1 : -1) * Math.ceil(actors.length / 2) * 1.1, 0, 0);
  a.puppet.speed = 0;
  actors.push(a); select(a); renderActors();
  await setAvatar(a, a.avatar);
  if (motions.some((m) => m.id === motionId)) await setMotion(a, motionId);
}
async function setAvatar(a, av) {
  a.avatar = av; renderActors();
  try { await a.puppet.load(av.url); } catch (e) { toast(`Could not load ${av.name}: ${e.message}`); }
  if (a.motion) { a.puppet.play(a.motion, { loop: true }); a.puppet.blend = 0; a.puppet.speed = 0; }
}
async function setMotion(a, id) {
  try { a.motion = await getMotion(id); } catch (e) { return toast(`Motion failed: ${e.message}`); }
  a.puppet.play(a.motion, { loop: true }); a.puppet.blend = 0; a.puppet.speed = 0;
  renderActors(); renderProps(); renderLibrary();
}
function removeActor(a) {
  const i = actors.indexOf(a); if (i < 0) return;
  scene.remove(a.puppet.root); actors.splice(i, 1);
  select(actors[0] || null); renderActors();
}
function select(a) { selected = a; renderActors(); renderProps(); renderLibrary(); }

// ---------- UI ----------
function renderActors() {
  $('#actors').innerHTML = actors.map((a, i) => `<li data-id="${a.id}" class="${a === selected ? 'sel' : ''}">
    <span class="dot">${i + 1}</span><span>${esc(a.avatar?.name || '...')}<small>${esc(a.motion?.title || 'no motion')}</small></span></li>`).join('')
    || '<li class="muted">Add a character to start your scene.</li>';
}
function renderProps() {
  const a = selected; $('#props').hidden = !a; if (!a) return;
  $('#pAvatar').innerHTML = avatars.map((v, i) => `<option value="${i}" ${v === a.avatar ? 'selected' : ''}>${esc(v.name)} - ${esc(v.license)}</option>`).join('');
  $('#pMotion').textContent = a.motion?.title || 'Pick one from the library';
  $('#pX').value = a.puppet.root.position.x; $('#pZ').value = a.puppet.root.position.z;
  $('#pRot').value = Math.round(THREE.MathUtils.radToDeg(a.puppet.root.rotation.y));
  $('#pDelay').value = a.delay; $('#pInPlace').checked = a.puppet.inPlace;
}
function renderLibrary() {
  const q = $('#search').value.trim().toLowerCase();
  const cats = {};
  for (const m of motions) if (!q || m.title.toLowerCase().includes(q) || m.category.toLowerCase().includes(q)) (cats[m.category] ||= []).push(m);
  $('#library').innerHTML = Object.entries(cats).map(([c, ms]) => `<div class="cat">${esc(c)}</div><div class="chips">${
    ms.map((m) => `<button data-m="${esc(m.id)}" class="${selected?.motion?.id === m.id ? 'on' : ''}">${esc(m.title)}</button>`).join('')}</div>`).join('')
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
$('#pInPlace').onchange = (e) => selected && (selected.puppet.inPlace = e.target.checked);
$('#library').addEventListener('click', (e) => { const b = e.target.closest('button[data-m]'); if (!b) return; if (!selected) return toast('Add a character first'); setMotion(selected, b.dataset.m); });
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
    if (r.motion_id) { motions = await api('/api/motions'); renderLibrary(); if (selected) await setMotion(selected, r.motion_id); $('#genMsg').textContent = 'Done - applied to the selected character.'; }
    else $('#genMsg').textContent = `Queued (#${r.position}). Generated motions appear in the library when the GPU batch finishes.`;
  } catch (err) { $('#genMsg').textContent = err.message; }
};

// ---------- timeline ----------
const playBtn = $('#playBtn');
playBtn.onclick = () => { playing = !playing; playBtn.innerHTML = playing ? '&#10074;&#10074;' : '&#9654;'; };
$('#scrub').oninput = (e) => { T = +e.target.value * sceneLength(); playing = false; playBtn.innerHTML = '&#9654;'; };

function poseAt(t, dt = 0) {
  for (const a of actors) {
    const p = a.puppet; if (!p.vrm || !a.motion) { p.update(dt); continue; }
    const d = a.motion.duration_s, lt = Math.max(0, t - a.delay);
    p.t = $('#loopChk').checked ? lt % d : Math.min(lt, d - 1e-3);
    p.update(dt);
  }
}

// ---------- export GLB ----------
const HUMAN_BONES = ['hips', 'spine', 'chest', 'upperChest', 'neck', 'head', 'leftShoulder', 'leftUpperArm', 'leftLowerArm', 'leftHand',
  'rightShoulder', 'rightUpperArm', 'rightLowerArm', 'rightHand', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'leftToes', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot', 'rightToes'];
$('#exportBtn').onclick = async () => {
  if (!actors.some((a) => a.motion)) return toast('Give at least one character a motion first');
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
$('#recordBtn').onclick = () => {
  if (!actors.some((a) => a.motion)) return toast('Give at least one character a motion first');
  const stream = renderer.domElement.captureStream(30);
  const type = ['video/mp4;codecs=avc1', 'video/webm;codecs=vp9', 'video/webm'].find((t) => MediaRecorder.isTypeSupported(t));
  const rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 8e6 }), chunks = [];
  rec.ondataavailable = (e) => chunks.push(e.data);
  rec.onstop = () => { $('#rec').hidden = true; const ext = type.includes('mp4') ? 'mp4' : 'webm';
    Object.assign(document.createElement('a'), { href: URL.createObjectURL(new Blob(chunks, { type })), download: `motionmind_reel.${ext}` }).click(); toast('Reel saved'); };
  T = 0; playing = true; playBtn.innerHTML = '&#10074;&#10074;'; $('#rec').hidden = false; rec.start();
  setTimeout(() => rec.stop(), sceneLength() * 1000 + 200);
};

// ---------- loop ----------
const clock = new THREE.Clock();
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.05);
  if (playing) { T += dt; if (!$('#loopChk').checked && T > sceneLength()) T = sceneLength(); }
  poseAt(T, dt);
  const L = sceneLength(); $('#scrub').value = (T % L) / L; $('#time').textContent = `${(T % L).toFixed(1)}s`;
  controls.update(); renderer.render(scene, camera);
});

// ---------- boot ----------
(async () => {
  try { [avatars, motions] = await Promise.all([api('/api/avatars'), api('/api/motions')]); }
  catch (e) { return toast(`Server not reachable: ${e.message}`, 8000); }
  renderLibrary();
  if (avatars.length) await addActor(0, 'hip_hop_groove');
})();
