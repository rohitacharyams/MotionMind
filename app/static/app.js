import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

const $ = (id) => document.getElementById(id);
const api = async (path, opts) => {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
};

// ---------------- 3D stage ----------------
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
$('stage').appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x151a24);
scene.fog = new THREE.Fog(0x151a24, 8, 22);
const camera = new THREE.PerspectiveCamera(35, innerWidth / innerHeight, 0.1, 100);
camera.position.set(0.5, 1.15, 4.6);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.75, 0);
controls.enableDamping = true;
controls.minDistance = 1.5; controls.maxDistance = 9;
controls.maxPolarAngle = Math.PI * 0.52;

scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x2a2018, 1.1));
const key = new THREE.DirectionalLight(0xfff1e0, 2.2);
key.position.set(-2, 4, 3); key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3 });
scene.add(key);
const rim = new THREE.DirectionalLight(0x8fb4ff, 1.4); rim.position.set(2, 3, -3); scene.add(rim);

// studio floor + back wall + neon strip
const floor = new THREE.Mesh(new THREE.CircleGeometry(12, 64),
  new THREE.MeshStandardMaterial({ color: 0x1b2030, roughness: 0.55, metalness: 0.1 }));
floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
const mat = new THREE.Mesh(new THREE.PlaneGeometry(1.4, 2.2),
  new THREE.MeshStandardMaterial({ color: 0x2a3550, roughness: 0.9 }));
mat.rotation.x = -Math.PI / 2; mat.position.y = 0.002; mat.receiveShadow = true; scene.add(mat);
const wall = new THREE.Mesh(new THREE.PlaneGeometry(30, 10),
  new THREE.MeshStandardMaterial({ color: 0x232838, roughness: 0.95 }));
wall.position.set(0, 5, -4); scene.add(wall);
const neon = new THREE.Mesh(new THREE.BoxGeometry(6, 0.04, 0.04), new THREE.MeshBasicMaterial({ color: 0xff4f8b }));
neon.position.set(0, 2.4, -3.95); scene.add(neon);

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

// ---------------- avatar ----------------
const PARENT = {
  hips: null, spine: 'hips', chest: 'spine', upperChest: 'chest', neck: 'upperChest', head: 'neck',
  leftUpperLeg: 'hips', leftLowerLeg: 'leftUpperLeg', leftFoot: 'leftLowerLeg', leftToes: 'leftFoot',
  rightUpperLeg: 'hips', rightLowerLeg: 'rightUpperLeg', rightFoot: 'rightLowerLeg', rightToes: 'rightFoot',
};
for (const s of ['left', 'right']) {
  Object.assign(PARENT, {
    [`${s}Shoulder`]: 'upperChest', [`${s}UpperArm`]: `${s}Shoulder`, [`${s}LowerArm`]: `${s}UpperArm`,
    [`${s}Hand`]: `${s}LowerArm`, [`${s}ThumbMetacarpal`]: `${s}Hand`,
    [`${s}ThumbProximal`]: `${s}ThumbMetacarpal`, [`${s}ThumbDistal`]: `${s}ThumbProximal`,
  });
  for (const f of ['Index', 'Middle', 'Ring', 'Little']) {
    Object.assign(PARENT, { [`${s}${f}Proximal`]: `${s}Hand`, [`${s}${f}Intermediate`]: `${s}${f}Proximal`,
      [`${s}${f}Distal`]: `${s}${f}Intermediate` });
  }
}
const ORDER = Object.keys(PARENT);   // parents always listed before children

const loader = new GLTFLoader();
loader.register((p) => new VRMLoaderPlugin(p));
let vrm = null, isVrm0 = false, avatarHipsY = 1, hipsRest = new THREE.Vector3();
let avatarId = localStorage.getItem('mm.avatar');

async function loadAvatar(a) {
  setStatus(`Loading ${a.name}...`);
  const gltf = await loader.loadAsync(a.url);
  const next = gltf.userData.vrm;
  VRMUtils.removeUnnecessaryVertices(gltf.scene);
  VRMUtils.combineSkeletons?.(gltf.scene);
  isVrm0 = next.meta?.metaVersion === '0';
  VRMUtils.rotateVRM0(next);
  next.scene.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.frustumCulled = false; } });
  if (vrm) { scene.remove(vrm.scene); VRMUtils.deepDispose(vrm.scene); }
  vrm = next; scene.add(vrm.scene);
  const h = vrm.humanoid.getNormalizedBoneNode('hips');
  hipsRest.copy(h.position);
  vrm.scene.updateMatrixWorld(true);
  avatarHipsY = h.getWorldPosition(new THREE.Vector3()).y;
  avatarId = a.id; localStorage.setItem('mm.avatar', a.id);
  document.querySelectorAll('#avatars button').forEach((b) => b.classList.toggle('on', b.dataset.id === a.id));
  setStatus(`${a.name} is ready`, 1500);
}

// ---------------- motion playback ----------------
let motion = null, t = 0, speed = 1, playing = true, mirror = false, loop = null;
let playlist = [], blend = 0, prevPose = {}, prevHips = null;
let groundOff = 0, jumpCut = true;
const CONTACT_Y = 0.035;   // joint centres sit ~3-4 cm above the surface they touch
const tmpV = new THREE.Vector3();
function snapshotPose() {
  prevPose = {}; prevHips = null;
  if (!vrm) return;
  for (const b of ORDER) { const n = vrm.humanoid.getNormalizedBoneNode(b); if (n) prevPose[b] = n.quaternion.clone(); }
  prevHips = vrm.humanoid.getNormalizedBoneNode('hips').position.clone();
  blend = 1;
}
const qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), tmp = new THREE.Quaternion();

function frameGlobal(bone, f0, f1, a) {
  const g = motion.vrm.global[bone];
  if (!g) return null;
  qa.fromArray(g[f0]); qb.fromArray(g[f1]);
  const q = new THREE.Quaternion().slerpQuaternions(qa, qb, a);
  if (isVrm0) { q.x = -q.x; q.z = -q.z; }
  if (mirror) { q.y = -q.y; q.z = -q.z; }
  return q;
}
const mirrorName = (b) => b.startsWith('left') ? 'right' + b.slice(4) : b.startsWith('right') ? 'left' + b.slice(5) : b;

function applyPose(time) {
  if (!vrm || !motion) return;
  const v = motion.vrm, n = v.frames, fps = v.fps;
  const ft = Math.min(time * fps, n - 1), f0 = Math.floor(ft), f1 = Math.min(f0 + 1, n - 1), a = ft - f0;
  const eff = {};   // effective world-delta per avatar bone
  for (const bone of ORDER) {
    const node = vrm.humanoid.getNormalizedBoneNode(bone);
    let p = PARENT[bone];
    while (p && !vrm.humanoid.getNormalizedBoneNode(p)) p = PARENT[p];
    const parentG = p ? eff[p] : new THREE.Quaternion();
    const src = mirror ? mirrorName(bone) : bone;
    const g = frameGlobal(src, f0, f1, a);
    eff[bone] = g || parentG.clone();
    if (node) {
      node.quaternion.copy(tmp.copy(parentG).invert().multiply(eff[bone]));
      if (blend > 0 && prevPose[bone]) node.quaternion.slerp(prevPose[bone], blend);   // smooth hand-off between moves
    }
  }
  const h0 = v.hips[f0], h1 = v.hips[f1];
  const s = avatarHipsY / v.hips_rest_height;
  let x = (h0[0] + (h1[0] - h0[0]) * a) * s, z = (h0[2] + (h1[2] - h0[2]) * a) * s;
  const y = (h0[1] + (h1[1] - h0[1]) * a) * s;
  if (isVrm0) { x = -x; z = -z; }
  if (mirror) x = -x;
  const hips = vrm.humanoid.getNormalizedBoneNode('hips');
  hips.position.set(hipsRest.x + x, hipsRest.y + (y - avatarHipsY), hipsRest.z + z);
  if (blend > 0 && prevHips) hips.position.lerp(prevHips, blend);
  // ground contact: avatar proportions differ from the source body, so on frames where the source
  // touches the floor, put the lowest hand/foot/knee exactly on it; otherwise (jumps) only prevent sinking.
  vrm.scene.updateMatrixWorld(true);
  let low = Infinity;
  for (const b of ['leftHand', 'rightHand', 'leftFoot', 'rightFoot', 'leftToes', 'rightToes', 'leftLowerLeg', 'rightLowerLeg', 'head']) {
    const n = vrm.humanoid.getNormalizedBoneNode(b);
    if (n) low = Math.min(low, n.getWorldPosition(tmpV).y);
  }
  const grounded = v.ground ? v.ground[f0] : 1;
  const want = grounded ? CONTACT_Y - low : Math.max(0, CONTACT_Y - low);
  groundOff += (want - groundOff) * (blend > 0 || jumpCut ? 1 : 0.35);
  jumpCut = false;
  hips.position.y += groundOff;
  const step = motion.steps.findIndex((s) => time >= s.start_s && time < s.end_s);
  document.querySelectorAll('#steps li').forEach((li, i) => li.classList.toggle('active', i === step));
}

async function selectMotion(id, autoplay = true, keepPlaylist = false) {
  setStatus('Loading move...');
  if (!keepPlaylist) playlist = [];
  const next = await api(`/api/motion/${encodeURIComponent(id)}`);
  if (motion) snapshotPose();
  motion = next;
  t = 0; loop = null; playing = autoplay;
  $('playBtn').textContent = playing ? 'Pause' : 'Play';
  document.querySelectorAll('#motions button').forEach((b) => b.classList.toggle('on', b.dataset.id === id));
  const ol = $('steps'); ol.innerHTML = '';
  motion.steps.forEach((s, i) => {
    const li = document.createElement('li');
    li.append(document.createTextNode(s.text + ' '));
    const sm = document.createElement('small'); sm.textContent = `${s.start_s}-${s.end_s}s`; li.append(sm);
    li.onclick = () => drillStep(i + 1);
    ol.append(li);
  });
  $('feedback').hidden = true;
  setStatus(`${motion.title} - ${motion.source}` + (motion.physics?.balanced_pct != null && motion.physics.balanced_pct < 80
    ? ` - physics check: off-balance in ${Math.round(100 - motion.physics.balanced_pct)}% of still frames` : ''), 3500);
}

function drillStep(i) {
  if (!motion) return;
  if (i === 'next') i = (loop ? motion.steps.indexOf(loop) + 2 : 1);
  const s = motion.steps[Math.max(0, Math.min(motion.steps.length - 1, i - 1))];
  loop = s; t = s.start_s; playing = true; $('playBtn').textContent = 'Pause';
  say(`Step ${s.index}: ${s.text}`, false);
}

const clock = new THREE.Clock();
// ---------------- alive layer: blink, eye contact, breathing, talking mouth ----------------
let blinkIn = 2 + Math.random() * 3, blinkT = -1, life = 0, talking = false;
function alive(dt) {
  life += dt;
  const em = vrm.expressionManager;
  blinkIn -= dt;
  if (blinkIn <= 0) { blinkT = 0; blinkIn = 2 + Math.random() * 4; }
  if (blinkT >= 0) { blinkT += dt; em?.setValue('blink', Math.sin(Math.min(blinkT / 0.15, 1) * Math.PI)); if (blinkT > 0.15) blinkT = -1; }
  em?.setValue('aa', talking ? 0.25 + 0.45 * Math.abs(Math.sin(life * 13) * Math.sin(life * 7.3)) : 0);
  if (vrm.lookAt) vrm.lookAt.target = camera;
  if (!playing) {   // breathing + weight shift so a paused coach never looks frozen
    const chest = vrm.humanoid.getNormalizedBoneNode('chest') || vrm.humanoid.getNormalizedBoneNode('spine');
    chest?.rotateX(Math.sin(life * 1.6) * 0.012);
    const hips = vrm.humanoid.getNormalizedBoneNode('hips');
    if (hips) hips.position.x += Math.sin(life * 0.5) * 0.01;
  }
}
function follow(k) {
  if (!vrm) return;
  vrm.scene.updateMatrixWorld(true);
  const hp = vrm.humanoid.getNormalizedBoneNode('hips').getWorldPosition(new THREE.Vector3());
  const dx = (hp.x - controls.target.x) * k, dz = (hp.z - controls.target.z) * k;
  controls.target.x += dx; controls.target.z += dz; camera.position.x += dx; camera.position.z += dz;
}
function frame(dt) {
  if (motion && playing) {
    t += dt * speed;
    const end = loop ? loop.end_s : motion.duration_s, start = loop ? loop.start_s : 0;
    if (!loop && t >= end && playlist.length) { const nx = playlist.shift(); t = end; playing = false; selectMotion(nx, true, true); }
    else if (t >= end) t = start + ((t - start) % Math.max(end - start, 0.1));
  }
  blend = Math.max(0, blend - dt / 0.4);
  applyPose(t);
  if (vrm) alive(dt);
  if (vrm) {
    vrm.update(dt);
    // follow travelling moves (walk, cartwheel, moonwalk): keep the avatar centred
    follow(Math.min(1, dt * 4));
  }
  controls.update();
  renderer.render(scene, camera);
}
renderer.setAnimationLoop(() => frame(clock.getDelta()));

// ---------------- UI ----------------
let statusTimer;
function setStatus(text, hideAfter) {
  const el = $('status'); el.textContent = text; el.style.display = 'block';
  clearTimeout(statusTimer);
  if (hideAfter) statusTimer = setTimeout(() => (el.style.display = 'none'), hideAfter);
}

$('playBtn').onclick = () => { playing = !playing; $('playBtn').textContent = playing ? 'Pause' : 'Play'; };
const SPEEDS = [1, 0.5, 0.25, 1.5];
$('speedBtn').onclick = () => setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]);
function setSpeed(v) { speed = v; $('speedBtn').textContent = `${v}x`; }
$('mirrorBtn').onclick = () => { mirror = !mirror; $('mirrorBtn').classList.toggle('on', mirror); };

async function refreshMotions(selectId) {
  const list = await api('/api/motions');
  const row = $('motions'); row.innerHTML = '';
  const cats = [...new Set(list.map((m) => m.category || 'Other'))];
  const sel = document.createElement('select'); sel.id = 'catSel';
  for (const c of ['All', ...cats]) { const o = document.createElement('option'); o.textContent = c; sel.append(o); }
  const btns = document.createElement('div'); btns.className = 'motionBtns';
  const draw = () => {
    btns.innerHTML = '';
    for (const m of list.filter((m) => sel.value === 'All' || m.category === sel.value)) {
      const b = document.createElement('button');
      b.textContent = m.title; b.dataset.id = m.id; b.onclick = () => selectMotion(m.id);
      b.classList.toggle('on', m.id === motion?.id);
      btns.append(b);
    }
  };
  sel.onchange = draw; draw();
  row.append(sel, btns);
  if (selectId) await selectMotion(selectId);
  return list;
}

// upload: teach the coach a new move, or check my form against the current move
$('uploadInput').onchange = async (e) => {
  const file = e.target.files[0]; e.target.value = '';
  if (!file) return;
  const mode = document.querySelector('input[name=umode]:checked').value;
  const fd = new FormData(); fd.append('file', file);
  try {
    if (mode === 'learn') {
      setStatus('Learning the move from your video... (this can take a minute)');
      fd.append('title', file.name.replace(/\.[^.]+$/, '').slice(0, 40));
      const m = await api('/api/upload', { method: 'POST', body: fd });
      await refreshMotions(m.id);
      say(`I learned it. It has ${m.steps.length} steps. Say "step 1" to drill the first one.`);
    } else {
      if (!motion) throw new Error('Pick a move first');
      setStatus('Checking your form...');
      fd.append('motion_id', motion.id);
      showFeedback(await api('/api/compare_video', { method: 'POST', body: fd }));
    }
  } catch (err) { setStatus(`Upload failed: ${err.message}`, 5000); }
};

let lastFeedback = null;
function showFeedback(fb) {
  lastFeedback = fb;
  const el = $('feedback'); el.hidden = false; el.innerHTML = '';
  const sc = document.createElement('div'); sc.className = 'score'; sc.textContent = `${fb.score} / 100`;
  const ul = document.createElement('ul');
  for (const tip of fb.tips) { const li = document.createElement('li'); li.textContent = tip; ul.append(li); }
  el.append(sc, ul);
  setStatus('Feedback ready', 1500);
  say(`Score ${fb.score}. ${fb.tips.slice(0, 2).join('. ')}`);
}

// ---------------- camera practice (MediaPipe in the browser) ----------------
let landmarker = null;
async function getLandmarker() {
  if (landmarker) return landmarker;
  setStatus('Loading body tracker...');
  const vision = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
  const files = await vision.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
  landmarker = await vision.PoseLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task', delegate: 'GPU' },
    runningMode: 'VIDEO', numPoses: 1,
  });
  return landmarker;
}

async function practice() {
  if (!motion) return say('Pick a move first.');
  const cam = $('cam'), ov = $('camOverlay');
  try {
    const lm = await getLandmarker();
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 640, height: 480 }, audio: false });
    cam.srcObject = stream; await cam.play();
    cam.style.display = ov.style.display = 'block';
    ov.width = cam.videoWidth; ov.height = cam.videoHeight;
    const ctx = ov.getContext('2d');
    for (const n of ['3', '2', '1', 'Go!']) { $('countdown').textContent = n; say(n, false); await new Promise((r) => setTimeout(r, 900)); }
    $('countdown').textContent = '';
    t = 0; loop = null; playing = true;
    const frames = [], dur = (motion.duration_s / speed + 1.5) * 1000, t0 = performance.now();
    await new Promise((resolve) => {
      const tick = () => {
        const now = performance.now();
        const res = lm.detectForVideo(cam, now);
        ctx.clearRect(0, 0, ov.width, ov.height);
        if (res.worldLandmarks?.[0]) {
          frames.push(res.worldLandmarks[0].map((p) => [p.x, p.y, p.z]));
          ctx.fillStyle = '#6fe3a1';
          for (const p of res.landmarks[0]) { ctx.beginPath(); ctx.arc(p.x * ov.width, p.y * ov.height, 4, 0, 7); ctx.fill(); }
        }
        if (now - t0 < dur) requestAnimationFrame(tick); else resolve();
      };
      tick();
    });
    stream.getTracks().forEach((tr) => tr.stop());
    cam.style.display = ov.style.display = 'none';
    if (frames.length < 10) throw new Error('I could not see your whole body - step back and try again');
    const fps = frames.length / ((performance.now() - t0) / 1000);
    setStatus('Scoring...');
    showFeedback(await api('/api/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ motion_id: motion.id, fps: fps * speed, landmarks: frames }) }));
  } catch (err) {
    cam.style.display = ov.style.display = 'none';
    setStatus(err.message, 5000); say(err.message);
  }
}
$('practiceBtn').onclick = practice;

// ---------------- chat + voice ----------------
const history = [];
function addMsg(text, who) {
  const d = document.createElement('div'); d.className = `msg ${who}`; d.textContent = text;
  $('log').append(d); $('log').scrollTop = 1e9;
}
function say(text, log = true) {
  if (log) addMsg(text, 'bot');
  if ($('speakToggle').checked && 'speechSynthesis' in window) {
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text); u.rate = 1.03;
    u.onstart = () => (talking = true); u.onend = u.onerror = () => (talking = false);
    speechSynthesis.speak(u);
  }
}
async function runActions(actions) {
  for (const a of actions) {
    if (a.type === 'select') await selectMotion(a.motion_id);
    else if (a.type === 'sequence' && a.ids?.length) { await selectMotion(a.ids[0]); playlist = a.ids.slice(1); }
    else if (a.type === 'play') { playing = true; loop = null; $('playBtn').textContent = 'Pause'; }
    else if (a.type === 'pause') { playing = false; $('playBtn').textContent = 'Play'; }
    else if (a.type === 'speed') setSpeed(Math.max(0.25, Math.min(1.5, Number(a.value) || 1)));
    else if (a.type === 'mirror') $('mirrorBtn').click();
    else if (a.type === 'step') drillStep(a.index);
    else if (a.type === 'practice') setTimeout(practice, 1200);
    else if (a.type === 'generate' && a.prompt && health.live_gpu) {
      setStatus('Generating a brand-new move on the GPU...');
      try {
        const r = await api('/api/generate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt: a.prompt }) });
        if (r.motion_id) { await refreshMotions(r.motion_id); say('Here it is - freshly generated.'); }
      } catch (err) { setStatus(err.message, 5000); }
    }
  }
}
async function send(text) {
  text = text.trim(); if (!text) return;
  addMsg(text, 'me'); history.push({ role: 'user', content: text });
  try {
    const r = await api('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, motion_id: motion?.id, last_feedback: lastFeedback, history: history.slice(-8) }) });
    history.push({ role: 'assistant', content: r.reply });
    say(r.reply); await runActions(r.actions || []);
  } catch (err) { addMsg(`Error: ${err.message}`, 'bot'); }
}
$('chatForm').onsubmit = (e) => { e.preventDefault(); send($('chatInput').value); $('chatInput').value = ''; };
$('chatFab').onclick = () => { $('chat').classList.remove('collapsed'); $('chatFab').style.display = 'none'; $('chatInput').focus(); };
$('chatClose').onclick = () => { $('chat').classList.add('collapsed'); $('chatFab').style.display = ''; };

const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!SR) $('micBtn').title = 'Voice input is not supported in this browser';
$('micBtn').onclick = () => {
  if (!SR) return say('Voice input is not supported in this browser - type instead.');
  const rec = new SR(); rec.lang = navigator.language || 'en-US'; rec.interimResults = false;
  $('micBtn').classList.add('listening');
  rec.onresult = (e) => send(e.results[0][0].transcript);
  rec.onend = () => $('micBtn').classList.remove('listening');
  rec.start();
};

// ---------------- boot ----------------
window.mm = { tick: (s, n = 1) => { for (let i = 0; i < n; i++) frame(s); }, seek: (s) => { t = s; playing = false; blend = 0; jumpCut = true; applyPose(t); follow(1); }, play: () => { playing = true; },
  lowest: () => { vrm.scene.updateMatrixWorld(true); let l = Infinity;
    vrm.scene.traverse((o) => { if (o.isBone) l = Math.min(l, o.getWorldPosition(tmpV).y); }); return l; },
  lowestOf: (names) => { vrm.scene.updateMatrixWorld(true); let r = { y: Infinity, b: '' };
    for (const b of names) { const n = vrm.humanoid.getNormalizedBoneNode(b); if (n) { const y = n.getWorldPosition(tmpV).y; if (y < r.y) r = { y, b }; } } return r; },
  select: (id) => selectMotion(id), state: () => ({ t, speed, mirror, motion: motion?.id, avatar: avatarId, playlist: [...playlist] }) };
let health = {};
(async () => {
  health = await api('/api/health').catch(() => ({}));
  try {
    const avs = await api('/api/avatars');
    const row = $('avatars');
    for (const a of avs) {
      const b = document.createElement('button'); b.textContent = a.name; b.dataset.id = a.id; b.title = a.license;
      b.onclick = () => loadAvatar(a).catch((e) => setStatus(`Avatar failed: ${e.message}`, 5000));
      row.append(b);
    }
    const list = await refreshMotions();
    await loadAvatar(avs.find((a) => a.id === avatarId) || avs[0]);
    if (list.length) await selectMotion(list[0].id);
    addMsg('Hi! I can teach you any move. Pick one below, upload a video, or tell me what you want to learn.', 'bot');
  } catch (err) { setStatus(`Startup failed: ${err.message}`); }
})();
