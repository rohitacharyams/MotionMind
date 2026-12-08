import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Puppet } from './avatar.js';

const LABEL = {
  joint_limit_violations: 'Joint limits', max_joint_speed_ratio: 'Joint speed',
  max_floor_penetration_cm: 'Floor penetration', max_self_penetration_cm: 'Self-collision',
  max_foot_slide_cm_per_s: 'Foot sliding', min_zmp_support_ratio: 'Balance (ZMP)',
};
const UNIT = { max_floor_penetration_cm: 'cm', max_self_penetration_cm: 'cm', max_foot_slide_cm_per_s: 'cm/s' };
const HB = [[0,1],[0,2],[0,3],[1,4],[2,5],[3,6],[4,7],[5,8],[6,9],[7,10],[8,11],[9,12],[9,13],[9,14],[12,15],[13,16],[14,17],[16,18],[17,19],[18,20],[19,21]];
const FLAGTXT = { 1: 'foot sliding', 2: 'body through floor', 4: 'self-collision' };
const BLAME = {
  source: 'the input motion itself fails its own balance or foot-contact check. Fix or recapture the source clip.',
  retarget: 'the input motion is fine; the failure comes from mapping it onto this robot. Adjust retargeting or drop the clip.',
};

const host = document.getElementById('viewer');
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.6;
const cam = new THREE.PerspectiveCamera(32, 1, 0.05, 100);
cam.position.set(0.4, 1.35, 4.4);
const ctl = new OrbitControls(cam, renderer.domElement);
ctl.target.set(0, 0.8, 0); ctl.enableDamping = true; ctl.enableZoom = false; ctl.autoRotate = true; ctl.autoRotateSpeed = 0.5;
scene.add(new THREE.HemisphereLight(0xcfdcff, 0x14141c, 1.3));
const key = new THREE.DirectionalLight(0xffffff, 2.4); key.position.set(2.5, 5, 3); key.castShadow = true;
key.shadow.mapSize.set(1024, 1024); Object.assign(key.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3 }); scene.add(key);
const rim = new THREE.DirectionalLight(0x9db4ff, 1.2); rim.position.set(-3, 2, -3); scene.add(rim);
const floor = new THREE.Mesh(new THREE.CircleGeometry(4, 64), new THREE.ShadowMaterial({ opacity: 0.35 }));
floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
const grid = new THREE.GridHelper(8, 32, 0x3a3f55, 0x1c1f29); grid.position.y = 0.001; scene.add(grid);

// ---- robot: real Unitree G1 meshes, posed with MuJoCo body transforms ----
// MuJoCo (x fwd, y left, z up) -> three, facing the camera: (y + lane, z, x)
const LANE = 0.6;
const yawG = new THREE.Group(); yawG.rotation.y = -Math.PI / 2; yawG.position.x = LANE; scene.add(yawG);
const zup = new THREE.Group(); zup.rotation.x = -Math.PI / 2; yawG.add(zup);
const mk = (o) => new THREE.MeshStandardMaterial({ side: THREE.DoubleSide, ...o });
const robotMat = mk({ color: 0xe4e6ee, roughness: 0.35, metalness: 0.15 });
const darkMat = mk({ color: 0x3a3f4b, roughness: 0.45, metalness: 0.2 });
const badMat = mk({ color: 0xff4d5e, roughness: 0.4, metalness: 0.3, emissive: 0x5a0010 });
let bodyNodes = [], robotMeshes = [];
async function buildRobot() {
  const [gltf, geoms] = await Promise.all([new GLTFLoader().loadAsync('qa-demo/g1.glb'), (await fetch('qa-demo/g1_geoms.json')).json()]);
  const lib = {}; gltf.scene.traverse(o => { if (o.isMesh) { if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals(); lib[o.name] = o.geometry; } });
  const nb = Math.max(...geoms.map(g => g.body)) + 1;
  bodyNodes = Array.from({ length: nb }, () => { const g = new THREE.Group(); zup.add(g); return g; });
  for (const g of geoms) {
    const geo = lib[g.mesh]; if (!geo) continue;
    const dark = g.rgba[0] < 0.3;
    const mesh = new THREE.Mesh(geo, dark ? darkMat : robotMat);
    mesh.position.fromArray(g.pos);
    mesh.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    mesh.castShadow = true; mesh.userData.dark = dark;
    bodyNodes[g.body].add(mesh); robotMeshes.push(mesh);
  }
}

// ---- human: VRM character playing the same clip, or the exact skeleton the checker saw ----
const puppet = new Puppet(scene);
puppet.inPlace = true;   // the VRM's root is moved along the checker's human pelvis path below
const skel = new THREE.Group(); scene.add(skel); skel.visible = false;
const skMat = new THREE.MeshStandardMaterial({ color: 0x7c9cff, roughness: 0.4 });
const skBones = HB.map(() => { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 1, 8), skMat); skel.add(m); return m; });
const upv = new THREE.Vector3(0, 1, 0);
let motion = null, D = null, t0 = performance.now(), mode = 'character';
const ui = {
  chips: document.getElementById('chips'), verdict: document.getElementById('verdict'), blame: document.getElementById('blame'),
  metrics: document.getElementById('metrics'), bar: document.getElementById('timeline'),
  head: document.getElementById('playhead'), alert: document.getElementById('alert'), load: document.getElementById('loading'),
};

async function load(clip) {
  ui.load.classList.add('show');
  const [d, mot] = await Promise.all([fetch(`qa-demo/${clip}.json`).then(r => r.json()),
    fetch(`api/motion/${clip}.json`).then(r => r.ok ? r.json() : null).catch(() => null)]);
  D = d; motion = mot;
  if (motion) puppet.play(motion, { loop: true, snap: true });
  t0 = performance.now();
  [...ui.chips.children].forEach(c => c.classList.toggle('on', c.dataset.clip === clip));
  ui.verdict.className = 'verdict ' + (D.passed ? 'ok' : 'bad');
  ui.verdict.textContent = D.passed ? 'PASS: safe to train on' : `FAIL: ${D.failed.length} check${D.failed.length > 1 ? 's' : ''} failed`;
  ui.blame.innerHTML = D.passed ? '' : `<b>Root cause: ${D.blame === 'source' ? 'input motion' : 'retargeting'}</b>: ${BLAME[D.blame] || ''}`;
  // root-cause label hidden: the human-side balance estimate is not yet validated on real mocap
  ui.blame.style.display = 'none';
  ui.metrics.innerHTML = Object.keys(LABEL).map(k => {
    const val = D.metrics[k], lim = D.limits[k], bad = D.failed.includes(k), isMin = k.startsWith('min_');
    const frac = isMin ? Math.min(1, val) : Math.min(1, lim ? val / (lim * 2) : (val > 0 ? 1 : 0));
    const shown = k === 'min_zmp_support_ratio' ? `${Math.round(val * 100)}% of frames` :
      k === 'max_joint_speed_ratio' ? `${Math.round(val * 100)}% of limit` :
      k === 'joint_limit_violations' ? `${val} violations` : `${val} ${UNIT[k] || ''}`;
    const limTxt = isMin ? `needs ≥ ${Math.round(lim * 100)}%` : k === 'joint_limit_violations' ? 'needs 0' :
      k === 'max_joint_speed_ratio' ? 'needs ≤ 100%' : `limit ${lim} ${UNIT[k] || ''}`;
    return `<div class="m ${bad ? 'bad' : 'ok'}"><div class="mh"><span>${LABEL[k]}</span><b>${shown}</b></div>
      <div class="track"><i style="width:${(frac * 100).toFixed(0)}%"></i>${isMin ? '' : '<s></s>'}</div><small>${limTxt}</small></div>`;
  }).join('');
  const n = D.flags.length;
  ui.bar.querySelectorAll('.mark').forEach(e => e.remove());
  D.flags.forEach((f, i) => { if (f) { const e = document.createElement('div'); e.className = 'mark'; e.style.left = `${(i / n) * 100}%`; e.style.width = `${100 / n + 0.2}%`; ui.bar.appendChild(e); } });
  ui.load.classList.remove('show');
}

function frame() {
  requestAnimationFrame(frame);
  const W = host.clientWidth, H = host.clientHeight;
  if (renderer.domElement.width !== Math.floor(W * renderer.getPixelRatio())) {
    renderer.setSize(W, H); cam.aspect = W / H; cam.position.setLength(W < 600 ? 6.2 : 4.6); cam.updateProjectionMatrix();
  }
  ctl.update();
  if (D && bodyNodes.length) {
    const n = D.flags.length, t = Math.floor(((performance.now() - t0) / 1000) * D.fps) % n;
    const P = D.robot_pos[t], Qt = D.robot_quat[t], r0 = D.robot_pos[0][0];
    for (let i = 0; i < bodyNodes.length && i < P.length; i++) {
      bodyNodes[i].position.set(P[i][0] - r0[0], P[i][1] - r0[1], P[i][2]);
      bodyNodes[i].quaternion.set(Qt[i][1], Qt[i][2], Qt[i][3], Qt[i][0]);
    }
    // both actors really travel; the camera follows them
    const h = D.human[t], h0 = D.human[0][0];
    const hp = new THREE.Vector3(h[0][1] - h0[1] - LANE, 0, h[0][0] - h0[0]);
    const rp = new THREE.Vector3(P[0][1] - r0[1] + LANE, 0, P[0][0] - r0[0]);
    const mid = hp.clone().add(rp).multiplyScalar(0.5); mid.y = 0.8;
    const dv = mid.clone().sub(ctl.target);
    ctl.target.add(dv); cam.position.add(dv);
    grid.position.set(Math.round(mid.x / 0.25) * 0.25, 0.001, Math.round(mid.z / 0.25) * 0.25);
    floor.position.set(mid.x, 0, mid.z);
    puppet.root.position.set(hp.x, 0, hp.z);
    const f = D.flags[t];
    for (const m of robotMeshes) m.material = f ? badMat : (m.userData.dark ? darkMat : robotMat);
    if (motion && puppet.vrm) { puppet.t = t / D.fps; puppet.blend = 0; puppet.update(1 / 60); puppet.vrm.scene.visible = mode === 'character'; }
    skel.visible = mode === 'skeleton' || !motion || !puppet.vrm;
    if (skel.visible) {
      const pts = h.map(p => new THREE.Vector3(p[1] - h0[1] - LANE, p[2], p[0] - h0[0]));
      HB.forEach(([a, b], i) => { const m = skBones[i], dv = new THREE.Vector3().subVectors(pts[b], pts[a]), L = dv.length();
        m.position.copy(pts[a]).addScaledVector(dv, 0.5); m.scale.set(1, L, 1); m.quaternion.setFromUnitVectors(upv, dv.normalize()); });
    }
    ui.head.style.left = `${(t / n) * 100}%`;
    ui.alert.textContent = f ? Object.entries(FLAGTXT).filter(([b]) => f & b).map(([, s]) => s).join(' + ') : '';
    ui.alert.classList.toggle('show', !!f);
  }
  renderer.render(scene, cam);
}

const idx = await fetch('qa-demo/index.json').then(r => r.json());
ui.chips.innerHTML = idx.map(c => `<button data-clip="${c.clip}"><span class="dot ${c.passed ? 'ok' : 'bad'}"></span>${c.clip.replace('_', ' ')}</button>`).join('');
ui.chips.addEventListener('click', e => { const b = e.target.closest('button'); if (b) load(b.dataset.clip); });
ui.bar.addEventListener('click', e => {
  if (!D) return; const r = ui.bar.getBoundingClientRect();
  t0 = performance.now() - (((e.clientX - r.left) / r.width) * D.flags.length / D.fps) * 1000;
});
document.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', () => {
  mode = b.dataset.mode; document.querySelectorAll('[data-mode]').forEach(x => x.classList.toggle('on', x === b));
}));
host.addEventListener('pointerdown', () => { ctl.autoRotate = false; });
const avatars = await fetch('api/avatars.json').then(r => r.json()).catch(() => []);
await buildRobot();
await load(idx.find(c => !c.passed)?.clip || idx[0].clip);
frame();
const av = avatars[1] || avatars[0];
if (av) puppet.load(av.url.replace(/^\//, '')).then(() => motion && puppet.play(motion, { loop: true, snap: true })).catch(() => null);

window.MMH = { puppet, get D() { return D; }, get motion() { return motion; } };
