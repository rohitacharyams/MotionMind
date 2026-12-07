import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const LABEL = {
  joint_limit_violations: 'Joint limits', max_joint_speed_ratio: 'Joint speed',
  max_floor_penetration_cm: 'Floor penetration', max_self_penetration_cm: 'Self-collision',
  max_foot_slide_cm_per_s: 'Foot sliding', min_zmp_support_ratio: 'Balance (ZMP)',
};
const UNIT = { max_floor_penetration_cm: 'cm', max_self_penetration_cm: 'cm', max_foot_slide_cm_per_s: 'cm/s' };
const HB = [[0,1],[0,2],[0,3],[1,4],[2,5],[3,6],[4,7],[5,8],[6,9],[7,10],[8,11],[9,12],[9,13],[9,14],[12,15],[13,16],[14,17],[16,18],[17,19],[18,20],[19,21]];
const FLAGTXT = { 1: 'foot sliding', 2: 'foot through floor', 4: 'self-collision' };

const host = document.getElementById('viewer');
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(35, 1, 0.05, 100);
cam.position.set(0, 1.5, 4.6);
const ctl = new OrbitControls(cam, renderer.domElement);
ctl.target.set(0, 0.75, 0); ctl.enableDamping = true; ctl.enableZoom = false; ctl.autoRotate = true; ctl.autoRotateSpeed = 0.6;
scene.add(new THREE.HemisphereLight(0xbfd4ff, 0x1a1a24, 1.4));
const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(2, 4, 3); scene.add(key);
const grid = new THREE.GridHelper(8, 32, 0x3a3f55, 0x22252f); scene.add(grid);

const v = (p, ox) => new THREE.Vector3(p[0] + ox, p[2], -p[1]);   // MuJoCo Z-up -> three Y-up

function rig(color, nb, njoint, radius) {
  const g = new THREE.Group(); scene.add(g);
  const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.25 });
  const bones = Array.from({ length: nb }, () => {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, 1, 10), mat); g.add(m); return m;
  });
  const joints = Array.from({ length: njoint }, () => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(radius * 1.35, 12, 10), mat); g.add(m); return m;
  });
  return { g, mat, bones, joints, base: new THREE.Color(color) };
}
const up = new THREE.Vector3(0, 1, 0);
function pose(r, pts, pairs) {
  pts.forEach((p, i) => r.joints[i] && r.joints[i].position.copy(p));
  pairs.forEach(([a, b], i) => {
    const m = r.bones[i], d = new THREE.Vector3().subVectors(pts[b], pts[a]);
    const L = d.length(); m.visible = L > 1e-4;
    m.position.copy(pts[a]).addScaledVector(d, 0.5);
    m.scale.set(1, L, 1);
    m.quaternion.setFromUnitVectors(up, d.normalize());
  });
}

let D = null, human = null, robot = null, t0 = performance.now(), paused = false;
const ui = {
  chips: document.getElementById('chips'), verdict: document.getElementById('verdict'),
  metrics: document.getElementById('metrics'), bar: document.getElementById('timeline'),
  head: document.getElementById('playhead'), alert: document.getElementById('alert'),
};

function clearRig(r) { if (r) scene.remove(r.g); }
async function load(clip) {
  D = await (await fetch(`qa-demo/${clip}.json`)).json();
  clearRig(human); clearRig(robot);
  human = rig(0x7c9cff, HB.length, 22, 0.022);
  robot = rig(0xe8eaf2, D.bones.length, D.robot_pos[0].length, 0.03);
  t0 = performance.now();
  [...ui.chips.children].forEach(c => c.classList.toggle('on', c.dataset.clip === clip));
  ui.verdict.className = 'verdict ' + (D.passed ? 'ok' : 'bad');
  ui.verdict.textContent = D.passed ? 'PASS: safe to train on' : `FAIL: ${D.failed.length} check${D.failed.length > 1 ? 's' : ''} failed`;
  ui.metrics.innerHTML = Object.keys(LABEL).map(k => {
    const val = D.metrics[k], lim = D.limits[k], bad = D.failed.includes(k);
    const isMin = k.startsWith('min_');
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
}

function frame() {
  requestAnimationFrame(frame);
  const W = host.clientWidth, H = host.clientHeight;
  if (renderer.domElement.width !== Math.floor(W * renderer.getPixelRatio())) { renderer.setSize(W, H); cam.aspect = W / H; cam.position.setLength(W < 600 ? 6.2 : 4.8); cam.updateProjectionMatrix(); }
  ctl.update();
  if (D) {
    const n = D.flags.length;
    const t = paused ? (D._t ?? 0) : Math.floor(((performance.now() - t0) / 1000) * D.fps) % n;
    D._t = t;
    const hr = D.human[t][0], rr = D.robot_pos[t][0];   // in-place: follow each pelvis
    pose(human, D.human[t].map(p => v([p[0] - hr[0], p[1] - hr[1], p[2]], -0.75)), HB);
    pose(robot, D.robot_pos[t].map(p => v([p[0] - rr[0], p[1] - rr[1], p[2]], 0.75)), D.bones);
    const f = D.flags[t];
    robot.mat.color.copy(f ? new THREE.Color(0xff4d5e) : robot.base);
    ui.head.style.left = `${(t / n) * 100}%`;
    ui.alert.textContent = f ? Object.entries(FLAGTXT).filter(([b]) => f & b).map(([, s]) => s).join(' + ') : '';
    ui.alert.classList.toggle('show', !!f);
  }
  renderer.render(scene, cam);
}

const idx = await (await fetch('qa-demo/index.json')).json();
ui.chips.innerHTML = idx.map(c => `<button data-clip="${c.clip}"><span class="dot ${c.passed ? 'ok' : 'bad'}"></span>${c.clip.replace('_', ' ')}</button>`).join('');
ui.chips.addEventListener('click', e => { const b = e.target.closest('button'); if (b) load(b.dataset.clip); });
ui.bar.addEventListener('click', e => {
  if (!D) return; const r = ui.bar.getBoundingClientRect();
  const t = Math.floor(((e.clientX - r.left) / r.width) * D.flags.length);
  t0 = performance.now() - (t / D.fps) * 1000;
});
host.addEventListener('pointerdown', () => { ctl.autoRotate = false; });
await load(idx.find(c => !c.passed)?.clip || idx[0].clip);
frame();
