import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { Puppet } from './avatar.js';

const $ = (id) => document.getElementById(id);
const api = async (p, o) => { const r = await fetch(p, o); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); };

// =============================== engine: game-time scheduler ===============================
let gameTime = 0;
const jobs = [];
const animate = (dur, fn) => new Promise((res) => jobs.push({ t0: gameTime, dur: Math.max(dur, 1e-3), fn, res }));
const sleep = (s) => animate(s, () => {});
const ease = (t) => t * t * (3 - 2 * t);
function runJobs() {
  for (let i = jobs.length - 1; i >= 0; i--) {
    const j = jobs[i], u = Math.min(1, (gameTime - j.t0) / j.dur);
    j.fn(u);
    if (u >= 1) { jobs.splice(i, 1); j.res(); }
  }
}

// =============================== renderer & world ===============================
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
$('stage').append(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 200);
function fitFov() {
  camera.aspect = innerWidth / innerHeight;
  const h = THREE.MathUtils.degToRad(62);
  camera.fov = Math.min(85, Math.max(42, THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(h / 2) / camera.aspect))));
  camera.updateProjectionMatrix();
}
fitFov();
addEventListener('resize', () => { fitFov(); renderer.setSize(innerWidth, innerHeight); });
// free 3D camera: drag to orbit, pinch/scroll to zoom; it keeps following the hero
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true; orbit.enablePan = false; orbit.minDistance = 2.5; orbit.maxDistance = 14;
orbit.maxPolarAngle = Math.PI * 0.49;
camera.position.set(1.2, 1.9, 4.3);
// photo-real lighting: a real sky captured as an HDR image (Poly Haven, CC0)
const pmrem = new THREE.PMREMGenerator(renderer);
new RGBELoader().load('assets/sky.hdr', (hdr) => {
  hdr.mapping = THREE.EquirectangularReflectionMapping;
  scene.environment = pmrem.fromEquirectangular(hdr).texture;
  scene.background = hdr; scene.backgroundBlurriness = 0.02; scene.environmentIntensity = 0.9;
  sky.visible = false;
});
const texLoader = new THREE.TextureLoader();
function tex(name, repeat, srgb = true) {
  const t = texLoader.load(`assets/${name}`); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat);
  t.anisotropy = 8; if (srgb) t.colorSpace = THREE.SRGBColorSpace; return t;
}

const BIOMES = [
  { name: 'Emerald Valley', sky: [0x8ec5ff, 0xf6e7c8], ground: '#5f8f4a', path: '#b9a27a', fog: 0xcfe0ef, sun: 0xfff1d6, tree: 0x2f6b3a },
  { name: 'Amber Canyon', sky: [0xffa86b, 0xffe2b0], ground: '#b0703f', path: '#d9b27c', fog: 0xf0c597, sun: 0xffd2a0, tree: 0x8a5a2b },
  { name: 'Frost Peaks', sky: [0x9fc9ff, 0xeaf3ff], ground: '#dfe8f2', path: '#a8b8c8', fog: 0xdfeaf5, sun: 0xffffff, tree: 0x355a63 },
  { name: 'Neon Night', sky: [0x0b0f2e, 0x3a1d5c], ground: '#1b2033', path: '#3a3f5c', fog: 0x1c1838, sun: 0xa9b8ff, tree: 0x5b2a86 },
];
const hemi = new THREE.HemisphereLight(0xdfe9ff, 0x4a3b2a, 1.0); scene.add(hemi);
const sun = new THREE.DirectionalLight(0xfff1d6, 2.6);
sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -9, right: 9, top: 9, bottom: -9, near: 1, far: 40 });
sun.shadow.bias = -0.0004;
scene.add(sun, sun.target);
const skyMat = new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false,
  uniforms: { top: { value: new THREE.Color() }, bottom: { value: new THREE.Color() } },
  vertexShader: 'varying vec3 p; void main(){ p = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }',
  fragmentShader: 'uniform vec3 top; uniform vec3 bottom; varying vec3 p; void main(){ float h = smoothstep(-0.1, 0.6, p.y); gl_FragColor = vec4(mix(bottom, top, h), 1.); }' });
const sky = new THREE.Mesh(new THREE.SphereGeometry(120, 32, 16), skyMat); scene.add(sky);

function noiseTex(base, var1 = 26, size = 256) {
  const c = document.createElement('canvas'); c.width = c.height = size;
  const g = c.getContext('2d'); g.fillStyle = base; g.fillRect(0, 0, size, size);
  for (let i = 0; i < size * 14; i++) {
    const v = (Math.random() - 0.5) * var1;
    g.fillStyle = `rgba(${v > 0 ? 255 : 0},${v > 0 ? 255 : 0},${v > 0 ? 255 : 0},${Math.abs(v) / 255})`;
    g.fillRect(Math.random() * size, Math.random() * size, 1 + Math.random() * 3, 1 + Math.random() * 3);
  }
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4; return t;
}
const world = new THREE.Group(); scene.add(world);
let groundMat, pathMat, treeMat;
function buildWorld(biome, length) {
  world.clear();
  scene.fog = new THREE.Fog(biome.fog, 18, 70);
  skyMat.uniforms.top.value.set(biome.sky[0]); skyMat.uniforms.bottom.value.set(biome.sky[1]);
  sun.color.set(biome.sun);
  const gr = [(length + 80) / 4, 15];
  groundMat = new THREE.MeshStandardMaterial({ map: tex('ground_diff.jpg', gr), normalMap: tex('ground_nor.jpg', gr, false), roughness: 1 });
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(length + 80, 60), groundMat);
  ground.rotation.x = -Math.PI / 2; ground.position.set(length / 2, 0, 0); ground.receiveShadow = true; world.add(ground);
  const pr = [(length + 20) / 1.5, 1.5];
  pathMat = new THREE.MeshStandardMaterial({ map: tex('path_diff.jpg', pr), normalMap: tex('path_nor.jpg', pr, false), roughness: 0.9 });
  const path = new THREE.Mesh(new THREE.PlaneGeometry(length + 20, 2.2), pathMat);
  path.rotation.x = -Math.PI / 2; path.position.set(length / 2, 0.003, 0); path.receiveShadow = true; world.add(path);
  // trees & rocks behind the path (instanced: cheap on phones)
  treeMat = new THREE.MeshStandardMaterial({ color: biome.tree, roughness: 0.9, flatShading: true });
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x4a3426, roughness: 1 });
  const n = Math.round(length * 1.6);
  const crowns = new THREE.InstancedMesh(new THREE.ConeGeometry(0.9, 2.6, 7), treeMat, n);
  const trunks = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.12, 0.16, 0.9, 6), trunkMat, n);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    const x = -10 + Math.random() * (length + 30), z = -(3 + Math.random() * 18), k = 0.6 + Math.random() * 1.1;
    m.compose(new THREE.Vector3(x, 1.3 * k + 0.9 * k, z), q, s.set(k, k, k)); crowns.setMatrixAt(i, m);
    m.compose(new THREE.Vector3(x, 0.45 * k, z), q, s.set(k, k, k)); trunks.setMatrixAt(i, m);
  }
  crowns.castShadow = true;            // cone trees look like toys next to the photo sky; kept off until real tree models are added
  const rocks = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(0.35, 2), new THREE.MeshStandardMaterial({ map: tex('rock_diff.jpg', [1, 1]), roughness: 1 }), 60);
  for (let i = 0; i < 60; i++) {
    const k = 0.4 + Math.random() * 1.4, front = Math.random() < 0.25;
    m.compose(new THREE.Vector3(-5 + Math.random() * (length + 10), 0.1 * k, front ? 1.7 + Math.random() * 0.8 : -(1.8 + Math.random() * 4)),
      new THREE.Quaternion().setFromEuler(new THREE.Euler(Math.random(), Math.random(), Math.random())), s.set(front ? k * 0.4 : k, (front ? k * 0.4 : k) * 0.7, front ? k * 0.4 : k));
    rocks.setMatrixAt(i, m);
  }
  rocks.castShadow = rocks.receiveShadow = true; world.add(rocks);
  const flag = new THREE.Mesh(new THREE.BoxGeometry(0.1, 2.4, 0.1), new THREE.MeshStandardMaterial({ color: 0xdddddd }));
  flag.position.set(length + 1, 1.2, -1.3); world.add(flag);
  const cloth = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.6), new THREE.MeshStandardMaterial({ color: 0xff5a8a, side: THREE.DoubleSide }));
  cloth.position.set(length + 1.5, 2.1, -1.3); world.add(cloth);
}

// =============================== props (objects the hero interacts with) ===============================
const M = {
  stone: new THREE.MeshStandardMaterial({ map: tex('rock_diff.jpg', [1, 1]), roughness: 0.95 }),
  wood: new THREE.MeshStandardMaterial({ map: tex('wood_diff.jpg', [1, 1]), roughness: 0.8 }),
  metal: new THREE.MeshStandardMaterial({ color: 0xb8bcc4, metalness: 0.85, roughness: 0.3 }),
  gold: new THREE.MeshStandardMaterial({ color: 0xffc94a, metalness: 0.9, roughness: 0.25, emissive: 0x3a2500 }),
  dark: new THREE.MeshStandardMaterial({ color: 0x050507, roughness: 1 }),
  glow: new THREE.MeshStandardMaterial({ color: 0x36e0a0, emissive: 0x36e0a0, emissiveIntensity: 0 }),
  ball: new THREE.MeshStandardMaterial({ color: 0xff6b3d, roughness: 0.55 }),
};
const box = (w, h, d, mat, x, y, z) => { const o = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat); o.position.set(x, y, z); o.castShadow = o.receiveShadow = true; return o; };
function gate(g, x) {
  const bars = new THREE.Group();
  for (let i = -4; i <= 4; i++) bars.add(box(0.06, 2.4, 0.06, M.metal, 0, 1.2, i * 0.25));
  bars.add(box(0.08, 0.1, 2.2, M.metal, 0, 2.35, 0)); bars.position.x = x; g.add(bars);
  const posts = [box(0.25, 2.8, 0.25, M.stone, x, 1.4, -1.25), box(0.25, 2.8, 0.25, M.stone, x, 1.4, 1.25)]; g.add(...posts);
  return { open: () => animate(0.9, (u) => (bars.position.y = -2.5 * ease(u))) };
}

// Each obstacle builds its scenery at x and knows how to react to motions.
const PROPS = {
  gap(g, x) { const pit = box(1.3, 0.6, 2.2, M.dark, x + 0.9, -0.29, 0); g.add(pit);
    const rimL = box(0.12, 0.08, 2.2, M.stone, x + 0.2, 0.0, 0), rimR = box(0.12, 0.08, 2.2, M.stone, x + 1.6, 0.0, 0); g.add(rimL, rimR);
    return { stand: x - 0.35, after: x + 2.3, async pass(m) { await heroAct(m, { travel: 2.65 }); } }; },
  steps(g, x) {
    const H = 1.35, n = 6;                                 // ~ the climb motion's own hip rise on a typical avatar
    for (let i = 0; i < n; i++) g.add(box(0.42, H * (i + 1) / n, 2, M.stone, x + 0.2 + i * 0.4, H * (i + 1) / n / 2, 0));
    g.add(box(1.6, H, 2, M.stone, x + 3.2, H / 2, 0));
    return { stand: x - 0.3, after: x + 6.0, async pass(m) {
      await heroAct(m, { travel: 2.6, snap: false, keepRise: true });
      await walkTo(x + 3.7, heroY); await heroAct('jump_forward', { travel: 1.6, rise: -heroY, snap: false, quiet: true }); } }; },
  crate(g, x) { const c = box(0.62, 0.5, 0.5, M.wood, x + 0.55, 0.25, 0); g.add(c); const gt = gate(g, x + 1.6);
    return { stand: x, after: x + 2.2, async pass(m, ev) {
      if (m === 'lift_box' || m === 'deadlift') {
        await heroAct(m, { during: (t) => {               // hold the crate between the hands after the grab
          if (t < ev.grab_t) return;
          const l = hero.bonePos('leftHand'), r = hero.bonePos('rightHand');
          if (l && r) { c.position.lerp(l.add(r).multiplyScalar(0.5).add(new THREE.Vector3(0.12, -0.05, 0)), 0.5); c.rotation.set(0, 0, 0); }
        } });
        await animate(0.6, (u) => { c.position.z = THREE.MathUtils.lerp(c.position.z, 1.5, u); c.position.y = THREE.MathUtils.lerp(c.position.y, 0.25, u); });
      } else {                                            // kicked: it skids off the path
        await heroAct(m, { at: ev.release_t, hit: () => animate(0.7, (u) => { c.position.z = 1.8 * ease(u); c.rotation.y = u * 1.2; }) });
      }
      await gt.open(); } }; },
  bell(g, x) { g.add(box(0.15, 3.6, 0.15, M.wood, x + 1.4, 1.8, -0.9));
    const bell = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.32, 0.45, 16, 1, true), M.gold); bell.position.set(x + 1.4, 3.3, -0.55);
    bell.castShadow = true; g.add(bell); g.add(box(0.5, 0.06, 0.06, M.wood, x + 1.4, 3.6, -0.7));
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.11, 20, 14), M.ball); ball.castShadow = true; ball.position.set(x + 0.1, 0.11, 0.25); g.add(ball);
    const gt = gate(g, x + 2.1);
    return { stand: x - 0.2, after: x + 2.7, async pass(m, ev) {
      const hand = ev.fastest_limb.includes('Left') ? 'leftHand' : 'rightHand';
      let released = false;
      await heroAct(m, { during: (t) => {
        if (released) return;
        if (t > 0.3) { const h = hero.bonePos(hand); if (h) ball.position.lerp(h, 0.6); }
      }, at: ev.release_t, hit: async () => {
        released = true; const p0 = ball.position.clone(), p1 = bell.position.clone();
        await animate(0.55, (u) => { ball.position.lerpVectors(p0, p1, u); ball.position.y += Math.sin(u * Math.PI) * 0.9; });
        ring(bell); animate(1.2, (u) => { ball.position.y = THREE.MathUtils.lerp(p1.y, 0.11, u * u); ball.position.z = p1.z + u * 0.6; });
      } });
      await gt.open(); } }; },
  guard(g, x, ctx) { const gt = { open: async () => {} };
    return { stand: x - 0.2, after: x + 2.6, npc: 'guard', async pass(m) {
      const dance = ctx.npcMotions.dance;
      const p = heroAct(m, {});
      await sleep(1.0);
      npc.play(dance, { loop: true });                     // the guard joins in
      await p;
      await sleep(0.8);
      npc.play(ctx.npcMotions.walk, { loop: true });
      await animate(1.4, (u) => { npc.root.rotation.y = -Math.PI / 2 + u * Math.PI / 2; npc.root.position.z = 2.6 * ease(u); });
      await gt.open(); },
    async bad(m) { const hit = ctx.npcMotions.jab;
      await heroAct(m, {});
      npc.play(hit, {}); await sleep(0.9); hurt(); await sleep(0.6); npcIdle(); } }; },
  dust(g, x) { const dust = new THREE.Mesh(new THREE.PlaneGeometry(1.8, 2.2), new THREE.MeshStandardMaterial({ map: noiseTex('#8d8070', 90), transparent: true, opacity: 0.95, roughness: 1 }));
    dust.rotation.x = -Math.PI / 2; dust.position.set(x + 0.9, 0.012, 0); g.add(dust);
    const plate = box(0.6, 0.03, 0.6, M.glow, x + 0.9, 0.006, 0.2); g.add(plate); const gt = gate(g, x + 2.0);
    return { stand: x + 0.1, after: x + 2.6, async pass(m) {
      await heroAct(m, { during: (t, d) => { dust.material.opacity = 0.95 * (1 - Math.min(1, t / d)); } });
      M.glow.emissiveIntensity = 2; await gt.open(); } }; },
  beam(g, x) { g.add(box(2.6, 1.2, 2.2, M.dark, x + 1.4, -0.59, 0)); g.add(box(2.7, 0.08, 0.14, M.wood, x + 1.4, 0.0, 0));
    return { stand: x - 0.2, after: x + 3.0, async pass(m) { await heroAct(m, { travel: 3.2 }); } }; },
  blade(g, x) { const pivot = new THREE.Group(); pivot.position.set(x + 0.8, 3.4, 0); g.add(pivot);
    pivot.add(box(0.04, 1.9, 0.04, M.metal, 0, -0.95, 0));
    const blade = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.55, 0.04, 24, 1, false, 0, Math.PI), M.metal);
    blade.rotation.set(0, 0, Math.PI / 2); blade.position.y = -1.95; blade.castShadow = true; pivot.add(blade);
    g.userData.tick = () => { pivot.rotation.x = Math.sin(gameTime * 2.4) * 0.9; };
    return { stand: x - 0.2, after: x + 1.9, async pass(m) { await heroAct(m, { travel: 2.0 }); } }; },
  boulder(g, x) { const lever = box(1.6, 0.08, 0.3, M.wood, x + 0.9, 0.35, 0.9); lever.rotation.z = -0.2; g.add(lever, box(0.25, 0.3, 0.25, M.stone, x + 0.9, 0.15, 0.9));
    const rock = new THREE.Mesh(new THREE.DodecahedronGeometry(0.4, 1), M.stone); rock.position.set(x + 0.6, 0.62, 0.9); rock.castShadow = true; g.add(rock);
    const gt = gate(g, x + 1.9);
    return { stand: x + 0.05, after: x + 2.5, async pass(m, ev) {
      await heroAct(m, { at: ev.release_t, hit: async () => {
        await animate(0.9, (u) => { rock.position.z = 0.9 + 3 * u; rock.position.y = 0.62 + Math.sin(u * Math.PI) * 0.4 - 0.4 * u; rock.rotation.x += 0.2; });
        lever.rotation.z = 0.2; } });
      await gt.open(); } }; },
  statues(g, x) { const mats = [];
    for (let i = 0; i < 3; i++) { const mt = M.stone.clone(); mt.emissive = new THREE.Color(0x36a0ff); mt.emissiveIntensity = 0; mats.push(mt);
      const s = new THREE.Mesh(new THREE.CapsuleGeometry(0.22, 0.9, 4, 10), mt); s.position.set(x + 0.8 + i * 0.6, 0.67, -1.1 + i * 0.05); s.castShadow = true; g.add(s);
      const h = new THREE.Mesh(new THREE.SphereGeometry(0.16, 14, 10), mt); h.position.set(s.position.x, 1.42, s.position.z); g.add(h); }
    const gt = gate(g, x + 2.4);
    return { stand: x, after: x + 3.0, async pass(m) {
      await heroAct(m, { during: (t) => mats.forEach((mt, i) => (mt.emissiveIntensity = Math.max(0, Math.sin(t * 4 + i)) * 1.5)) });
      await gt.open(); } }; },
  golf(g, x) { const ball = new THREE.Mesh(new THREE.SphereGeometry(0.05, 14, 10), new THREE.MeshStandardMaterial({ color: 0xffffff })); ball.position.set(x + 0.45, 0.05, 0.15); g.add(ball);
    const hole = new THREE.Mesh(new THREE.CircleGeometry(0.11, 20), M.dark); hole.rotation.x = -Math.PI / 2; hole.position.set(x + 2.6, 0.006, 0.15); g.add(hole);
    const gt = gate(g, x + 3.1);
    return { stand: x, after: x + 3.6, async pass(m, ev) {
      await heroAct(m, { at: ev.release_t, hit: async () => { const x0 = ball.position.x;
        await animate(1.3, (u) => { ball.position.x = x0 + (x + 2.6 - x0) * (1 - (1 - u) * (1 - u)); });
        ball.visible = false; } });
      await gt.open(); } }; },
  shadow(g, x) { return { stand: x - 0.2, after: x + 2.6, npc: 'shadow', async pass(m) {
      const p = heroAct(m, {}); await sleep(0.4); npc.play(ctx0.npcMotions.dance, { loop: true }); await p;
      await animate(0.8, (u) => npc.root.scale.setScalar(1 - u)); npc.root.visible = false; } }; },
};
let ctx0 = null;
function ring(bell) { animate(1.2, (u) => (bell.rotation.x = Math.sin(u * 30) * 0.5 * (1 - u))); burst(bell.position, 0xffd166); }

// =============================== particles ===============================
function burst(at, color = 0x36e0a0, n = 60) {
  const geo = new THREE.BufferGeometry(), pos = new Float32Array(n * 3), vel = [];
  for (let i = 0; i < n; i++) { pos.set([at.x, at.y, at.z], i * 3); vel.push(new THREE.Vector3((Math.random() - 0.5) * 3, Math.random() * 3.5, (Math.random() - 0.5) * 3)); }
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const pts = new THREE.Points(geo, new THREE.PointsMaterial({ color, size: 0.07, transparent: true }));
  scene.add(pts);
  animate(1.2, (u) => {
    for (let i = 0; i < n; i++) { pos[i * 3] += vel[i].x / 60; pos[i * 3 + 1] += (vel[i].y - 6 * u) / 60; pos[i * 3 + 2] += vel[i].z / 60; }
    geo.attributes.position.needsUpdate = true; pts.material.opacity = 1 - u;
  }).then(() => { scene.remove(pts); geo.dispose(); });
}

// =============================== characters ===============================
const hero = new Puppet(scene), npc = new Puppet(scene);
let avatars = [];
const motionCache = {}, eventCache = {};
const getMotion = async (id) => (motionCache[id] ||= await api(`/api/motion/${id}`));
const getEvents = async (id) => (eventCache[id] ||= await api(`/api/quest/events/${id}`).catch(() => ({ release_t: 1, grab_t: 1, fastest_limb: 'RightHand' })));
let heroX = 0, heroY = 0;
function placeHero() { hero.root.position.set(heroX, heroY, 0); }
async function heroIdle() { const m = await getMotion('shoulder_rehab'); hero.inPlace = true; hero.play(m, { speed: 0, loop: true }); }
async function npcIdle() { const m = await getMotion('jab'); npc.inPlace = true; npc.play(m, { speed: 0, loop: true }); npc.t = 0.1; }

/** Play a motion on the hero; optionally move it (travel/rise), react at an event time, run a per-frame hook. */
async function heroAct(id, { travel = 0, rise = 0, snap = true, at = null, hit = null, during = null, quiet = false, keepRise = false } = {}) {
  const m = await getMotion(id);
  const d = m.duration_s / state.speed;
  hero.inPlace = true;
  if (!quiet) caption(`${m.title}`);
  let fired = false; const x0 = heroX, y0 = heroY;
  let done; const finished = new Promise((r) => (done = r));
  hero.play(m, { speed: state.speed, snap, onEnd: done });
  const watch = animate(d, (u) => {
    heroX = x0 + travel * ease(u); heroY = y0 + rise * ease(Math.min(1, u * 1.3)); placeHero();
    during?.(hero.t, m.duration_s);
    if (at != null && !fired && hero.t >= at) { fired = true; hit?.(); }
  });
  await Promise.all([finished, watch]);
  if (keepRise) {                                          // the motion itself climbed: carry that height forward
    const h = m.vrm.hips, s = hero.hipsY / m.vrm.hips_rest_height, up = (h[h.length - 1][1] - h[0][1]) * s;
    rise += up;
    hero.vrm.humanoid.getNormalizedBoneNode('hips').position.y -= up;   // so the next blend starts from the same spot
  }
  heroX = x0 + travel; heroY = y0 + rise; placeHero();
  if (at != null && !fired) await hit?.();
}
async function walkTo(x, y = heroY) {
  const dist = x - heroX; if (Math.abs(dist) < 0.05) return;
  const m = await getMotion('walk'); hero.inPlace = true;
  // move at exactly the speed the feet are stepping (source stride x avatar size), so nothing slides
  const h = m.vrm.hips, scale = hero.hipsY / m.vrm.hips_rest_height;
  const v = Math.hypot(h[h.length - 1][0] - h[0][0], h[h.length - 1][2] - h[0][2]) / m.duration_s * scale;
  hero.play(m, { loop: true, speed: 1.0 });
  const x0 = heroX, y0 = heroY, dur = Math.abs(dist) / v;
  await animate(dur, (u) => { heroX = x0 + dist * u; heroY = y0 + (y - y0) * u; placeHero(); });
  await heroIdle();
}

// =============================== game state, scoring, ladder ===============================
const SAVE = 'motionquest.v1';
const state = Object.assign({ level: 1, score: 0, cookies: 0, hearts: 3, best: 1, checkpoint: { level: 1, score: 0 },
  unlocked: 1, avatar: 0, streak: 0, day: '' }, JSON.parse(localStorage.getItem(SAVE) || '{}'), { speed: 1 });
const save = () => localStorage.setItem(SAVE, JSON.stringify({ ...state, speed: undefined }));
let obstacles = {}, level = null, busy = false, awaiting = false, used = [], mistakes = 0, levelPts = 0, timeLeft = 0, camUsed = 0, creative = 0;

function rules(lv) {
  return { groups: Math.min(4, 1 + Math.floor((lv - 1) / 3)), combo: lv >= 5 ? Math.min(0.7, 0.15 * (lv - 4)) : 0,
    timer: lv >= 3 ? Math.max(25, 75 - lv * 3) : 0, noRepeat: lv >= 7, hintCost: lv >= 10 ? 2 : 1 };
}
function genLevel(lv) {
  const r = rules(lv), pool = Object.entries(obstacles).filter(([, o]) => o.lvl <= Math.max(1, Math.ceil(lv / 1.5))).map(([k]) => k);
  const seed = lv * 9973; let s = seed; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const groups = [], seen = new Set();
  const take = () => { let k, tries = 0; do { k = pool[Math.floor(rnd() * pool.length)]; } while ((seen.has(k) || (k === 'shadow' && seen.has('guard')) || (k === 'guard' && seen.has('shadow'))) && tries++ < 30); seen.add(k); return k; };
  for (let i = 0; i < r.groups; i++) groups.push(rnd() < r.combo ? [take(), take()] : [take()]);
  return { lv, groups, rules: r, biome: BIOMES[Math.floor((lv - 1) / 5) % BIOMES.length] };
}
function hud() {
  $('lvl').textContent = state.level; $('score').textContent = Math.round(state.score).toLocaleString();
  $('cookies').textContent = state.cookies; $('hearts').textContent = '\u2665'.repeat(state.hearts) + '\u2661'.repeat(Math.max(0, 3 - state.hearts));
  const lad = $('ladder'); lad.innerHTML = '';
  const base = Math.floor((state.level - 1) / 5) * 5;
  for (let i = 1; i <= 5; i++) { const n = base + i, e = document.createElement('i');
    e.className = (n < state.level ? 'done' : n === state.level ? 'cur' : '') + (n % 5 === 0 ? ' ms' : ''); e.title = `Level ${n}${n % 5 === 0 ? ' - milestone' : ''}`; lad.append(e); }
  $('timer').textContent = level?.rules.timer ? `${Math.max(0, Math.ceil(timeLeft))}s` : '';
}
const toast = (t, ms = 1600) => { const e = $('toast'); e.textContent = t; e.style.opacity = 1; clearTimeout(toast.h); toast.h = setTimeout(() => (e.style.opacity = 0), ms); };
const bigText = (t, color = '#fff') => { const e = $('big'); e.textContent = t; e.style.color = color; e.style.opacity = 1; e.style.transform = 'translate(-50%,-50%) scale(1.08)';
  clearTimeout(bigText.h); bigText.h = setTimeout(() => { e.style.opacity = 0; e.style.transform = 'translate(-50%,-50%) scale(1)'; }, 1100); };
const caption = (t) => { $('caption').textContent = t; };
function speak(t) { if (!('speechSynthesis' in window)) return; speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(t); u.rate = 1.05; speechSynthesis.speak(u); }
function hurt() { state.hearts--; state.streak = 0; mistakes++; bigText('-1 \u2665', '#ff5a8a'); hud(); save();
  animate(0.3, (u) => (camShake = 0.25 * (1 - u))); if (state.hearts <= 0) gameOver(); }
let camShake = 0;

// =============================== level flow ===============================
let gIdx = 0, pending = [], props = [], built = null;
async function startLevel() {
  level = genLevel(state.level); gIdx = 0; used = []; mistakes = 0; levelPts = 0; camUsed = 0; creative = 0;
  const xs = []; let x = 4;
  for (const g of level.groups) { for (const k of g) { xs.push(x); x += 3.4 + (k === 'steps' ? 3 : 0); } x += 2.5; }
  buildWorld(level.biome, x + 4);
  built = new THREE.Group(); world.add(built); props = [];
  let i = 0;
  for (const g of level.groups) for (const k of g) {
    const grp = new THREE.Group(); built.add(grp);
    props.push({ key: k, ...PROPS[k](grp, xs[i], ctx0), grp, x: xs[i] }); i++;
  }
  heroX = 0; heroY = 0; placeHero(); await heroIdle();
  npc.root.visible = false;
  hud(); toast(`${level.biome.name} - Level ${state.level}`, 1800);
  await nextGroup();
}
async function nextGroup() {
  awaiting = false;
  if (gIdx >= level.groups.length) return levelComplete();
  pending = props.filter((p, i) => level.groups.slice(0, gIdx).flat().length <= i && i < level.groups.slice(0, gIdx + 1).flat().length);
  const first = pending[0];
  await walkTo(first.stand);
  if (first.npc || pending.some((p) => p.npc)) {
    const p = pending.find((q) => q.npc);
    npc.root.visible = true; npc.root.scale.setScalar(1);
    npc.root.position.set(p.x + 1.1, 0, 0); npc.root.rotation.y = -Math.PI / 2;
    setNpcLook(p.npc); await npcIdle();
  }
  showCard(); timeLeft = level.rules.timer; busy = false; awaiting = true; hud();
}
function showCard() {
  const ob = pending.map((p) => obstacles[p.key]);
  $('obTitle').textContent = ob.map((o) => o.title).join('  +  ');
  $('obStory').textContent = ob.map((o) => o.story).join(' ') + (ob.length > 1 ? ' Clear both in ONE command.' : '');
  $('obHint').textContent = '';
  $('rules').textContent = [level.rules.noRepeat ? 'No repeating moves this level' : ''].filter(Boolean).join(' - ');
  // three ideas: the right one for each obstacle + decoys from other obstacles, shuffled
  const right = pending.map((p) => obstacles[p.key].say).filter(Boolean);
  const pool = Object.entries(obstacles).filter(([k]) => !pending.some((p) => p.key === k)).map(([, o]) => o.say).filter(Boolean);
  const ideas = [right.join(' then '), ...pool.sort(() => Math.random() - 0.5).slice(0, 2)].sort(() => Math.random() - 0.5);
  const chips = $('chips'); chips.innerHTML = '';
  for (const t of ideas) { const b = document.createElement('button'); b.type = 'button'; b.textContent = t; b.onclick = () => submit(t); chips.append(b); }
  $('todo').textContent = level.lv <= 2 ? 'Your turn: type what the hero should do below, press Go - or tap an idea:' : 'Your turn - what does the hero do?';
  chips.style.display = level.lv <= 3 ? 'flex' : 'none';     // training wheels for the first levels
  $('hintBtn').textContent = `Hint (-${level.rules.hintCost} cookie${level.rules.hintCost > 1 ? 's' : ''})`;
}
async function levelComplete() {
  busy = true;
  const flaw = mistakes === 0, tb = Math.round(timeLeft * 5), bonus = (flaw ? 300 : 0) + tb;
  state.score += bonus; levelPts += bonus;
  let cookies = 1 + (flaw ? 1 : 0) + creative;
  const milestone = state.level % 5 === 0;
  if (milestone) { cookies += 5; state.hearts = Math.min(5, state.hearts + 1); state.unlocked = Math.min(avatars.length, state.unlocked + 1); }
  state.cookies += cookies;
  await walkTo(heroX + 2.5); burst(new THREE.Vector3(heroX, 1.6, 0), 0xffd166, 120);
  const li = (a, b) => `<li><span>${a}</span><b>${b}</b></li>`;
  $('ldTitle').textContent = milestone ? `Milestone ${state.level / 5} - chest opened!` : `Level ${state.level} clear`;
  $('ldStats').innerHTML = li('Points this level', Math.round(levelPts).toLocaleString()) + li('Flawless', flaw ? '+300' : 'no') +
    li('Time bonus', `+${tb}`) + li('Creative answers', creative) + li('Acted on camera', camUsed) + li('Cookies earned', `+${cookies}`) +
    (milestone ? li('New hero unlocked', avatars[state.unlocked - 1]?.name || '-') + li('Extra heart', '+1') : '');
  state.level++; state.best = Math.max(state.best, state.level);
  if (milestone) state.checkpoint = { level: state.level, score: state.score };
  save(); hud(); $('levelDone').hidden = false;
}
function gameOver() {
  busy = true;
  const cp = state.checkpoint;
  $('ldTitle').textContent = 'Out of hearts';
  $('ldStats').innerHTML = `<li><span>Back to milestone checkpoint</span><b>Level ${cp.level}</b></li><li><span>Your cookies are safe</span><b>${state.cookies}</b></li>`;
  Object.assign(state, { level: cp.level, score: cp.score, hearts: 3, streak: 0 }); save();
  $('levelDone').hidden = false;
}

// =============================== player actions ===============================
async function resolve(results, narration, viaCam = false) {
  if (narration) { caption(narration); speak(narration); }
  for (const r of results) {
    const p = pending[0]; if (!p) break;
    const ev = await getEvents(r.motion);
    if (r.result === 'pass' || r.result === 'creative') {
      await p.pass(r.motion, ev);
      const mult = 1 + 0.25 * Math.min(state.streak, 8);
      let pts = (100 + 20 * state.level) * mult * (mistakes === 0 ? 1.5 : 1) * (viaCam ? 2 : 1);
      if (r.result === 'creative') { pts += 200; creative++; bigText('CREATIVE!', '#ffd166'); }
      else bigText(viaCam ? 'COPIED! x2' : 'NICE!', '#36e0a0');
      state.score += pts; levelPts += pts; state.streak++; used.push(r.motion);
      burst(new THREE.Vector3(heroX, 1.4, 0)); pending.shift(); hud(); save();
    } else if (r.result === 'bad') {
      if (p.bad) await p.bad(r.motion); else { await heroAct(r.motion); hurt(); }
      toast('Not like that - violence makes things worse here.'); return false;
    } else if (r.result === 'repeat') {
      toast('No repeats this level - find another way!'); return false;
    } else {
      await heroAct(r.motion); hurt();
      toast(`${(await getMotion(r.motion)).title} doesn't get you past ${obstacles[p.key].title}.`, 2200); return false;
    }
  }
  return pending.length === 0;
}
async function submit(text) {
  if (busy || !level || !pending.length) return; text = text.trim(); if (!text) return;
  busy = true; caption('Thinking...');
  try {
    const r = await api('/api/quest/act', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ steps: pending.map((p) => p.key), text, used, no_repeat: level.rules.noRepeat }) });
    if (!r.results.length) { caption(r.narration || 'Hmm?'); if (r.learning) toast(`Learning "${r.learning}"... it will appear in a future update`, 2600); busy = false; return; }
    const cleared = await resolve(r.results, r.narration);
    if (cleared) { gIdx++; await heroIdle(); await nextGroup(); } else { await heroIdle(); busy = false; }
  } catch (e) { caption(`Error: ${e.message}`); busy = false; }
}
$('cmd').onsubmit = (e) => { e.preventDefault(); submit($('cmdIn').value); $('cmdIn').value = ''; };
$('hintBtn').onclick = () => {
  if (!pending.length) return;
  const c = level.rules.hintCost;
  if (state.cookies < c) return toast('Not enough cookies - clear levels to earn them');
  state.cookies -= c; save(); hud(); $('obHint').textContent = pending.map((p) => obstacles[p.key].hint).join(' then ');
};

// voice
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
$('micBtn').onclick = () => {
  if (!SR) return toast('Voice input is not supported in this browser');
  const rec = new SR(); rec.lang = navigator.language || 'en-US';
  $('micBtn').classList.add('listening');
  rec.onresult = (e) => { const t = e.results[0][0].transcript; $('cmdIn').value = t; submit(t); };
  rec.onend = () => $('micBtn').classList.remove('listening'); rec.start();
};

// act it out on camera: the hero copies you
let landmarker = null;
$('actBtn').onclick = async () => {
  if (busy || !pending.length) return; busy = true;
  const cam = $('cam'), ov = $('camOv');
  try {
    if (!landmarker) {
      caption('Loading body tracker...');
      const v = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs');
      const f = await v.FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm');
      landmarker = await v.PoseLandmarker.createFromOptions(f, { baseOptions: { modelAssetPath:
        'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task', delegate: 'GPU' },
        runningMode: 'VIDEO', numPoses: 1 });
    }
    cam.srcObject = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 640, height: 480 }, audio: false });
    await cam.play(); cam.style.display = ov.style.display = 'block'; ov.width = cam.videoWidth; ov.height = cam.videoHeight;
    caption('Step back so your whole body is visible. Act out your move after GO.');
    for (const n of ['3', '2', '1', 'GO']) { $('countdown').textContent = n; await new Promise((r) => setTimeout(r, 800)); }
    $('countdown').textContent = '';
    const frames = [], t0 = performance.now(), ctx = ov.getContext('2d');
    await new Promise((res) => { const loop = () => { const now = performance.now(); const r = landmarker.detectForVideo(cam, now);
      ctx.clearRect(0, 0, ov.width, ov.height);
      if (r.worldLandmarks?.[0]) { frames.push(r.worldLandmarks[0].map((p) => [p.x, p.y, p.z])); ctx.fillStyle = '#36e0a0';
        for (const p of r.landmarks[0]) { ctx.beginPath(); ctx.arc(p.x * ov.width, p.y * ov.height, 4, 0, 7); ctx.fill(); } }
      if (now - t0 < 4500) requestAnimationFrame(loop); else res(); }; loop(); });
    cam.srcObject.getTracks().forEach((t) => t.stop()); cam.srcObject = null; cam.style.display = ov.style.display = 'none';
    if (frames.length < 15) throw new Error('I could not see your whole body - step back and try again');
    caption('Reading your move...');
    const r = await api('/api/quest/recognize', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ steps: pending.map((p) => p.key), fps: frames.length / 4.5, landmarks: frames }) });
    const title = (await getMotion(r.motion)).title;
    toast(`You did: ${title} (${Math.round(r.similarity * 100)}% match)`, 2200); camUsed++;
    const cleared = await resolve(r.results, `Your hero copies your ${title.toLowerCase()}.`, true);
    if (cleared) { gIdx++; await heroIdle(); await nextGroup(); } else { await heroIdle(); busy = false; }
  } catch (e) { cam.srcObject?.getTracks().forEach((t) => t.stop()); cam.style.display = ov.style.display = 'none'; caption(e.message); busy = false; }
};

function setNpcLook(kind) {
  if (!npc.vrm) return;
  npc.root.traverse((o) => { if (!o.isMesh) return;
    if (kind === 'shadow') { o.userData.orig ||= o.material; o.material = new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.85 }); }
    else if (o.userData.orig) { o.material = o.userData.orig; } });
}

// =============================== loop ===============================
const clock = new THREE.Clock();
function frame(dt) {
  gameTime += dt;
  runJobs();
  if (level?.rules.timer && !busy && pending.length && $('levelDone').hidden && $('intro').hidden) {
    timeLeft -= dt; if (timeLeft <= 0) { timeLeft = level.rules.timer; toast('Too slow!'); hurt(); } hud();
  }
  built?.children.forEach((g) => g.userData.tick?.());
  hero.update(dt); npc.update(dt);
  const tx = heroX + 1.3, ty = heroY + 1.0;
  const dx = tx - orbit.target.x, dy = ty - orbit.target.y;           // follow the hero, keep the player's chosen angle
  orbit.target.x += dx * Math.min(1, dt * 3); orbit.target.y += dy * Math.min(1, dt * 3);
  camera.position.x += dx * Math.min(1, dt * 3); camera.position.y += dy * Math.min(1, dt * 3);
  orbit.update();
  if (camShake) camera.position.add(new THREE.Vector3((Math.random() - 0.5) * camShake, (Math.random() - 0.5) * camShake, 0));
  sun.position.set(heroX - 4, 10, 6); sun.target.position.set(heroX + 2, 0, 0);
  sky.position.copy(camera.position);
  renderer.render(scene, camera);
}
renderer.setAnimationLoop(() => frame(Math.min(clock.getDelta(), 0.05)));

// =============================== boot ===============================
$('helpBtn').onclick = () => { $('intro').hidden = false; };
$('startBtn').onclick = async () => { $('intro').hidden = true; setTimeout(() => ($('camtip').style.opacity = 0), 6000); if (!level) await startLevel(); };
$('nextBtn').onclick = async () => { $('levelDone').hidden = true; await startLevel(); };
window.quest = { frame, submit, debug: () => ({ t: hero.t, d: hero.motion?.duration_s, title: hero.motion?.title, loop: hero.loop,
  speed: hero.speed, onEnd: !!hero.onEnd, jobs: jobs.length, gameTime }), state: () => ({ level: state.level, score: state.score, hearts: state.hearts, cookies: state.cookies,
  pending: pending.map((p) => p.key), busy, awaiting, heroX, gIdx, groups: level?.groups, card: $('obTitle').textContent }), get ready() { return ready; } };
let ready = false;
(async () => {
  const today = new Date().toISOString().slice(0, 10);
  if (state.day !== today) { if (state.day) state.cookies += 3; state.day = today; save(); }
  [obstacles, avatars] = await Promise.all([api('/api/quest/obstacles'), api('/api/avatars')]);
  ctx0 = { npcMotions: { dance: await getMotion('hip_hop_groove'), walk: await getMotion('walk'), jab: await getMotion('jab') } };
  await hero.load(avatars[Math.min(state.unlocked, avatars.length) - 1]?.url || avatars[0].url);
  hero.root.rotation.y = Math.PI / 2; hero.lookTarget = camera;
  await npc.load((avatars[2] || avatars[1] || avatars[0]).url);
  npc.lookTarget = hero.root; npc.root.visible = false;
  buildWorld(BIOMES[0], 30); await heroIdle(); hud();
  ready = true;
})();
