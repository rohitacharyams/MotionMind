// Reusable VRM puppet: plays MotionMind motion JSON on a three-vrm avatar with
// smooth blending, contact-aware grounding and small "alive" details.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';

const PARENT = {
  hips: null, spine: 'hips', chest: 'spine', upperChest: 'chest', neck: 'upperChest', head: 'neck',
  leftUpperLeg: 'hips', leftLowerLeg: 'leftUpperLeg', leftFoot: 'leftLowerLeg', leftToes: 'leftFoot',
  rightUpperLeg: 'hips', rightLowerLeg: 'rightUpperLeg', rightFoot: 'rightLowerLeg', rightToes: 'rightFoot',
};
for (const s of ['left', 'right']) {
  Object.assign(PARENT, { [`${s}Shoulder`]: 'upperChest', [`${s}UpperArm`]: `${s}Shoulder`,
    [`${s}LowerArm`]: `${s}UpperArm`, [`${s}Hand`]: `${s}LowerArm` });
}
const ORDER = Object.keys(PARENT);
const CONTACTS = ['leftHand', 'rightHand', 'leftFoot', 'rightFoot', 'leftToes', 'rightToes', 'leftLowerLeg', 'rightLowerLeg', 'head'];
const loader = new GLTFLoader();
loader.register((p) => new VRMLoaderPlugin(p));

export class Puppet {
  constructor(scene) { this.scene = scene; this.vrm = null; this.motion = null; this.t = 0; this.speed = 1;
    this.root = new THREE.Group(); scene.add(this.root); this.inPlace = false;
    this.loop = true; this.blend = 0; this.prev = {}; this.groundOff = 0; this.life = 0; this.blinkIn = 2; this.blinkT = -1;
    this.offset = new THREE.Vector3(); this.onEnd = null; this.lookTarget = null; this.v = new THREE.Vector3(); this.snap = true; }

  async load(url) {
    const gltf = await loader.loadAsync(url);
    const vrm = gltf.userData.vrm;
    VRMUtils.removeUnnecessaryVertices(gltf.scene);
    VRMUtils.combineSkeletons?.(gltf.scene);
    this.isVrm0 = vrm.meta?.metaVersion === '0';
    VRMUtils.rotateVRM0(vrm);
    vrm.scene.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.frustumCulled = false; } });
    if (this.vrm) { this.root.remove(this.vrm.scene); VRMUtils.deepDispose(this.vrm.scene); }
    this.vrm = vrm; this.root.add(vrm.scene);
    const h = vrm.humanoid.getNormalizedBoneNode('hips');
    this.hipsRest = h.position.clone();
    vrm.scene.updateMatrixWorld(true);
    this.hipsY = h.getWorldPosition(this.v).y;
  }

  play(motion, { speed = 1, loop = false, onEnd = null, snap = true } = {}) {
    this.snap = snap;
    if (this.motion && this.vrm) {          // blend from the current pose
      this.prev = {};
      for (const b of ORDER) { const n = this.vrm.humanoid.getNormalizedBoneNode(b); if (n) this.prev[b] = n.quaternion.clone(); }
      this.prevHips = this.vrm.humanoid.getNormalizedBoneNode('hips').position.clone();
      this.blend = 1;
    }
    this.motion = motion; this.t = 0; this.speed = speed; this.loop = loop; this.onEnd = onEnd;
  }

  q(bone, f0, f1, a) {
    const g = this.motion.vrm.global[bone];
    if (!g) return null;
    const q = new THREE.Quaternion().slerpQuaternions(new THREE.Quaternion().fromArray(g[f0]), new THREE.Quaternion().fromArray(g[f1]), a);
    if (this.isVrm0) { q.x = -q.x; q.z = -q.z; }
    return q;
  }

  pose() {
    const vrm = this.vrm, v = this.motion.vrm, n = v.frames;
    const ft = Math.min(this.t * v.fps, n - 1), f0 = Math.floor(ft), f1 = Math.min(f0 + 1, n - 1), a = ft - f0;
    const eff = {}, tmp = new THREE.Quaternion();
    for (const bone of ORDER) {
      const node = vrm.humanoid.getNormalizedBoneNode(bone);
      let p = PARENT[bone];
      while (p && !vrm.humanoid.getNormalizedBoneNode(p)) p = PARENT[p];
      const parentG = p ? eff[p] : new THREE.Quaternion();
      eff[bone] = this.q(bone, f0, f1, a) || parentG.clone();
      if (node) {
        node.quaternion.copy(tmp.copy(parentG).invert().multiply(eff[bone]));
        if (this.blend > 0 && this.prev[bone]) node.quaternion.slerp(this.prev[bone], this.blend);
      }
    }
    const s = this.hipsY / v.hips_rest_height, h0 = v.hips[f0], h1 = v.hips[f1];
    let x = (h0[0] + (h1[0] - h0[0]) * a) * s, z = (h0[2] + (h1[2] - h0[2]) * a) * s;
    const y = (h0[1] + (h1[1] - h0[1]) * a) * s;
    if (this.isVrm0) { x = -x; z = -z; }
    if (this.inPlace) { x = 0; z = 0; }
    const hips = vrm.humanoid.getNormalizedBoneNode('hips');
    hips.position.set(this.hipsRest.x + x + this.offset.x, this.hipsRest.y + (y - this.hipsY), this.hipsRest.z + z + this.offset.z);
    if (this.blend > 0 && this.prevHips) hips.position.lerp(this.prevHips, this.blend);
    vrm.scene.updateMatrixWorld(true);
    if (!this.snap) { this.groundOff *= 0.8; hips.position.y += this.groundOff; return; }
    let low = Infinity;
    for (const b of CONTACTS) { const nd = vrm.humanoid.getNormalizedBoneNode(b); if (nd) low = Math.min(low, nd.getWorldPosition(this.v).y - this.root.position.y); }
    const grounded = v.ground ? v.ground[f0] : 1;
    const want = grounded ? 0.035 - low : Math.max(0, 0.035 - low);
    this.groundOff += (want - this.groundOff) * 0.35;
    hips.position.y += this.groundOff;
  }

  update(dt) {
    if (!this.vrm) return;
    this.life += dt;
    if (this.motion) {
      this.t += dt * this.speed;
      const d = this.motion.duration_s;
      if (this.t >= d) {
        if (this.loop) this.t %= d;
        else { this.t = d - 1e-3; const cb = this.onEnd; this.onEnd = null; cb?.(); }
      }
      this.blend = Math.max(0, this.blend - dt / 0.25);
      this.pose();
    }
    const em = this.vrm.expressionManager;
    this.blinkIn -= dt;
    if (this.blinkIn <= 0) { this.blinkT = 0; this.blinkIn = 2 + Math.random() * 4; }
    if (this.blinkT >= 0) { this.blinkT += dt; em?.setValue('blink', Math.sin(Math.min(this.blinkT / 0.15, 1) * Math.PI)); if (this.blinkT > 0.15) this.blinkT = -1; }
    if (this.vrm.lookAt && this.lookTarget) this.vrm.lookAt.target = this.lookTarget;
    this.vrm.update(dt);
  }

  bonePos(name) { const n = this.vrm?.humanoid.getNormalizedBoneNode(name); return n ? n.getWorldPosition(new THREE.Vector3()) : null; }
}
