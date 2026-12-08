"""Retarget SMPL-22 human joints onto any MuJoCo (MJCF) robot with weighted
damped-least-squares IK that respects the robot's own joint limits.

The robot is described by a `RobotTarget`: the MJCF path plus a map from robot
body names to SMPL joint indices. Adding a new robot = a new RobotTarget, no
code changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# SMPL 22-joint layout (Y-up, metres), as produced by GVHMR / retarget_smpl.py.
SMPL = dict(pelvis=0, l_hip=1, r_hip=2, spine1=3, l_knee=4, r_knee=5, spine2=6, l_ankle=7,
            r_ankle=8, spine3=9, l_foot=10, r_foot=11, neck=12, l_collar=13, r_collar=14,
            head=15, l_shoulder=16, r_shoulder=17, l_elbow=18, r_elbow=19, l_wrist=20,
            r_wrist=21)


@dataclass
class RobotTarget:
    name: str
    mjcf: Path
    root_body: str
    # robot body -> (SMPL joint index, IK weight)
    body_map: dict[str, tuple[int, float]]
    foot_bodies: tuple[str, str]
    max_joint_speed: float = 20.0          # rad/s, conservative actuator limit
    limit_margin: float = 0.02             # rad kept away from hard stops
    posture_reg: float = 1e-3              # pulls toward the neutral pose
    max_stride: float = 0.45               # m, longest comfortable foot-to-foot distance
    # solver knobs (the auto-fix loop in scripts/robot/autofix.py searches over these)
    swing_clear: float = 0.05              # m, swing-foot ankle clearance above contact height
    w_floor: float = 80.0                  # weight pushing any body part out of the floor
    w_balance: float = 25.0                # weight pulling the CoM over planted feet (static phases)
    w_smooth_joint: float = 0.1            # frame-to-frame joint smoothness
    w_smooth_root: float = 2.0             # frame-to-frame pelvis smoothness
    w_swing_level: float = 20.0            # keep the swing sole level
    extra: dict = field(default_factory=dict)


G1 = RobotTarget(
    name="unitree_g1_29dof",
    mjcf=ROOT / "tools/kimodo/kimodo/assets/skeletons/g1skel34/xml/g1.xml",
    root_body="pelvis",
    body_map={
        "pelvis": (SMPL["pelvis"], 4.0),
        "left_hip_roll_link": (SMPL["l_hip"], 1.0), "right_hip_roll_link": (SMPL["r_hip"], 1.0),
        "left_knee_link": (SMPL["l_knee"], 2.0), "right_knee_link": (SMPL["r_knee"], 2.0),
        "left_ankle_roll_link": (SMPL["l_ankle"], 3.0), "right_ankle_roll_link": (SMPL["r_ankle"], 3.0),
        "torso_link": (SMPL["spine3"], 1.5),
        "left_shoulder_roll_link": (SMPL["l_shoulder"], 1.0),
        "right_shoulder_roll_link": (SMPL["r_shoulder"], 1.0),
        "left_elbow_link": (SMPL["l_elbow"], 2.0), "right_elbow_link": (SMPL["r_elbow"], 2.0),
        "left_wrist_yaw_link": (SMPL["l_wrist"], 2.5), "right_wrist_yaw_link": (SMPL["r_wrist"], 2.5),
    },
    foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
)
TARGETS = {"g1": G1}

# GMR's own G1 model (29 dof + toe links), used to check GMR output on the exact robot it was solved for
_GMR_XML = ROOT / "tools/ext/GMR/assets/unitree_g1/g1_mocap_29dof.xml"
if _GMR_XML.exists():
    TARGETS["g1_gmr"] = RobotTarget(name="unitree_g1_29dof (GMR model)", mjcf=_GMR_XML, root_body="pelvis",
                                    body_map=G1.body_map, foot_bodies=G1.foot_bodies)

# Kimodo SOMA77 joint name for each SMPL-22 slot
_SOMA_FOR_SMPL = ["Hips", "LeftLeg", "RightLeg", "Spine1", "LeftShin", "RightShin", "Spine2",
                  "LeftFoot", "RightFoot", "Chest", "LeftToeBase", "RightToeBase", "Neck1",
                  "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm", "LeftForeArm",
                  "RightForeArm", "LeftHand", "RightHand"]


def load_joints(path: str | Path) -> tuple[np.ndarray, float]:
    """Load a clip as (T,22,3) SMPL-order Y-up joints + fps.
    Accepts GVHMR/SMPL npz (key 'j') or Kimodo SOMA77 npz (key 'posed_joints')."""
    z = np.load(path, allow_pickle=True)
    fps = float(z["fps"]) if "fps" in z.files else 30.0
    if "j" in z.files:
        return z["j"].astype(np.float64), fps
    from src.skill.skeletons import SOMA77_NAMES
    idx = [SOMA77_NAMES.index(n) for n in _SOMA_FOR_SMPL]
    return z["posed_joints"][:, idx].astype(np.float64), fps


def _box_solve(A: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """min 0.5 x'Ax - b'x  s.t. lo <= x <= hi  (active set; A is SPD).
    Joints that hit a limit are frozen there and the rest re-solve, so the
    high-priority tasks (planted feet) are met with the remaining joints."""
    free = np.ones(len(b), bool)
    x = np.zeros(len(b))
    for _ in range(8):
        fx = ~free
        x[free] = np.linalg.solve(A[np.ix_(free, free)], b[free] - A[np.ix_(free, fx)] @ x[fx])
        viol = free & ((x < lo) | (x > hi))
        if not viol.any():
            break
        x[viol] = np.clip(x[viol], lo[viol], hi[viol])
        free &= ~viol
    return np.clip(x, lo, hi)


def human_to_zup(j: np.ndarray) -> np.ndarray:
    """SMPL Y-up -> MuJoCo Z-up, floor at z=0, facing +X (robot convention)."""
    p = np.stack([j[..., 0], -j[..., 2], j[..., 1]], -1).astype(np.float64)   # rot +90 about X
    p[..., 2] -= np.percentile(p[:, [SMPL["l_foot"], SMPL["r_foot"], SMPL["l_ankle"], SMPL["r_ankle"]], 2].min(1), 5)
    # yaw so the first frame's hip axis (left - right) points along +Y
    lr = p[0, SMPL["l_hip"], :2] - p[0, SMPL["r_hip"], :2]
    a = np.pi / 2 - np.arctan2(lr[1], lr[0])
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    p = p @ R.T
    p[..., :2] -= p[0, SMPL["pelvis"], :2]
    return p


class Retargeter:
    def __init__(self, target: RobotTarget):
        self.t = target
        self.m = mujoco.MjModel.from_xml_path(str(target.mjcf))
        self.d = mujoco.MjData(self.m)
        self.bids = {b: self.m.body(b).id for b in target.body_map}
        hinge = [i for i in range(self.m.njnt) if self.m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
        self.qadr = np.array([self.m.jnt_qposadr[i] for i in hinge])
        self.dadr = np.array([self.m.jnt_dofadr[i] for i in hinge])
        lo, hi = self.m.jnt_range[hinge].T
        lim = self.m.jnt_limited[hinge].astype(bool)
        self.lo = np.where(lim, lo + target.limit_margin, -np.inf)
        self.hi = np.where(lim, hi - target.limit_margin, np.inf)
        self.joint_names = [self.m.joint(i).name for i in hinge]
        mujoco.mj_forward(self.m, self.d)
        self.robot_pelvis_h = self.d.xpos[self.bids[target.root_body]][2]
        bx = lambda n: self.d.xpos[self.m.body(n).id]
        self.robot_leg = np.linalg.norm(bx("left_hip_roll_link") - bx("left_knee_link")) + \
            np.linalg.norm(bx("left_knee_link") - bx("left_ankle_roll_link"))
        self.foot_ids = [self.m.body(b).id for b in target.foot_bodies]
        # ankle-body height when the sole rests on the floor
        sole = self.foot_heights(self.m.qpos0[None])[0]
        self.ankle_h = np.array([self.d.xpos[b][2] for b in self.foot_ids]) - sole
        # sole centre in each foot's body frame (balance target)
        self.sole_off = []
        for b in self.foot_ids:
            gs = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == b and self.m.geom_contype[g]]
            R = self.d.xmat[b].reshape(3, 3)
            self.sole_off.append(R.T @ (np.mean([self.d.geom_xpos[g] for g in gs], 0) - self.d.xpos[b]))
        # geom pairs already touching in the neutral pose are model overlaps, not collisions
        self.floor_g = {g for g in range(self.m.ngeom) if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE}
        self.d.qpos[:] = self.m.qpos0
        mujoco.mj_forward(self.m, self.d)
        self.rest_pairs = {frozenset((c.geom1, c.geom2)) for c in self.d.contact[:self.d.ncon]}
        # report contacts 2 cm early so the IK can steer limbs apart before they touch
        self.m.geom_margin[:] = np.maximum(self.m.geom_margin, 0.01)

    def _targets(self, H: np.ndarray, s: float) -> dict[str, np.ndarray]:
        pel = H[SMPL["pelvis"]]
        root = np.array([pel[0] * s, pel[1] * s, pel[2] * s])
        return {b: root + s * (H[j] - pel) for b, (j, _) in self.t.body_map.items()}

    @staticmethod
    def human_contacts(H: np.ndarray, fps: float) -> np.ndarray:
        """(T,2) bool: is each human foot planted (low and nearly still)?"""
        from scipy.ndimage import median_filter
        c = np.zeros((len(H), 2), bool)
        for k, (a, f) in enumerate(((SMPL["l_ankle"], SMPL["l_foot"]), (SMPL["r_ankle"], SMPL["r_foot"]))):
            h = np.minimum(H[:, a, 2], H[:, f, 2])
            v = np.r_[0, np.linalg.norm(np.diff(H[:, f, :2], axis=0), axis=1) * fps]
            c[:, k] = (h < np.percentile(h, 5) + 0.05) & (v < 0.6)
            c[:, k] = median_filter(c[:, k].astype(np.uint8), size=5).astype(bool)
        return c

    def solve(self, joints_yup: np.ndarray, fps: float = 30.0, iters: int = 25,
              damping: float = 1e-2, balance: bool = True) -> np.ndarray:
        """(T,22,3) SMPL joints -> (T, nq) robot qpos.

        Beyond plain position IK: planted feet are locked flat on the floor, the
        CoM is pulled over the planted feet, self-collisions are pushed apart,
        and joint speeds are clamped to the robot's limit.
        """
        from scipy.signal import savgol_filter
        H = human_to_zup(joints_yup)
        if len(H) >= 9:
            H = savgol_filter(H, 9, 2, axis=0)            # remove pose-estimator jitter
        contact = self.human_contacts(H, fps)
        # touch down a little early: the foot stops moving sideways while it is still above
        # the floor, instead of skidding in during the last centimetres of the swing
        early = contact.copy()
        for k in range(2):
            starts = np.flatnonzero(contact[1:, k] & ~contact[:-1, k]) + 1
            for st in starts:
                early[max(0, st - 2):st, k] = True
        contact = early
        # static CoM-over-feet balance only makes sense when the body is not travelling;
        # in walking the CoM legitimately leaves the stance foot (dynamic balance, ZMP)
        pv = np.r_[0, np.linalg.norm(np.diff(H[:, SMPL["pelvis"], :2], axis=0), axis=1) * fps]
        static = pv < 0.25
        # floor poses (pushup, plank, crawling): the body is horizontal, feet rest on toes, so the
        # standing-foot model (flat sole at ankle height) is wrong. Release the feet and rely on the
        # generic floor non-penetration term instead.
        tilt = H[:, SMPL["spine3"], 2] - H[:, SMPL["pelvis"], 2]
        prone = tilt < 0.12
        toe = contact & prone[:, None]          # feet resting on the toes: pin xy, leave height/angle free
        contact = contact & ~prone[:, None]
        toe_lock: list[np.ndarray | None] = [None, None]
        lift = [0, 0]                           # frames left in the vertical lift-off phase
        last_lock: list[np.ndarray | None] = [None, None]
        human_leg = np.median(np.linalg.norm(H[:, SMPL["l_hip"]] - H[:, SMPL["l_knee"]], axis=1)
                              + np.linalg.norm(H[:, SMPL["l_knee"]] - H[:, SMPL["l_ankle"]], axis=1))
        s = self.robot_leg / human_leg      # limb lengths don't change with pose (pelvis height does)
        m, d, nv = self.m, self.d, self.m.nv
        q = m.qpos0.copy()
        out = np.zeros((len(H), m.nq))
        Jp, Jr = np.zeros((3, nv)), np.zeros((3, nv))
        Jc1, Jc2 = np.zeros((3, nv)), np.zeros((3, nv))
        up = np.array([0.0, 0.0, 1.0])
        lock: list[np.ndarray | None] = [None, None]
        since = [0, 0]             # frame each lock started; the oldest lock anchors the body
        off = np.zeros(3)          # xy shift that keeps the human targets anchored to the robot's own footholds
        max_step = self.t.max_joint_speed * 0.9 / fps
        for t in range(len(H)):
            tgt = self._targets(H[t], s)
            if t == 0:
                q[:3] = tgt[self.t.root_body]
                # start from the human's body orientation (prone, kneeling, ...), not standing upright
                z = H[0, SMPL["spine3"]] - H[0, SMPL["pelvis"]]
                z /= np.linalg.norm(z) + 1e-9
                y = H[0, SMPL["l_hip"]] - H[0, SMPL["r_hip"]]
                y -= z * (y @ z)
                y /= np.linalg.norm(y) + 1e-9
                Rm = np.stack([np.cross(y, z), y, z], 1)
                mujoco.mju_mat2Quat(q[3:7], Rm.flatten())
            # re-anchor: a robot stride is not a scaled human stride, so express the body relative
            # to the foot that has been planted longest instead of to the human's world position
            held = [k for k in range(2) if lock[k] is not None and contact[t, k]]
            if held:
                k0 = min(held, key=lambda k: since[k])
                want = lock[k0][:2] - tgt[self.t.foot_bodies[k0]][:2]
                off[:2] += 0.15 * (want - off[:2])     # low-pass: no whole-body jump at hand-over
            for b in tgt:
                tgt[b] = tgt[b] + off
            for k, fb in enumerate(self.t.foot_bodies):
                if contact[t, k]:
                    if lock[k] is None:
                        p = tgt[fb][:2].copy()
                        o = lock[1 - k]
                        if o is not None:   # a human stride can exceed the robot's reach: shorten it
                            dv = p - o[:2]
                            n = np.linalg.norm(dv)
                            if n > self.t.max_stride:
                                p = o[:2] + dv * self.t.max_stride / n
                        lock[k], since[k] = np.r_[p, self.ankle_h[k]], t
                    tgt[fb] = lock[k]
                else:
                    if lock[k] is not None:
                        last_lock[k], lift[k] = lock[k].copy(), 2
                    lock[k] = None
                    if toe[t, k]:
                        if toe_lock[k] is None:
                            toe_lock[k] = tgt[fb][:2].copy()
                        tgt[fb][:2] = toe_lock[k]
                        continue
                    toe_lock[k] = None
                    if lift[k] > 0:                     # leave the floor vertically, then swing
                        tgt[fb] = np.r_[last_lock[k][:2], self.ankle_h[k] + 0.05 * (3 - lift[k]) / 2]
                        lift[k] -= 1
                        continue
                    tgt[fb][2] = max(tgt[fb][2], self.ankle_h[k] + self.t.swing_clear)   # swing-foot clearance
            q_prev = q.copy()
            for _ in range(iters * 8 if t == 0 else iters):
                d.qpos[:] = q
                mujoco.mj_fwdPosition(m, d)
                A = self.t.posture_reg * np.eye(nv)
                b = np.zeros(nv)
                b[6:] = self.t.posture_reg * (m.qpos0[7:] - q[7:])
                for body, (_, w) in self.t.body_map.items():
                    bid = self.bids[body]
                    mujoco.mj_jacBody(m, d, Jp, Jr, bid)
                    k = self.t.foot_bodies.index(body) if body in self.t.foot_bodies else -1
                    if k >= 0 and toe[t, k]:
                        w *= 15.0
                    if k >= 0 and contact[t, k]:
                        w *= 15.0
                        ez = np.cross(d.xmat[bid].reshape(3, 3)[:, 2], up)   # keep sole flat
                        A += w * Jr.T @ Jr
                        b += w * Jr.T @ ez
                    elif k >= 0 and not toe[t, k] and not prone[t] and d.xpos[bid][2] < self.ankle_h[k] + 0.12:
                        # swing: keep the sole near level so the toe/heel can't scrape the floor
                        ez = np.cross(d.xmat[bid].reshape(3, 3)[:, 2], up)
                        A += self.t.w_swing_level * Jr.T @ Jr
                        b += self.t.w_swing_level * Jr.T @ ez
                    e = tgt[body] - d.xpos[bid]
                    A += w * Jp.T @ Jp
                    b += w * Jp.T @ e
                    if k >= 0 and not contact[t, k] and d.xpos[bid][2] < self.ankle_h[k] + 0.045:
                        jz = Jp[2]                      # unplanted foot near the floor: lift it hard
                        A += 300.0 * np.outer(jz, jz)
                        b += 300.0 * jz * (self.ankle_h[k] + 0.05 - d.xpos[bid][2])
                planted = [(d.xpos[self.foot_ids[k]] + d.xmat[self.foot_ids[k]].reshape(3, 3) @ self.sole_off[k])[:2]
                           for k in range(2) if contact[t, k]]
                if balance and planted and static[t]:
                    mujoco.mj_jacSubtreeCom(m, d, Jp, 0)
                    e = np.r_[np.mean(planted, 0) - d.subtree_com[0][:2], 0.0]
                    Jxy = Jp.copy()
                    Jxy[2] = 0
                    A += self.t.w_balance * Jxy.T @ Jxy
                    b += self.t.w_balance * Jxy.T @ e
                for c in d.contact[:d.ncon]:
                    fl = c.geom1 in self.floor_g or c.geom2 in self.floor_g
                    if fl and c.dist < 0:      # any body part below the floor (hands, knees, feet): push it up
                        body = m.geom_bodyid[c.geom2 if c.geom1 in self.floor_g else c.geom1]
                        mujoco.mj_jac(m, d, Jc1, None, c.pos, body)
                        jz = Jc1[2]
                        A += self.t.w_floor * np.outer(jz, jz)
                        b += self.t.w_floor * jz * (-c.dist)
                        continue
                    if c.dist > 0.02 or fl or frozenset((c.geom1, c.geom2)) in self.rest_pairs:
                        continue
                    n = c.frame[:3]
                    mujoco.mj_jac(m, d, Jc1, None, c.pos, m.geom_bodyid[c.geom1])
                    mujoco.mj_jac(m, d, Jc2, None, c.pos, m.geom_bodyid[c.geom2])
                    jn = n @ (Jc2 - Jc1)
                    A += 60.0 * np.outer(jn, jn)
                    b += 60.0 * jn * (0.02 - c.dist)
                A += damping * np.eye(nv)
                if t > 0:   # temporal smoothness: prefer the previous frame's solution (kills IK chatter)
                    A[self.dadr, self.dadr] += self.t.w_smooth_joint
                    b[self.dadr] += self.t.w_smooth_joint * (q_prev[self.qadr] - q[self.qadr])
                    # root too: pelvis height/orientation must not chatter frame to frame
                    dr = np.zeros(6)
                    mujoco.mj_differentiatePos(m, dr_full := np.zeros(nv), 1.0, q, q_prev)
                    dr = dr_full[:6]
                    A[np.arange(6), np.arange(6)] += self.t.w_smooth_root
                    b[:6] += self.t.w_smooth_root * dr
                dlo = np.full(nv, -np.inf)
                dhi = np.full(nv, np.inf)
                dlo[self.dadr] = self.lo - q[self.qadr]
                dhi[self.dadr] = self.hi - q[self.qadr]
                if t > 0:   # joint speed limit is a constraint of the solve, so locked feet stay locked
                    dlo[self.dadr] = np.maximum(dlo[self.dadr], q_prev[self.qadr] - max_step - q[self.qadr])
                    dhi[self.dadr] = np.minimum(dhi[self.dadr], q_prev[self.qadr] + max_step - q[self.qadr])
                dq = _box_solve(A, b, dlo, dhi)
                mujoco.mj_integratePos(m, q, dq, 1.0)
                q[self.qadr] = np.clip(q[self.qadr], self.lo, self.hi)
            if t > 0:
                q[self.qadr] = q_prev[self.qadr] + np.clip(q[self.qadr] - q_prev[self.qadr], -max_step, max_step)
            out[t] = q
        # ground the clip: soles of planted feet sit on z=0; floor poses rest on their lowest body part
        fh = self.foot_heights(out)
        if prone.mean() > 0.3:
            low = np.array([self.lowest_point(q) for q in out])
            out[:, 2] -= np.percentile(low, 10)
        else:
            out[:, 2] -= np.median(fh[contact]) if contact.any() else np.percentile(fh.min(1), 5)
        return out

    def lowest_point(self, q: np.ndarray) -> float:
        """Lowest point of any collision geom (approximate, via bounding spheres for non-capsules)."""
        m, d = self.m, self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        low = np.inf
        for g in range(m.ngeom):
            if not m.geom_contype[g] or g in self.floor_g:
                continue
            low = min(low, self.geom_bottom(g))
        return low

    def foot_heights(self, Q: np.ndarray) -> np.ndarray:
        """(T,2) lowest collision point of each foot, metres above z=0."""
        m, d = self.m, self.d
        gids = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id and m.geom_contype[g]]
                for b in self.t.foot_bodies]
        res = np.zeros((len(Q), 2))
        for t, q in enumerate(Q):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            for k, gs in enumerate(gids):
                res[t, k] = min(self.geom_bottom(g) for g in gs)
        return res

    def geom_bottom(self, g: int) -> float:
        """World z of the lowest point of geom g (call after kinematics)."""
        m, d = self.m, self.d
        c, R, ty = self.d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_type[g]
        s = m.geom_size[g]
        if ty == mujoco.mjtGeom.mjGEOM_CAPSULE:
            return min(c[2] + s[1] * R[2, 2], c[2] - s[1] * R[2, 2]) - s[0]
        if ty == mujoco.mjtGeom.mjGEOM_SPHERE:
            return c[2] - s[0]
        if ty == mujoco.mjtGeom.mjGEOM_BOX:
            return c[2] - abs(R[2]) @ s
        if ty == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            return c[2] + (v @ R[2]).min()
        return c[2] - m.geom_rbound[g]
