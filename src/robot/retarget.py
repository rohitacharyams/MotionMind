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
        lo, hi = self.m.jnt_range[hinge].T
        lim = self.m.jnt_limited[hinge].astype(bool)
        self.lo = np.where(lim, lo + target.limit_margin, -np.inf)
        self.hi = np.where(lim, hi - target.limit_margin, np.inf)
        self.joint_names = [self.m.joint(i).name for i in hinge]
        mujoco.mj_forward(self.m, self.d)
        self.robot_pelvis_h = self.d.xpos[self.bids[target.root_body]][2]

    def _targets(self, H: np.ndarray, s: float) -> dict[str, np.ndarray]:
        pel = H[SMPL["pelvis"]]
        root = np.array([pel[0] * s, pel[1] * s, pel[2] * s])
        return {b: root + s * (H[j] - pel) for b, (j, _) in self.t.body_map.items()}

    def solve(self, joints_yup: np.ndarray, iters: int = 12, damping: float = 1e-2) -> np.ndarray:
        """(T,22,3) SMPL joints -> (T, nq) robot qpos."""
        H = human_to_zup(joints_yup)
        human_pelvis_h = np.median(H[:, SMPL["pelvis"], 2])
        s = self.robot_pelvis_h / human_pelvis_h
        m, d, nv = self.m, self.d, self.m.nv
        q = m.qpos0.copy()
        out = np.zeros((len(H), m.nq))
        Jp = np.zeros((3, nv))
        for t in range(len(H)):
            tgt = self._targets(H[t], s)
            if t == 0:
                q[:3] = tgt[self.t.root_body]
            for _ in range(iters):
                d.qpos[:] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                A = self.t.posture_reg * np.eye(nv)
                b = np.zeros(nv)
                b[6:] = self.t.posture_reg * (m.qpos0[7:] - q[7:])
                for body, (_, w) in self.t.body_map.items():
                    bid = self.bids[body]
                    mujoco.mj_jacBody(m, d, Jp, None, bid)
                    e = tgt[body] - d.xpos[bid]
                    A += w * Jp.T @ Jp
                    b += w * Jp.T @ e
                dq = np.linalg.solve(A + damping * np.eye(nv), b)
                mujoco.mj_integratePos(m, q, dq, 1.0)
                q[self.qadr] = np.clip(q[self.qadr], self.lo, self.hi)
            out[t] = q
        # put the lowest foot point of the clip on the floor
        out[:, 2] -= np.percentile(self.foot_heights(out).min(1), 5)
        return out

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
                z = []
                for g in gs:
                    c, ax, (r, hl) = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)[:, 2], m.geom_size[g][:2]
                    z.append(min(c[2] + hl * ax[2], c[2] - hl * ax[2]) - r)
                res[t, k] = min(z)
        return res
