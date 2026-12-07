"""Robot physics-safety gate: deterministic checks a retargeted clip must pass
before it is used as training data or sent to hardware.

Kinematic checks only (no actuator model): this certifies the reference
trajectory is feasible to *attempt*, not that a controller can track it.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .retarget import Retargeter

GATES = dict(
    joint_limit_violations=0,        # frames x joints outside the hard range
    max_joint_speed_ratio=1.0,       # peak |qdot| / robot speed limit
    max_floor_penetration_cm=2.0,
    max_self_penetration_cm=1.0,
    max_foot_slide_cm_per_s=10.0,    # planted-foot horizontal speed
    min_zmp_support_ratio=0.90,      # frames whose ZMP lies inside the support hull
)
PLANTED_M = 0.02                     # sole within 2 cm of the floor = in contact
G = 9.81


def _inside(p, poly, margin=0.03):
    from scipy.spatial import ConvexHull
    if len(poly) < 3:
        return np.linalg.norm(p - poly.mean(0)) < 0.12
    hull = ConvexHull(poly)
    return all(eq[:2] @ p + eq[2] <= margin for eq in hull.equations)


def source_check(joints_yup: np.ndarray, fps: float) -> dict:
    """Is the HUMAN input itself physically plausible? Run before blaming the retarget.

    Approximate CoM = mean of the 22 joints; support = planted ankle/toe points (6 cm pad),
    plus wrists and knees when they are on the floor. Returns the fraction of supported frames
    whose ZMP lies inside that support, and the 95th-percentile planted-foot slide.
    """
    from scipy.signal import savgol_filter
    from .retarget import SMPL, human_to_zup
    H = human_to_zup(joints_yup)
    if len(H) >= 9:
        H = savgol_filter(H, 9, 2, axis=0)
    c = Retargeter.human_contacts(H, fps)
    floor = np.percentile(H[:, [SMPL["l_foot"], SMPL["r_foot"]], 2].min(1), 5)
    com = H.mean(1)
    acc = savgol_filter(com, min(15, len(H) // 2 * 2 - 1), 2, deriv=2, delta=1 / fps, axis=0) if len(H) >= 9 else np.zeros_like(com)
    zmp = com[:, :2] - (com[:, 2:3] - floor) / G * acc[:, :2]
    pad = np.array([[.06, 0], [-.06, 0], [0, .06], [0, -.06]])
    ok, n, slide = 0, 0, []
    feet = ((SMPL["l_ankle"], SMPL["l_foot"]), (SMPL["r_ankle"], SMPL["r_foot"]))
    for t in range(len(H)):
        pts = [H[t, j, :2] + p for k, pair in enumerate(feet) if c[t, k] for j in pair for p in pad]
        for j in (SMPL["l_wrist"], SMPL["r_wrist"], SMPL["l_knee"], SMPL["r_knee"]):
            if H[t, j, 2] - floor < 0.08:
                pts += [H[t, j, :2] + p for p in pad]
        if t and c[t].any():
            for k, (_, f) in enumerate(feet):
                if c[t, k] and c[t - 1, k]:
                    slide.append(np.linalg.norm(H[t, f, :2] - H[t - 1, f, :2]) * fps)
        if len(pts) >= 3:
            n += 1
            ok += _inside(zmp[t], np.array(pts))
    return dict(human_zmp_support_ratio=round(ok / max(n, 1), 3),
                human_foot_slide_cm_per_s=round(float(np.percentile(slide, 95)) * 100 if slide else 0.0, 1))


def diagnose(gate: dict, src: dict) -> str:
    """Who is to blame for a failure: the input motion or the retargeting?"""
    if gate["passed"]:
        return "ok"
    bad_src = src["human_zmp_support_ratio"] < GATES["min_zmp_support_ratio"] or \
        src["human_foot_slide_cm_per_s"] > 3 * GATES["max_foot_slide_cm_per_s"]
    return "source" if bad_src else "retarget"


def check(rt: Retargeter, Q: np.ndarray, fps: float) -> dict:
    m, d = rt.m, rt.d
    hq = Q[:, rt.qadr]
    lo, hi = m.jnt_range[[m.joint(n).id for n in rt.joint_names]].T
    viol = int(((hq < lo - 1e-6) | (hq > hi + 1e-6)).sum())
    qd = np.abs(np.diff(hq, axis=0)) * fps
    speed_ratio = float(qd.max() / rt.t.max_joint_speed) if len(qd) else 0.0

    feet = rt.foot_heights(Q)
    low = np.array([rt.lowest_point(q) for q in Q])
    floor_pen = float(max(0.0, -min(feet.min(), low.min())) * 100)

    foot_ids = [m.body(b).id for b in rt.t.foot_bodies]
    floor_g = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
    # geom pairs that already touch in the neutral pose are modelling overlaps, not motion errors
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    rest_pairs = {frozenset((c.geom1, c.geom2)) for c in d.contact[:d.ncon] if c.dist < 0}
    self_pen, slide, zmp_ok = 0.0, [], 0
    prev_xy = None
    com = np.zeros((len(Q), 3))
    support = []
    for t, q in enumerate(Q):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            if c.geom1 in floor_g or c.geom2 in floor_g or frozenset((c.geom1, c.geom2)) in rest_pairs:
                continue
            self_pen = max(self_pen, -c.dist)
        xy = np.array([d.xpos[b][:2] for b in foot_ids])
        planted = feet[t] < PLANTED_M
        if prev_xy is not None:
            for k in range(2):
                if planted[k] and feet[t - 1, k] < PLANTED_M and feet[t, k] <= feet[t - 1, k] + 0.003:
                    slide.append(np.linalg.norm(xy[k] - prev_xy[k]) * fps)
        prev_xy = xy
        # support polygon: end points of every planted foot collision capsule
        pts = []
        for k, b in enumerate(foot_ids):
            if not planted[k]:
                continue
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == b and m.geom_contype[g]:
                    c, ax = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)[:, 2]
                    hl = m.geom_size[g][1] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
                    pts += [(c + hl * ax)[:2], (c - hl * ax)[:2]]
        support.append(pts)
        # hands, knees, etc. touching the floor also carry weight (pushup, plank, kneeling)
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b in foot_ids or not m.geom_contype[g] or g in floor_g:
                continue
            if d.geom_xpos[g][2] - m.geom_rbound[g] < PLANTED_M:
                support[-1].append(d.geom_xpos[g][:2].copy())
        com[t] = d.subtree_com[0]

    # Zero-moment point (cart-table model): dynamic balance, so walking can pass
    from scipy.signal import savgol_filter
    acc = savgol_filter(com, 15, 2, deriv=2, delta=1 / fps, axis=0) if len(Q) >= 15 else np.zeros_like(com)
    zmp = com[:, :2] - (com[:, 2:3] / G) * acc[:, :2]
    # frames with no contact at all (jumps, flight) can't be judged by ZMP; score only supported frames
    judged = [t for t, pts in enumerate(support) if pts]
    for t in judged:
        zmp_ok += _inside(zmp[t], np.array(support[t]))

    metrics = dict(
        frames=len(Q), fps=fps,
        joint_limit_violations=viol,
        max_joint_speed_ratio=round(speed_ratio, 3),
        max_floor_penetration_cm=round(floor_pen, 2),
        max_self_penetration_cm=round(self_pen * 100, 2),
        max_foot_slide_cm_per_s=round(float(np.percentile(slide, 95)) * 100 if slide else 0.0, 1),
        min_zmp_support_ratio=round(zmp_ok / max(1, len(judged)), 3),
    )
    fails = []
    for k, lim in GATES.items():
        v = metrics[k]
        if (v < lim) if k.startswith("min_") else (v > lim):
            fails.append(k)
    return dict(robot=rt.t.name, passed=not fails, failed=fails, metrics=metrics, limits=GATES,
                note="kinematic gate; dynamics/controller tracking not yet verified")
