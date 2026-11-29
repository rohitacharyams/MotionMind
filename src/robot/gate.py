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
    min_com_support_ratio=0.90,      # frames with CoM over the support hull
)


def _inside(p, poly, margin=0.03):
    from scipy.spatial import ConvexHull
    if len(poly) < 3:
        return np.linalg.norm(p - poly.mean(0)) < 0.12
    hull = ConvexHull(poly)
    return all(eq[:2] @ p + eq[2] <= margin for eq in hull.equations)


def check(rt: Retargeter, Q: np.ndarray, fps: float) -> dict:
    m, d = rt.m, rt.d
    hq = Q[:, rt.qadr]
    lo, hi = m.jnt_range[[m.joint(n).id for n in rt.joint_names]].T
    viol = int(((hq < lo - 1e-6) | (hq > hi + 1e-6)).sum())
    qd = np.abs(np.diff(hq, axis=0)) * fps
    speed_ratio = float(qd.max() / rt.t.max_joint_speed) if len(qd) else 0.0

    feet = rt.foot_heights(Q)
    floor_pen = float(max(0.0, -feet.min()) * 100)

    foot_ids = [m.body(b).id for b in rt.t.foot_bodies]
    floor_g = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE]
    # geom pairs that already touch in the neutral pose are modelling overlaps, not motion errors
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    rest_pairs = {frozenset((c.geom1, c.geom2)) for c in d.contact[:d.ncon]}
    self_pen, slide, com_ok = 0.0, [], 0
    prev_xy = None
    for t, q in enumerate(Q):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            if c.geom1 in floor_g or c.geom2 in floor_g or frozenset((c.geom1, c.geom2)) in rest_pairs:
                continue
            self_pen = max(self_pen, -c.dist)
        xy = np.array([d.xpos[b][:2] for b in foot_ids])
        planted = feet[t] < 0.03
        if prev_xy is not None:
            for k in range(2):
                if planted[k]:
                    slide.append(np.linalg.norm(xy[k] - prev_xy[k]) * fps)
        prev_xy = xy
        # support polygon from planted foot collision geoms
        pts = [d.geom_xpos[g][:2] for k, b in enumerate(foot_ids) if planted[k]
               for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
        com = d.subtree_com[m.body(rt.t.root_body).id][:2]
        com_ok += bool(pts) and _inside(com, np.array(pts))

    metrics = dict(
        frames=len(Q), fps=fps,
        joint_limit_violations=viol,
        max_joint_speed_ratio=round(speed_ratio, 3),
        max_floor_penetration_cm=round(floor_pen, 2),
        max_self_penetration_cm=round(self_pen * 100, 2),
        max_foot_slide_cm_per_s=round(float(np.percentile(slide, 95)) * 100 if slide else 0.0, 1),
        min_com_support_ratio=round(com_ok / len(Q), 3),
    )
    fails = []
    for k, lim in GATES.items():
        v = metrics[k]
        if (v < lim) if k.startswith("min_") else (v > lim):
            fails.append(k)
    return dict(robot=rt.t.name, passed=not fails, failed=fails, metrics=metrics, limits=GATES,
                note="kinematic gate; dynamics/controller tracking not yet verified")
