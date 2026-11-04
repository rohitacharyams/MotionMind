"""Retarget motions onto VRM humanoid avatars.

Output format (consumed by app/static/app.js via three-vrm normalized bones):
  {"fps": 30, "frames": T, "bones": [...],
   "global": {bone: [[x,y,z,w] * T]},       # world-space rotation delta from T-pose
   "hips": [[x,y,z] * T],                    # metres, y-up, feet on floor at y=0
   "hips_rest_height": h}                    # source rest hip height, for scaling

Convention (verified on Kimodo SOMA output): with identity local rotations the SOMA
skeleton is a T-pose facing +Z with its left on +X and y up - the same rest frame as
VRM 1.0 normalized humanoid bones. So the SOMA global rotation of a joint IS the
world-space delta a VRM normalized bone needs. The client converts globals to locals
against the avatar's own bone hierarchy, so avatars missing optional bones still work.
"""
from __future__ import annotations

import numpy as np

from . import skeletons as sk

SOMA_TO_VRM = {
    "hips": "Hips", "spine": "Spine1", "chest": "Spine2", "upperChest": "Chest",
    "neck": "Neck1", "head": "Head",
}
for _s, _S in (("left", "Left"), ("right", "Right")):
    SOMA_TO_VRM.update({
        f"{_s}Shoulder": f"{_S}Shoulder", f"{_s}UpperArm": f"{_S}Arm",
        f"{_s}LowerArm": f"{_S}ForeArm", f"{_s}Hand": f"{_S}Hand",
        f"{_s}UpperLeg": f"{_S}Leg", f"{_s}LowerLeg": f"{_S}Shin",
        f"{_s}Foot": f"{_S}Foot", f"{_s}Toes": f"{_S}ToeBase",
        f"{_s}ThumbMetacarpal": f"{_S}HandThumb1", f"{_s}ThumbProximal": f"{_S}HandThumb2",
        f"{_s}ThumbDistal": f"{_S}HandThumb3",
    })
    for _f, _F in (("Index", "Index"), ("Middle", "Middle"), ("Ring", "Ring"), ("Little", "Pinky")):
        SOMA_TO_VRM.update({f"{_s}{_f}Proximal": f"{_S}Hand{_F}2",
                            f"{_s}{_f}Intermediate": f"{_S}Hand{_F}3",
                            f"{_s}{_f}Distal": f"{_S}Hand{_F}4"})


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """(...,3,3) rotation matrices -> (...,4) quaternions [x,y,z,w], w >= 0 at frame 0, sign-continuous."""
    m = np.asarray(m, float)
    t = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    q = np.empty(m.shape[:-2] + (4,))
    # robust branch-per-element conversion
    w = np.sqrt(np.clip(1 + t, 0, None)) / 2
    x = np.sqrt(np.clip(1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], 0, None)) / 2
    y = np.sqrt(np.clip(1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], 0, None)) / 2
    z = np.sqrt(np.clip(1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2], 0, None)) / 2
    q[..., 0] = np.copysign(x, m[..., 2, 1] - m[..., 1, 2])
    q[..., 1] = np.copysign(y, m[..., 0, 2] - m[..., 2, 0])
    q[..., 2] = np.copysign(z, m[..., 1, 0] - m[..., 0, 1])
    q[..., 3] = w
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    if q.ndim >= 2:                                    # hemisphere continuity over time (axis 0)
        for i in range(1, q.shape[0]):
            flip = (q[i] * q[i - 1]).sum(-1) < 0
            q[i][flip] *= -1
    return q


def strip_yaw(v: dict, keep_initial: bool = True) -> dict:
    """Remove the turning (rotation about the vertical axis) from a VRM motion: a 'jump with 180 turn'
    becomes a straight jump. Body tilt, bend and limb motion are kept."""
    out = {**v, "global": {}}
    hq = np.asarray(v["global"]["hips"], float)                       # (T,4) x,y,z,w
    fwd = np.stack([2 * (hq[:, 0] * hq[:, 2] + hq[:, 3] * hq[:, 1]), np.zeros(len(hq)),
                    1 - 2 * (hq[:, 0] ** 2 + hq[:, 1] ** 2)], 1)   # hips +z axis in world
    yaw = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))
    if keep_initial:
        yaw = yaw - yaw[0]
    inv = np.stack([np.zeros_like(yaw), np.sin(-yaw / 2), np.zeros_like(yaw), np.cos(-yaw / 2)], 1)

    def qmul(a, b):
        ax, ay, az, aw = a.T
        bx, by, bz, bw = b.T
        return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                         aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], 1)
    for b, q in v["global"].items():
        out["global"][b] = np.round(qmul(inv, np.asarray(q, float)), 5).tolist()
    h = np.asarray(v["hips"], float)
    h[:, [0, 2]] -= h[0, [0, 2]]
    out["hips"] = np.round(h, 4).tolist()
    return out


def soma_rest_hip_height(posed_joints: np.ndarray, global_rots: np.ndarray) -> float:
    """Rebuild the T-pose from constant parent-frame offsets and return hip height above the toes."""
    idx = {n: i for i, n in enumerate(sk.SOMA77_NAMES)}
    rest = {"Hips": np.zeros(3)}
    for c, p in sk.SOMA77:
        if p is None:
            continue
        off = np.einsum("ji,j->i", global_rots[0, idx[p]], posed_joints[0, idx[c]] - posed_joints[0, idx[p]])
        rest[c] = rest[p] + off
    low = min(rest[n][1] for n in ("LeftToeEnd", "RightToeEnd", "LeftFoot", "RightFoot"))
    return float(-low)


def kimodo_to_vrm(npz_path: str, fps: float = 30.0) -> dict:
    with np.load(npz_path, allow_pickle=False) as z:
        G = np.asarray(z["global_rot_mats"], float)
        P = np.asarray(z["posed_joints"], float)
        FC = np.asarray(z["foot_contacts"]) > 0.5 if "foot_contacts" in z else None
    if G.ndim == 5:
        G, P = G[0], P[0]
    if FC is not None and FC.ndim == 3:
        FC = FC[0]
    idx = {n: i for i, n in enumerate(sk.SOMA77_NAMES)}
    feet = [idx[n] for n in ("LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot", "RightToeBase", "RightToeEnd")]
    floor = float(np.percentile(P[:, feet, 1].min(1), 5))   # from the feet: generated hands can dip below the floor
    hips = P[:, idx["Hips"]].copy()
    hips[:, 1] -= floor
    hips[:, [0, 2]] -= hips[0, [0, 2]]
    other = [i for i in range(P.shape[1]) if i not in feet]
    body_down = (P[:, other, 1].min(1) - floor) < 0.06          # hands/knees/hips on the floor (push-up, cartwheel)
    feet_down = FC.any(1) if FC is not None else (P[:, feet, 1].min(1) - floor) < 0.04
    feet_down |= (P[:, feet, 1].min(1) - floor) < 0.025          # contact labels can miss a planted foot
    ground = body_down | feet_down
    return {"fps": fps, "frames": int(len(G)), "bones": list(SOMA_TO_VRM),
            "global": {b: np.round(mat_to_quat(G[:, idx[s]]), 5).tolist() for b, s in SOMA_TO_VRM.items()},
            "hips": np.round(hips, 4).tolist(), "ground": ground.astype(int).tolist(),
            "hips_rest_height": round(soma_rest_hip_height(P, G), 4)}


# ---------------- video (14-joint body) -> VRM ----------------

def _frame(x: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Rotation whose columns are (x, y, z) built from a left-pointing x and an up hint."""
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    y = up - (up * x).sum(-1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=-1, keepdims=True)
    z = np.cross(x, y)
    return np.stack([x, y, z], -1)


def _arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(...,3,3) shortest rotation taking unit a to unit b."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    v = np.cross(a, b)
    c = (a * b).sum(-1)
    vx = np.zeros(a.shape[:-1] + (3, 3))
    vx[..., 0, 1], vx[..., 0, 2] = -v[..., 2], v[..., 1]
    vx[..., 1, 0], vx[..., 1, 2] = v[..., 2], -v[..., 0]
    vx[..., 2, 0], vx[..., 2, 1] = -v[..., 1], v[..., 0]
    k = (1.0 / np.clip(1 + c, 1e-6, None))[..., None, None]
    return np.eye(3) + vx + vx @ vx * k


def body_to_vrm(body: np.ndarray, fps: float) -> dict:
    """(T,14,3) y-up body joints (sk.BODY order, subject facing +Z) -> VRM globals.

    Rotations come from bone directions only (no twist), so forearm roll and
    fingers are not recovered. Good enough to replay a filmed movement.
    """
    B = np.asarray(body, float)
    J = {n: B[:, i] for i, n in enumerate(sk.BODY)}
    mid_sh = (J["l_shoulder"] + J["r_shoulder"]) / 2
    R_hips = _frame(J["l_hip"] - J["r_hip"], mid_sh - J["mid_hip"])
    R_chest = _frame(J["l_shoulder"] - J["r_shoulder"], mid_sh - J["mid_hip"])
    out = {"hips": R_hips, "spine": None, "chest": R_chest, "upperChest": R_chest,
           "neck": R_chest, "head": R_chest}
    # spine: halfway between hips and chest
    rel = np.swapaxes(R_hips, -1, -2) @ R_chest
    ang = np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    axis = np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]], -1)
    axis /= np.clip(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-9, None)
    half = ang[:, None] / 2
    K = np.zeros((len(B), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -axis[:, 2], axis[:, 1], axis[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -axis[:, 0], -axis[:, 1], axis[:, 0]
    s, c = np.sin(half)[..., None], np.cos(half)[..., None]
    out["spine"] = R_hips @ (np.eye(3) + s * K + (1 - c) * K @ K)

    def limb(parent_R, rest_dir, a, b):
        return _arc(parent_R @ rest_dir, J[b] - J[a]) @ parent_R

    for s_, sgn in (("l", 1.0), ("r", -1.0)):
        side = "left" if s_ == "l" else "right"
        ua = limb(R_chest, np.array([sgn, 0, 0]), f"{s_}_shoulder", f"{s_}_elbow")
        la = limb(ua, np.array([sgn, 0, 0]), f"{s_}_elbow", f"{s_}_wrist")
        ul = limb(R_hips, np.array([0, -1.0, 0]), f"{s_}_hip", f"{s_}_knee")
        ll = limb(ul, np.array([0, -1.0, 0]), f"{s_}_knee", f"{s_}_ankle")
        out.update({f"{side}UpperArm": ua, f"{side}LowerArm": la, f"{side}Hand": la,
                    f"{side}UpperLeg": ul, f"{side}LowerLeg": ll, f"{side}Foot": ll})
    hips = J["mid_hip"].copy()
    hips[:, 1] -= np.percentile(B[:, [sk.BODY.index("l_ankle"), sk.BODY.index("r_ankle")], 1], 2)
    hips[:, [0, 2]] -= hips[0, [0, 2]]
    leg = np.linalg.norm(J["l_hip"] - J["l_knee"], axis=-1) + np.linalg.norm(J["l_knee"] - J["l_ankle"], axis=-1)
    lowest = B[..., 1].min(1) - np.percentile(B[:, [sk.BODY.index("l_ankle"), sk.BODY.index("r_ankle")], 1], 2)
    return {"fps": fps, "frames": int(len(B)), "bones": list(out),
            "global": {k: np.round(mat_to_quat(v), 5).tolist() for k, v in out.items()},
            "hips": np.round(hips, 4).tolist(), "ground": (lowest < 0.08).astype(int).tolist(),
            "hips_rest_height": round(float(np.median(leg)) + 0.06, 4)}
