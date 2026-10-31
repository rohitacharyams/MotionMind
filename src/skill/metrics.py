"""Standard motion-quality metrics on global joint positions.

All inputs are (T, J, 3) arrays in metres. ``up`` is the index of the
vertical axis (1 for y-up such as Kimodo/SOMA, 2 for z-up such as AIST++).
"""
from __future__ import annotations

import numpy as np


def mpjpe(pred: np.ndarray, gt: np.ndarray, root: int | None = 0) -> float:
    """Mean per-joint position error. Root-aligned per frame when ``root`` is set."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {gt.shape}")
    if root is not None:
        pred = pred - pred[:, root:root + 1]
        gt = gt - gt[:, root:root + 1]
    return float(np.linalg.norm(pred - gt, axis=-1).mean())


def _procrustes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Similarity-align x (J,3) onto y (J,3)."""
    mx, my = x.mean(0), y.mean(0)
    x0, y0 = x - mx, y - my
    u, s, vt = np.linalg.svd(x0.T @ y0)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    u[:, -1] *= d
    r = u @ vt
    scale = s.sum() / max((x0 ** 2).sum(), 1e-12)
    return scale * x0 @ r + my


def pa_mpjpe(pred: np.ndarray, gt: np.ndarray) -> float:
    """Procrustes-aligned MPJPE (rotation, translation and scale removed per frame)."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    aligned = np.stack([_procrustes(p, g) for p, g in zip(pred, gt)])
    return float(np.linalg.norm(aligned - gt, axis=-1).mean())


def jitter(joints: np.ndarray, fps: float) -> float:
    """Mean jerk magnitude (m/s^3). Lower is smoother."""
    j = np.asarray(joints, float)
    if len(j) < 4:
        return 0.0
    jerk = np.diff(j, n=3, axis=0) * fps ** 3
    return float(np.linalg.norm(jerk, axis=-1).mean())


def foot_contacts(joints: np.ndarray, feet: list[int], fps: float, up: int = 1,
                  height_thresh: float = 0.05, vel_thresh: float = 0.2) -> np.ndarray:
    """Heuristic contact labels (T, len(feet)): foot low AND slow."""
    j = np.asarray(joints, float)[:, feet]
    floor = j[..., up].min()
    low = (j[..., up] - floor) < height_thresh
    vel = np.zeros(j.shape[:2])
    vel[1:] = np.linalg.norm(np.diff(j, axis=0), axis=-1) * fps
    vel[0] = vel[1] if len(vel) > 1 else 0.0
    return low & (vel < vel_thresh)


def foot_skating(joints: np.ndarray, feet: list[int], fps: float, up: int = 1,
                 contacts: np.ndarray | None = None) -> float:
    """Mean horizontal foot speed (m/s) during contact frames."""
    j = np.asarray(joints, float)[:, feet]
    if contacts is None:
        contacts = foot_contacts(joints, feet, fps, up)
    horiz = [a for a in range(3) if a != up]
    v = np.linalg.norm(np.diff(j[..., horiz], axis=0), axis=-1) * fps
    c = contacts[1:] & contacts[:-1]
    return float(v[c].mean()) if c.any() else 0.0


def ground_penetration(joints: np.ndarray, up: int = 1, floor: float = 0.0) -> float:
    """Mean depth (m) of joints below the floor, over all joint-frames."""
    depth = np.clip(floor - np.asarray(joints, float)[..., up], 0, None)
    return float(depth.mean())


def contact_f1(pred: np.ndarray, gt: np.ndarray) -> float:
    pred, gt = np.asarray(pred, bool), np.asarray(gt, bool)
    tp = (pred & gt).sum()
    denom = pred.sum() + gt.sum()
    return float(2 * tp / denom) if denom else 1.0


def report(joints: np.ndarray, fps: float, feet: list[int], up: int = 1,
           gt: np.ndarray | None = None) -> dict:
    out = {
        "frames": int(len(joints)),
        "jitter_m_s3": jitter(joints, fps),
        "foot_skate_m_s": foot_skating(joints, feet, fps, up),
        "ground_penetration_m": ground_penetration(joints, up, floor=float(np.asarray(joints)[..., up].min())),
    }
    if gt is not None:
        out["mpjpe_m"] = mpjpe(joints, gt)
        out["pa_mpjpe_m"] = pa_mpjpe(joints, gt)
    return out
