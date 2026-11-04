"""Physical plausibility checks for generated motion (no simulator needed).

Two tests a real body must pass:
  * balance  - on frames where the body is (near) static and touching the floor, the
               centre of mass must project inside the support polygon (hands/feet on floor).
  * ballistics - while airborne, the centre of mass falls with gravity (a ~= -9.81 m/s^2).
These catch "floating", "leaning without falling" and "moon-gravity" artefacts. They do not
replace full physics simulation (e.g. NVIDIA ProtoMotions), which also checks joint torques.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay

from . import skeletons as sk

_I = {n: i for i, n in enumerate(sk.SOMA77_NAMES)}
# rough segment mass fractions (Dempster/Winter) mapped onto SOMA joints
_MASS = {"Hips": 0.14, "Spine1": 0.12, "Chest": 0.15, "Head": 0.08,
         "LeftArm": 0.028, "RightArm": 0.028, "LeftForeArm": 0.016, "RightForeArm": 0.016,
         "LeftHand": 0.006, "RightHand": 0.006, "LeftLeg": 0.1, "RightLeg": 0.1,
         "LeftShin": 0.0465, "RightShin": 0.0465, "LeftFoot": 0.0145, "RightFoot": 0.0145}
_SUPPORT = ["LeftToeEnd", "RightToeEnd", "LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot",
            "LeftHand", "RightHand", "LeftHandMiddleEnd", "RightHandMiddleEnd", "LeftShin", "RightShin"]


def com(joints: np.ndarray) -> np.ndarray:
    idx = [_I[n] for n in _MASS]
    w = np.array(list(_MASS.values()))
    return (joints[:, idx] * w[None, :, None]).sum(1) / w.sum()


def _inside(pt: np.ndarray, pts: np.ndarray, margin: float) -> float:
    """Signed-ish distance check: 0 if inside the (margin-expanded) hull, else distance to nearest support point."""
    if len(pts) >= 3:
        try:
            ctr = pts.mean(0)
            grown = ctr + (pts - ctr) * (1 + margin / max(np.linalg.norm(pts - ctr, axis=1).mean(), 1e-6))
            if Delaunay(grown).find_simplex(pt) >= 0:
                return 0.0
        except Exception:      # degenerate (collinear) support: fall through to distance
            pass
    d = np.linalg.norm(pts - pt, axis=1).min()
    return float(max(0.0, d - margin))


def check(joints: np.ndarray, fps: float = 30.0, up: int = 1, contact_h: float = 0.05,
          static_speed: float = 0.35, margin: float = 0.06) -> dict:
    """joints: (T,77,3) SOMA y-up metres. Returns plausibility metrics."""
    j = np.asarray(joints, float)
    floor = float(np.percentile(j[:, [_I[n] for n in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")], up].min(1), 5))
    c = com(j)
    hor = [a for a in range(3) if a != up]
    v = np.zeros(len(j))
    v[1:] = np.linalg.norm(np.diff(c[:, hor], axis=0), axis=1) * fps
    sup_idx = [_I[n] for n in _SUPPORT]
    off_balance, checked, airborne = [], 0, []
    for t in range(len(j)):
        low = j[t, sup_idx]
        on = low[low[:, up] - floor < contact_h]
        for ank in ("LeftFoot", "RightFoot"):            # ankle joint sits ~7 cm up: its floor projection is the heel
            a = j[t, _I[ank]]
            if a[up] - floor < 0.12:
                on = np.vstack([on, a[None]]) if len(on) else a[None]
        if len(on) == 0:
            airborne.append(t)
            continue
        if v[t] > static_speed:                   # moving fast: dynamic balance is allowed
            continue
        checked += 1
        off_balance.append(_inside(c[t, hor], on[:, hor], margin))
    off = np.array(off_balance) if off_balance else np.zeros(0)
    g_err = None
    runs = np.split(np.array(airborne), np.where(np.diff(airborne) != 1)[0] + 1) if airborne else []
    accs = []
    for r in runs:
        if len(r) >= 5:
            y = c[r, up]
            accs.extend((y[2:] - 2 * y[1:-1] + y[:-2]) * fps * fps)
    if accs:
        g_err = float(abs(np.median(accs) + 9.81))
    return {
        "static_frames_checked": checked,
        "balanced_pct": round(100 * float((off == 0).mean()), 1) if len(off) else None,
        "worst_overhang_m": round(float(off.max()), 3) if len(off) else 0.0,
        "airborne_frames": len(airborne),
        "gravity_error_m_s2": None if g_err is None else round(g_err, 2),
    }
