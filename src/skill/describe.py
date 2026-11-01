"""Turn a motion into teachable, plain-language steps from its own geometry."""
from __future__ import annotations

import numpy as np

from . import phases, skeletons as sk

_I = {n: i for i, n in enumerate(sk.BODY)}


def _cm(v: float) -> int:
    return int(round(abs(v) * 100))


def _phase_text(b: np.ndarray, s: int, e: int) -> str:
    a, z = b[s], b[min(e, len(b)) - 1]
    parts = []
    dh = z[_I["mid_hip"], 1] - a[_I["mid_hip"], 1]
    if abs(dh) > 0.06:
        parts.append(f"{'lower' if dh < 0 else 'raise'} your hips about {_cm(dh)} cm")
    for side, name in (("l", "left"), ("r", "right")):
        w0, w1 = a[_I[f"{side}_wrist"]] - a[_I["mid_hip"]], z[_I[f"{side}_wrist"]] - z[_I["mid_hip"]]
        d = w1 - w0
        if np.linalg.norm(d) > 0.15:
            ax = int(np.argmax(np.abs(d)))
            word = [("out to the side", "across your body") if side == "l" else ("across your body", "out to the side"),
                    ("up", "down"), ("forward", "back")][ax][0 if d[ax] > 0 else 1]
            parts.append(f"move your {name} hand {word} ({_cm(np.linalg.norm(d))} cm)")
        for kn, an in ((f"{side}_knee", f"{side}_ankle"),):
            pass
    for side, name in (("l", "left"), ("r", "right")):
        d = z[_I[f"{side}_ankle"]] - a[_I[f"{side}_ankle"]]
        if np.linalg.norm(d[[0, 2]]) > 0.12:
            parts.append(f"step your {name} foot {_cm(np.linalg.norm(d[[0, 2]]))} cm")
        elif d[1] > 0.08:
            parts.append(f"lift your {name} foot")
    if not parts:
        parts.append("hold the position and stay balanced")
    return "; ".join(parts[:3])


def steps(body: np.ndarray, fps: float, max_steps: int = 6) -> list[dict]:
    """body: (T,14,3) y-up. Returns [{index, start_s, end_s, text}]."""
    body = np.asarray(body, float)
    h = body[0, _I["l_hip"]] - body[0, _I["r_hip"]]          # face +Z so left/forward words are body-relative
    ang = -np.arctan2(h[2], h[0])
    c, s_ = np.cos(ang), np.sin(ang)
    body = body.copy()
    x, z = body[..., 0].copy(), body[..., 2].copy()
    body[..., 0], body[..., 2] = c * x - s_ * z, s_ * x + c * z
    segs = phases.segment(body, fps, min_phase_s=0.4)
    while len(segs) > max_steps:                     # merge the shortest neighbouring pair
        k = int(np.argmin([e - s for s, e in segs]))
        j = k - 1 if k == len(segs) - 1 or (k > 0 and segs[k - 1][1] - segs[k - 1][0] < segs[k + 1][1] - segs[k + 1][0]) else k
        segs[j] = (segs[j][0], segs[j + 1][1])
        del segs[j + 1]
    return [{"index": i + 1, "start_s": round(s / fps, 2), "end_s": round(e / fps, 2),
             "text": _phase_text(body, s, e)} for i, (s, e) in enumerate(segs)]
