"""Training-free baseline phase segmentation for any physical skill.

Splits motion at local minima of smoothed whole-body speed (pauses /
direction changes such as the bottom of a squat or top of a backswing).
This is the baseline a learned segmenter must beat.
"""
from __future__ import annotations

import numpy as np


def body_speed(joints: np.ndarray, fps: float) -> np.ndarray:
    j = np.asarray(joints, float)
    j = j - j[:, :1]                                  # remove root drift
    v = np.linalg.norm(np.diff(j, axis=0), axis=-1).mean(-1) * fps
    return np.concatenate([v[:1], v])


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x
    k = np.hanning(win + 2)[1:-1]
    k /= k.sum()
    pad = np.pad(x, win // 2, mode="edge")
    return np.convolve(pad, k, mode="valid")[: len(x)]


def segment(joints: np.ndarray, fps: float, min_phase_s: float = 0.3,
            smooth_s: float = 0.2) -> list[tuple[int, int]]:
    """Return [(start, end_exclusive), ...] covering all frames."""
    T = len(joints)
    if T < 3:
        return [(0, T)]
    s = _smooth(body_speed(joints, fps), max(1, int(smooth_s * fps)))
    min_gap = max(1, int(min_phase_s * fps))
    cand = [t for t in range(1, T - 1) if s[t] <= s[t - 1] and s[t] < s[t + 1]]
    cuts: list[int] = []
    for t in sorted(cand, key=lambda t: s[t]):          # deepest pauses first
        if t >= min_gap and T - t >= min_gap and all(abs(t - c) >= min_gap for c in cuts):
            cuts.append(t)
    bounds = [0, *sorted(cuts), T]
    return list(zip(bounds[:-1], bounds[1:]))
