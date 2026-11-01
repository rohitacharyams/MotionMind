"""Learner-vs-expert comparison: body-size normalisation, DTW time
alignment and joint-level, phase-located corrective feedback."""
from __future__ import annotations

import numpy as np


def normalise(joints: np.ndarray, root: int = 0, scale_pair: tuple[int, int] | None = None) -> np.ndarray:
    """Root-centre each frame and divide by a body-size scale."""
    j = np.asarray(joints, float)
    j = j - j[:, root:root + 1]
    if scale_pair is not None:
        a, b = scale_pair
        size = np.linalg.norm(j[:, a] - j[:, b], axis=-1).mean()
    else:
        size = np.linalg.norm(j, axis=-1).mean()
    return j / max(size, 1e-6)


def dtw(a: np.ndarray, b: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """DTW on (T, J, 3) sequences. Returns (mean path cost, path)."""
    A = a.reshape(len(a), -1)
    B = b.reshape(len(b), -1)
    cost = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1))
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for k in range(1, m + 1):
            acc[i, k] = cost[i - 1, k - 1] + min(acc[i - 1, k], acc[i, k - 1], acc[i - 1, k - 1])
    i, k, path = n, m, []
    while i > 0 and k > 0:
        path.append((i - 1, k - 1))
        step = np.argmin([acc[i - 1, k - 1], acc[i - 1, k], acc[i, k - 1]])
        i, k = (i - 1, k - 1) if step == 0 else (i - 1, k) if step == 1 else (i, k - 1)
    path.reverse()
    return float(acc[n, m] / len(path)), path


def compare(learner: np.ndarray, expert: np.ndarray, joint_names: list[str],
            phases: list[tuple[int, int]] | None = None, fps: float = 30.0,
            top_k: int = 3, tol: float = 0.08, normalize: bool = True,
            align_learner: np.ndarray | None = None, align_expert: np.ndarray | None = None) -> dict:
    """Align learner to expert and report the largest joint deviations.

    Deviations are in body-size-normalised units; ``tol`` ignores small ones.
    ``phases`` are expert-frame ranges (e.g. from phases.segment).
    """
    if normalize:
        L, E = normalise(learner), normalise(expert)
    else:  # caller already aligned both, e.g. in metres; errors keep those units
        L, E = np.asarray(learner, float), np.asarray(expert, float)
    if align_learner is not None and align_expert is not None:
        # time-align on different features than the ones errors are measured on, so DTW
        # cannot hide a positional error (e.g. a shallow squat) by re-pairing frames
        score, path = dtw(np.asarray(align_learner, float), np.asarray(align_expert, float))
    else:
        score, path = dtw(L, E)
    li = np.array([p[0] for p in path])
    ei = np.array([p[1] for p in path])
    diff = L[li] - E[ei]                                 # (P, J, 3)
    err = np.linalg.norm(diff, axis=-1)                  # (P, J)
    phases = phases or [(0, len(expert))]
    issues = []
    for pi, (s, e) in enumerate(phases):
        mask = (ei >= s) & (ei < e)
        if not mask.any():
            continue
        per_joint = err[mask].mean(0)
        for j in np.argsort(per_joint)[::-1][:top_k]:
            if per_joint[j] < tol:
                break
            worst = np.where(mask)[0][np.argmax(err[mask, j])]
            d = diff[worst, j]
            axis = int(np.argmax(np.abs(d)))
            issues.append({
                "phase": pi,
                "joint": joint_names[j],
                "error": round(float(per_joint[j]), 4),
                "expert_time_s": round(float(ei[worst]) / fps, 3),
                "axis": "xyz"[axis],
                "direction": "+" if d[axis] > 0 else "-",
                "offset": [round(float(v), 4) for v in d],
                "learner_frame": int(li[worst]),
            })
    issues.sort(key=lambda x: -x["error"])
    return {"similarity": round(float(np.exp(-score)), 4), "dtw_cost": score, "issues": issues}
