"""Joint layouts and a shared 12-joint body subset for learner/expert comparison.

SOMA 77 order follows nv-tlabs/kimodo kimodo/skeleton/definitions.py
(SOMASkeleton77.bone_order_names_with_parents).
"""
from __future__ import annotations

import numpy as np


def _soma77() -> list[tuple[str, str | None]]:
    out = [("Hips", None), ("Spine1", "Hips"), ("Spine2", "Spine1"), ("Chest", "Spine2"),
           ("Neck1", "Chest"), ("Neck2", "Neck1"), ("Head", "Neck2"), ("HeadEnd", "Head"),
           ("Jaw", "Head"), ("LeftEye", "Head"), ("RightEye", "Head")]
    for s in ("Left", "Right"):
        out += [(f"{s}Shoulder", "Chest"), (f"{s}Arm", f"{s}Shoulder"),
                (f"{s}ForeArm", f"{s}Arm"), (f"{s}Hand", f"{s}ForeArm")]
        chain = [f"{s}HandThumb{i}" for i in (1, 2, 3)] + [f"{s}HandThumbEnd"]
        out += list(zip(chain, [f"{s}Hand"] + chain[:-1]))
        for f in ("Index", "Middle", "Ring", "Pinky"):
            chain = [f"{s}Hand{f}{i}" for i in (1, 2, 3, 4)] + [f"{s}Hand{f}End"]
            out += list(zip(chain, [f"{s}Hand"] + chain[:-1]))
    for s in ("Left", "Right"):
        chain = [f"{s}Leg", f"{s}Shin", f"{s}Foot", f"{s}ToeBase", f"{s}ToeEnd"]
        out += list(zip(chain, ["Hips"] + chain[:-1]))
    return out


SOMA77 = _soma77()
SOMA77_NAMES = [n for n, _ in SOMA77]
assert len(SOMA77_NAMES) == 77

# Shared body subset. Order matters: index 0 is the root (mid-hip).
BODY = ["mid_hip", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
        "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "nose"]
BODY_BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (1, 7), (2, 8), (7, 8),
              (7, 9), (8, 10), (9, 11), (10, 12), (7, 13), (8, 13)]
PRETTY = {"mid_hip": "hips", "l_hip": "left hip", "r_hip": "right hip", "l_knee": "left knee",
          "r_knee": "right knee", "l_ankle": "left ankle", "r_ankle": "right ankle",
          "l_shoulder": "left shoulder", "r_shoulder": "right shoulder", "l_elbow": "left elbow",
          "r_elbow": "right elbow", "l_wrist": "left wrist", "r_wrist": "right wrist", "nose": "head"}

_SOMA_MAP = {"l_hip": "LeftLeg", "r_hip": "RightLeg", "l_knee": "LeftShin", "r_knee": "RightShin",
             "l_ankle": "LeftFoot", "r_ankle": "RightFoot", "l_shoulder": "LeftArm",
             "r_shoulder": "RightArm", "l_elbow": "LeftForeArm", "r_elbow": "RightForeArm",
             "l_wrist": "LeftHand", "r_wrist": "RightHand", "nose": "Head"}
# MediaPipe Pose landmark indices
_MP_MAP = {"l_hip": 23, "r_hip": 24, "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28,
           "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14, "l_wrist": 15,
           "r_wrist": 16, "nose": 0}


def soma77_to_body(j: np.ndarray) -> np.ndarray:
    """(T,77,3) y-up -> (T,14,3) y-up."""
    idx = {n: i for i, n in enumerate(SOMA77_NAMES)}
    cols = [j[:, [idx["LeftLeg"], idx["RightLeg"]]].mean(1)]
    cols += [j[:, idx[_SOMA_MAP[n]]] for n in BODY[1:]]
    return np.stack(cols, 1)


def mediapipe_to_body(world: np.ndarray, ground: bool = True) -> np.ndarray:
    """(T,33,3) MediaPipe world landmarks (y-down) -> (T,14,3) y-up.

    MediaPipe world landmarks are hip-centred every frame, so vertical body motion
    (squatting, lunging) is lost. With ``ground`` we restore it by assuming the lower
    foot stays on the floor (true for most exercises; wrong mid-jump).
    """
    w = np.asarray(world, float) * np.array([1, -1, -1])
    cols = [w[:, [23, 24]].mean(1)] + [w[:, _MP_MAP[n]] for n in BODY[1:]]
    b = np.stack(cols, 1)
    if ground:
        b[..., 1] -= b[:, [BODY.index("l_ankle"), BODY.index("r_ankle")], 1].min(1)[:, None]
    return b


def bones77() -> list[tuple[int, int]]:
    idx = {n: i for i, n in enumerate(SOMA77_NAMES)}
    return [(idx[p], idx[c]) for c, p in SOMA77 if p is not None]
