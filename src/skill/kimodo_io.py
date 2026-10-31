"""Load NVIDIA Kimodo NPZ output into a skeleton-agnostic Motion record.

Kimodo NPZ keys (per its README): posed_joints [T,J,3], global_rot_mats,
local_rot_mats, foot_contacts [T,4], root_positions [T,3], ...
Kimodo uses y-up. Never load with allow_pickle (untrusted files).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Motion:
    joints: np.ndarray            # (T, J, 3) metres
    fps: float
    up: int = 1
    foot_contacts: np.ndarray | None = None
    local_rot_mats: np.ndarray | None = None
    meta: dict = field(default_factory=dict)


def load_kimodo_npz(path: str | Path, fps: float = 30.0) -> Motion:
    with np.load(path, allow_pickle=False) as z:
        if "posed_joints" not in z:
            raise ValueError(f"{path}: missing 'posed_joints'; keys={list(z.keys())}")
        joints = np.asarray(z["posed_joints"], np.float32)
        if joints.ndim == 4:      # (S, T, J, 3) multi-sample -> first sample
            joints = joints[0]
        if joints.ndim != 3 or joints.shape[-1] != 3:
            raise ValueError(f"{path}: unexpected posed_joints shape {joints.shape}")
        contacts = np.asarray(z["foot_contacts"]) > 0.5 if "foot_contacts" in z else None
        rots = np.asarray(z["local_rot_mats"], np.float32) if "local_rot_mats" in z else None
    if contacts is not None and contacts.ndim == 3:
        contacts = contacts[0]
    if rots is not None and rots.ndim == 5:
        rots = rots[0]
    return Motion(joints, fps, 1, contacts, rots, {"source": "kimodo", "path": str(path)})
