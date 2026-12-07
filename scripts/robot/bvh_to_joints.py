"""Convert BVH mocap (LAFAN1, CMU, ...) to MotionMind SMPL-22 joint npz (Y-up, metres).

    py -3.12 -B scripts/robot/bvh_to_joints.py <in.bvh|dir> <out_dir> [--start S --end E --scale 0.01]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

# SMPL-22 slot -> candidate BVH joint names (LAFAN1 first, then CMU/Mixamo style)
SMPL_FROM_BVH = [
    ["Hips"], ["LeftUpLeg"], ["RightUpLeg"], ["Spine"], ["LeftLeg"], ["RightLeg"], ["Spine1"],
    ["LeftFoot"], ["RightFoot"], ["Spine2", "Spine1"], ["LeftToe", "LeftToeBase"], ["RightToe", "RightToeBase"],
    ["Neck"], ["LeftShoulder"], ["RightShoulder"], ["Head"], ["LeftArm"], ["RightArm"],
    ["LeftForeArm"], ["RightForeArm"], ["LeftHand"], ["RightHand"],
]


def parse(path: Path):
    tok = path.read_text().split()
    names, parents, offsets, chans = [], [], [], []
    stack, i = [], 0
    while tok[i] != "MOTION":
        t = tok[i]
        if t in ("ROOT", "JOINT"):
            names.append(tok[i + 1]); parents.append(stack[-1] if stack else -1); i += 2
        elif t == "End":
            names.append(None); parents.append(stack[-1]); i += 2
        elif t == "{":
            stack.append(len(names) - 1); i += 1
        elif t == "}":
            stack.pop(); i += 1
        elif t == "OFFSET":
            offsets.append([float(x) for x in tok[i + 1:i + 4]]); i += 4
        elif t == "CHANNELS":
            n = int(tok[i + 1]); chans.append((len(names) - 1, tok[i + 2:i + 2 + n])); i += 2 + n
        else:
            i += 1
    nf = int(tok[i + 2]); ft = float(tok[i + 5])
    data = np.array(tok[i + 6:], float).reshape(nf, -1)
    return names, parents, np.array(offsets), chans, data, 1.0 / ft


def fk(names, parents, offsets, chans, data):
    T, J = len(data), len(names)
    pos = np.zeros((T, J, 3)); rot = [None] * J
    loc = np.tile(offsets, (T, 1, 1)).astype(float)
    lrot = [R.identity(T) for _ in range(J)]
    col = 0
    for j, ch in chans:
        vals = data[:, col:col + len(ch)]; col += len(ch)
        p = [k for k, c in enumerate(ch) if c.endswith("position")]
        r = [k for k, c in enumerate(ch) if c.endswith("rotation")]
        if p:
            loc[:, j] = vals[:, p]
        if r:
            order = "".join(ch[k][0] for k in r).upper()
            lrot[j] = R.from_euler(order, vals[:, r], degrees=True)
    for j in range(J):
        pj = parents[j]
        if pj < 0:
            rot[j] = lrot[j]; pos[:, j] = loc[:, j]
        else:
            rot[j] = rot[pj] * lrot[j]
            pos[:, j] = pos[:, pj] + rot[pj].apply(loc[:, j])
    return pos


def convert(src: Path, out: Path, scale: float, start: int, end: int | None) -> Path:
    names, parents, offsets, chans, data, fps = parse(src)
    P = fk(names, parents, offsets, chans, data)[start:end] * scale
    idx = []
    for cands in SMPL_FROM_BVH:
        idx.append(next(names.index(c) for c in cands if c in names))
    J = P[:, idx]
    step = max(1, round(fps / 30))                   # MotionMind works at 30 fps
    J = J[::step]
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{src.stem}.npz"
    np.savez_compressed(dst, j=J.astype(np.float32), fps=np.float32(fps / step), source=str(src.name))
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=0.01)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=None)
    a = ap.parse_args()
    s = Path(a.src)
    files = sorted(s.rglob("*.bvh")) if s.is_dir() else [s]
    for f in files:
        print(convert(f, Path(a.out), a.scale, a.start, a.end))


if __name__ == "__main__":
    main()
