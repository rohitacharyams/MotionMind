"""Export compact per-frame demo data for the website's live 3D QA viewer.

    py -3.12 -B scripts/robot/export_demo.py

Writes app/static/qa-demo/<clip>.json: human joints, G1 skeleton (body positions), per-frame flags
(foot slide, floor penetration, self-collision, balance) and the gate verdict. Everything shown on the
site is computed by the same checker as the report, nothing is hand-edited.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.robot.gate import PLANTED_M, check, diagnose, source_check  # noqa: E402
from src.robot.retarget import TARGETS, Retargeter, human_to_zup, load_joints  # noqa: E402

CLIPS = ["squat", "jab", "pushup", "plank", "tree_pose", "tennis_serve", "walk", "lunge"]
SRC = ROOT / "data/gpu_runs/library/library"
OUT = ROOT / "app/static/qa-demo"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rt = Retargeter(TARGETS["g1"])
    m, d = rt.m, rt.d
    # robot skeleton: every body with a parent (skip world), drawn as parent->child bones
    bodies = [b for b in range(1, m.nbody)]
    parent = [int(m.body_parentid[b]) for b in bodies]
    idx = {b: i for i, b in enumerate(bodies)}
    bones = [[idx[p], i] for i, p in enumerate(parent) if p in idx]
    index = []
    for clip in CLIPS:
        J, fps = load_joints(SRC / f"{clip}.npz")
        Q = rt.solve(J, fps)
        g = check(rt, Q, fps)
        src = source_check(J, fps)
        blame = diagnose(g, src)
        H = human_to_zup(J)
        H[..., :2] -= H[0, 0, :2]
        feet = rt.foot_heights(Q)
        R, RQ, flags, prev = [], [], [], None
        for t, q in enumerate(Q):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            R.append(np.round(d.xpos[bodies], 3).tolist())
            RQ.append(np.round(d.xquat[bodies], 4).tolist())
            xy = np.array([d.xpos[b][:2] for b in rt.foot_ids])
            f = 0
            if prev is not None:
                for k in range(2):
                    if feet[t, k] < PLANTED_M and feet[t - 1, k] < PLANTED_M and np.linalg.norm(xy[k] - prev[k]) * fps > 0.10:
                        f |= 1                                  # foot slide
            if feet[t].min() < -0.02:
                f |= 2                                          # floor penetration
            for c in d.contact[:d.ncon]:
                if c.geom1 in rt.floor_g or c.geom2 in rt.floor_g or frozenset((c.geom1, c.geom2)) in rt.rest_pairs:
                    continue
                if c.dist < -0.01:
                    f |= 4                                      # self collision
                    break
            prev = xy
            flags.append(f)
        data = dict(clip=clip, fps=fps, robot=g["robot"], passed=g["passed"], failed=g["failed"],
                    metrics={k: float(v) for k, v in g["metrics"].items()}, limits=g["limits"],
                    human=np.round(H, 3).tolist(), robot_pos=R, robot_quat=RQ, bones=bones, flags=flags,
                    source=src, blame=blame)
        (OUT / f"{clip}.json").write_text(json.dumps(data, separators=(",", ":")))
        index.append(dict(clip=clip, passed=g["passed"], failed=g["failed"], blame=blame))
        print(clip, "PASS" if g["passed"] else "FAIL", g["failed"], blame, src, flush=True)
    (OUT / "index.json").write_text(json.dumps(index))


if __name__ == "__main__":
    main()
