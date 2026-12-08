"""Offline prompt-at-frame prototype.

    py -3.12 -B scripts/robot/prompt_edit.py --clip walk --at 2.4 --prompt "stumble and recover, keep walking" --out dist/prompt_edit

Uses the current motion library only (no fake cloud). Supported prompt intents:
  stumble, fall/recover, sprint, jump, wave, squat, pushup, dance, walk

The prototype blends two source motions at a frame, keeps 30 frames from each side smooth,
and runs the whole generated trajectory through MotionMind's gate.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.robot.gate import check  # noqa: E402
from src.robot.retarget import TARGETS, Retargeter, load_joints  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts/robot"))
from issue_agents import AGENTS, solve  # noqa: E402

INTENT_CLIPS = {
    "fall": "fallAndGetUp1_subject1", "recover": "fallAndGetUp1_subject1", "stumble": "pushAndStumble1_subject2",
    "sprint": "sprint1_subject2", "jump": "jumps1_subject1", "squat": "squat", "pushup": "pushup",
    "walk": "walk1_subject1", "run": "run1_subject2", "fight": "fight1_subject2", "dance": "dance1_subject2",
    "wave": "wave_hello",
}


def infer(prompt: str) -> str:
    p = prompt.lower()
    for k in ("stumble", "fall", "recover", "sprint", "jump", "squat", "pushup", "walk", "run", "fight", "dance", "wave"):
        if k in p:
            return k
    return "walk"


def load_motion(name: str):
    p = ROOT / "data/gpu_runs/library/library" / f"{name}.npz"
    if p.exists():
        return load_joints(p)
    p = ROOT / "dist/lafan_joints" / f"{name}.npz"
    if p.exists():
        return load_joints(p)
    raise FileNotFoundError(name)


def blend(before: np.ndarray, after: np.ndarray, cut: int, blend: int = 18) -> np.ndarray:
    n = min(len(before), len(after) + cut)
    out = before[:n].copy()
    lo = max(0, cut - blend)
    hi = min(n, cut + blend)
    for i in range(lo, hi):
        a = (i - lo) / max(1, hi - lo)
        j = min(i - cut + blend, len(after) - 1)
        if j < len(after):
            out[i] = (1 - a) * before[i] + a * after[j]
    if cut + blend < n:
        for i in range(cut + blend, n):
            j = i - (cut + blend) + blend
            if j < len(after):
                out[i] = after[j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="walk")
    ap.add_argument("--at", type=float, default=2.4)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", default=str(ROOT / "dist/prompt_edit"))
    ap.add_argument("--robot", default="g1")
    a = ap.parse_args()
    intent = infer(a.prompt)
    base, fps = load_motion(a.clip)
    second, fps2 = load_motion(INTENT_CLIPS[intent])
    fps = min(fps, fps2)
    cut = int(a.at * fps)
    joints = blend(base, second, cut)
    rt = Retargeter(TARGETS[a.robot])
    Q = rt.solve(joints, fps)
    gate = check(rt, Q, fps)
    agent_fix = []
    if not gate["passed"]:
        base = {x.name: getattr(TARGETS[a.robot], x.name) for x in dataclasses.fields(TARGETS[a.robot])
                if x.name in {"swing_clear", "w_floor", "w_balance", "w_smooth_joint", "w_smooth_root", "w_swing_level", "max_stride", "limit_margin", "posture_reg"}}
        params = dict(base)
        for name in ("foot_slide", "balance", "floor_penetration", "self_collision"):
            if name not in AGENTS:
                continue
            params, trace = AGENTS[name].fix(joints, fps, params)
            agent_fix.append(dict(agent=name, changes=trace))
        rt, Q, gate = solve(params, joints, fps)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{a.clip}_{intent}_{cut}.npz", j=joints.astype(np.float32), qpos=Q.astype(np.float32), fps=np.float32(fps))
    rep = dict(intent=intent, source=a.clip, prompt=a.prompt, cut_frame=cut, cut_seconds=a.at,
               passed=gate["passed"], failed=gate["failed"], metrics=gate["metrics"], agent_fix=agent_fix)
    (out / f"{a.clip}_{intent}_{cut}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
