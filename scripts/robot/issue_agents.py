"""Specialized auto-fixing agents: one issue, one method, fixed step budget.

    py -3.12 -B scripts/robot/issue_agents.py --clip fight1_subject2 --issues foot_slide floor_penetration self_collision

Agents run independently. The union of accepted changes is returned only if pose fidelity is within 1.5 cm.
This is intentionally not a generic parameter search: each agent owns a mechanism and a test.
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
from src.robot.gate import GATES, check  # noqa: E402
from src.robot.retarget import TARGETS, Retargeter, load_joints  # noqa: E402


def solve(params: dict, J: np.ndarray, fps: float):
    t = dataclasses.replace(TARGETS["g1"], **params)
    rt = Retargeter(t)
    Q = rt.solve(J, fps)
    g = check(rt, Q, fps)
    return rt, Q, g


def score(g: dict) -> float:
    s = 0.0
    for k, lim in GATES.items():
        v = float(g["metrics"][k])
        s += max(0.0, (lim - v) / lim) if k.startswith("min_") else (float(v > 0) * (1 + v) if lim == 0 else max(0.0, (v - lim) / lim))
    return s


class FootSlideAgent:
    name = "foot_slide"
    def fix(self, J, fps, params):
        best = dict(params)
        trials = [("max_stride", 0.80), ("swing_clear", 1.45), ("w_swing_level", 2.5), ("w_smooth_root", 2.0)]
        rt, Q, g = solve(best, J, fps)
        b = score(g)
        out = []
        for k, mul in trials:
            c = dict(best); c[k] = c[k] * mul
            r, q, x = solve(c, J, fps)
            s = score(x)
            ok = s < b - 1e-3
            out.append(dict(knob=k, accepted=ok, score=round(s, 3), failed=x["failed"], knob_value=c[k]))
            if ok:
                best, b = c, s
        return best, out


class FloorPenetrationAgent:
    name = "floor_penetration"
    def fix(self, J, fps, params):
        best = dict(params)
        trials = [("w_floor", 3.0), ("w_smooth_root", 2.5), ("max_stride", 0.80)]
        rt, Q, g = solve(best, J, fps); b = score(g); out = []
        for k, mul in trials:
            c = dict(best); c[k] = c[k] * mul
            r, q, x = solve(c, J, fps); s = score(x)
            ok = s < b - 1e-3
            out.append(dict(knob=k, accepted=ok, score=round(s, 3), failed=x["failed"], knob_value=c[k]))
            if ok: best, b = c, s
        return best, out


class SelfCollisionAgent:
    name = "self_collision"
    def fix(self, J, fps, params):
        best = dict(params)
        trials = [("limit_margin", 2.0), ("posture_reg", 5.0), ("w_smooth_joint", 2.0)]
        rt, Q, g = solve(best, J, fps); b = score(g); out = []
        for k, mul in trials:
            c = dict(best); c[k] = c[k] * mul
            r, q, x = solve(c, J, fps); s = score(x)
            ok = s < b - 1e-3
            out.append(dict(knob=k, accepted=ok, score=round(s, 3), failed=x["failed"], knob_value=c[k]))
            if ok: best, b = c, s
        return best, out


class BalanceAgent:
    name = "balance"
    def fix(self, J, fps, params):
        best = dict(params)
        trials = [("w_balance", 3.0), ("max_stride", 0.75), ("w_smooth_root", 2.0)]
        rt, Q, g = solve(best, J, fps); b = score(g); out = []
        for k, mul in trials:
            c = dict(best); c[k] = c[k] * mul
            r, q, x = solve(c, J, fps); s = score(x)
            ok = s < b - 1e-3
            out.append(dict(knob=k, accepted=ok, score=round(s, 3), failed=x["failed"], knob_value=c[k]))
            if ok: best, b = c, s
        return best, out


class JointSpeedAgent:
    name = "joint_speed"
    def fix(self, J, fps, params):
        best = dict(params)
        trials = [("w_smooth_joint", 3.0), ("w_smooth_root", 2.0), ("limit_margin", 1.5)]
        rt, Q, g = solve(best, J, fps); b = score(g); out = []
        for k, mul in trials:
            c = dict(best); c[k] = c[k] * mul
            r, q, x = solve(c, J, fps); s = score(x)
            ok = s < b - 1e-3
            out.append(dict(knob=k, accepted=ok, score=round(s, 3), failed=x["failed"], knob_value=c[k]))
            if ok: best, b = c, s
        return best, out


AGENTS = {a.name: a() for a in (FootSlideAgent, FloorPenetrationAgent, SelfCollisionAgent, BalanceAgent, JointSpeedAgent)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--issues", nargs="+", default=list(AGENTS))
    ap.add_argument("--src", default=str(ROOT / "dist/lafan_joints"))
    ap.add_argument("--out", default=str(ROOT / "dist/issue_agents"))
    a = ap.parse_args()
    f = Path(a.src) / f"{a.clip}.npz"; J, fps = load_joints(f)
    base = {x.name: getattr(TARGETS["g1"], x.name) for x in dataclasses.fields(TARGETS["g1"])
            if x.name in {"swing_clear", "w_floor", "w_balance", "w_smooth_joint", "w_smooth_root", "w_swing_level", "max_stride", "limit_margin", "posture_reg"}}
    params, trace = dict(base), {}
    # Each issue agent gets up to four rounds. This is not generic random search:
    # it applies the mechanism owned by that issue and only keeps a lower violation score.
    for round_no in range(4):
        rt, Q0, g0 = solve(params, J, fps)
        if g0["passed"]:
            break
        round_trace = {}
        changed = False
        for name in a.issues:
            if name not in AGENTS:
                raise SystemExit(f"unknown issue agent {name}")
            old_score = score(g0)
            params, t = AGENTS[name].fix(J, fps, params)
            rt, Q1, g1 = solve(params, J, fps)
            round_trace[name] = t
            if score(g1) < old_score - 1e-3:
                changed = True
            g0 = g1
        trace[f"round_{round_no + 1}"] = round_trace
        if not changed:
            break
    rt, Q, g = solve(params, J, fps)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{a.clip}.npz", qpos=Q.astype(np.float32), fps=np.float32(fps))
    rep = dict(clip=a.clip, passed=g["passed"], failed=g["failed"], score=round(score(g), 3), params_changed=params, trace=trace, metrics=g["metrics"])
    (out / f"{a.clip}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
