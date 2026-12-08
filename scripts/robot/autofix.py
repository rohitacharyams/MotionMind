"""Auto-fix loop: retarget -> check -> diagnose the failing checks -> adjust the solver -> re-check, until the clip
passes or the budget runs out. Keeps the best result. No human in the loop, no hand-tuning per clip.

    py -3.12 -B scripts/robot/autofix.py --src dist/lafan_joints --out dist/autofix [--clips walk1_subject1 ...] [--budget 6]

Each failing check maps to the solver knobs that address it (see FIXES). The loop tries the knob changes for the
clip's worst failing check first, accepts a change only if the clip's total violation score drops, and stops on
pass or when no change helps. Writes <out>/<clip>.npz (best qpos), <out>/autofix.json (full trace per clip).

The score is the sum over checks of how far each metric is past its limit, normalised by the limit, so one
check cannot hide another. Fidelity is guarded: a fix is rejected if pose error to the human rises > 1.5 cm.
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
sys.path.insert(0, str(ROOT / "scripts/robot"))
from bench import fidelity  # noqa: E402
from src.robot.gate import GATES, check  # noqa: E402
from src.robot.retarget import TARGETS, Retargeter, load_joints  # noqa: E402

# failing check -> candidate knob changes (multiplicative), tried in order
FIXES = {
    "max_foot_slide_cm_per_s": [("swing_clear", 1.6), ("w_swing_level", 2.5), ("w_smooth_root", 2.0), ("max_stride", 0.8)],
    "max_floor_penetration_cm": [("w_floor", 3.0), ("w_smooth_root", 2.5), ("swing_clear", 1.4)],
    "max_self_penetration_cm": [("limit_margin", 2.0), ("w_smooth_joint", 2.0), ("posture_reg", 5.0)],
    "min_zmp_support_ratio": [("w_balance", 3.0), ("max_stride", 0.75), ("w_smooth_root", 2.0)],
    "max_joint_speed_ratio": [("w_smooth_joint", 3.0), ("w_smooth_root", 2.0)],
    "joint_limit_violations": [("limit_margin", 2.0)],
}
FIDELITY_TOL_CM = 1.5


def violation(metrics: dict) -> dict:
    out = {}
    for k, lim in GATES.items():
        v = float(metrics[k])
        if k.startswith("min_"):
            out[k] = max(0.0, (lim - v) / lim)
        elif lim == 0:
            out[k] = float(v > 0) * (1 + v)
        else:
            out[k] = max(0.0, (v - lim) / lim)
    return out


def run(params: dict, J: np.ndarray, fps: float):
    t = dataclasses.replace(TARGETS["g1"], **params)
    rt = Retargeter(t)
    Q = rt.solve(J, fps)
    g = check(rt, Q, fps)
    v = violation(g["metrics"])
    return rt, Q, g, v, sum(v.values())


def fix_clip(J: np.ndarray, fps: float, budget: int) -> dict:
    base = {f.name: getattr(TARGETS["g1"], f.name) for f in dataclasses.fields(TARGETS["g1"])
            if f.name in {"swing_clear", "w_floor", "w_balance", "w_smooth_joint", "w_smooth_root", "w_swing_level",
                          "max_stride", "limit_margin", "posture_reg"}}
    params = dict(base)
    rt, Q, g, v, score = run(params, J, fps)
    fid0 = fidelity(rt, Q, J)["pose_err_cm"]
    trace = [dict(step=0, change=None, score=round(score, 3), failed=g["failed"], pose_err_cm=fid0)]
    best = (score, Q, g, params, fid0)
    tried = set()
    for step in range(1, budget + 1):
        if best[2]["passed"]:
            break
        vb = violation(best[2]["metrics"])
        improved = False
        for chk in sorted(vb, key=vb.get, reverse=True):
            if vb[chk] <= 0:
                continue
            for knob, mult in FIXES.get(chk, []):
                key = (knob, round(best[3][knob] * mult, 6))
                if key in tried:
                    continue
                tried.add(key)
                cand = dict(best[3]); cand[knob] = best[3][knob] * mult
                rt, Q, g, v, s = run(cand, J, fps)
                fid = fidelity(rt, Q, J)["pose_err_cm"]
                ok = s < best[0] - 1e-3 and fid <= fid0 + FIDELITY_TOL_CM
                trace.append(dict(step=step, target=chk, change=f"{knob} x{mult}", score=round(s, 3), failed=g["failed"],
                                  pose_err_cm=fid, accepted=ok))
                if ok:
                    best = (s, Q, g, cand, fid)
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    changed = {k: round(v, 4) for k, v in best[3].items() if abs(v - base[k]) > 1e-9}
    return dict(passed=best[2]["passed"], failed=best[2]["failed"], score=round(best[0], 3),
                start_score=trace[0]["score"], start_failed=trace[0]["failed"], params_changed=changed,
                metrics=best[2]["metrics"], pose_err_cm=best[4], trace=trace), best[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "dist/lafan_joints"))
    ap.add_argument("--out", default=str(ROOT / "dist/autofix"))
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--budget", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = [Path(a.src) / f"{c}.npz" for c in a.clips] if a.clips else sorted(Path(a.src).glob("*.npz"))
    results = {}
    for f in files:
        J, fps = load_joints(f)
        r, Q = fix_clip(J, fps, a.budget)
        np.savez_compressed(out / f"{f.stem}.npz", qpos=Q.astype(np.float32), fps=np.float32(fps))
        results[f.stem] = r
        print(f"{f.stem:26s} {'PASS' if r['passed'] else 'FAIL'}  score {r['start_score']} -> {r['score']}  "
              f"failed {r['start_failed']} -> {r['failed']}  changed {r['params_changed']}", flush=True)
        (out / "autofix.json").write_text(json.dumps(results, indent=1, default=float))
    n0 = sum(not r["start_failed"] for r in results.values())
    n1 = sum(r["passed"] for r in results.values())
    print(f"\npassing before {n0}/{len(results)}  after {n1}/{len(results)}")


if __name__ == "__main__":
    main()
