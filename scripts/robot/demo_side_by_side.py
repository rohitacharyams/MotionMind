"""Side-by-side demo: [input video] | [human SMPL + physics gate] | [robot in MuJoCo].

    py -3.12 -B scripts/robot/demo_side_by_side.py --joints data/contemp/joints/X.npz [--video phone.mp4]

Writes dist/robot/<name>_{demo.mp4, gate.json, qpos.npz}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.robot.gate import check  # noqa: E402
from src.robot.retarget import TARGETS, Retargeter, human_to_zup  # noqa: E402

W, H = 540, 720
BONES = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (7, 10), (8, 11),
         (9, 12), (9, 13), (9, 14), (12, 15), (13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21)]


def label(img, text, y=40, color=(255, 255, 255), scale=0.8):
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def human_panel(P, t, gate):
    img = np.full((H, W, 3), 24, np.uint8)
    p = P[t]
    s = H * 0.42 / max(1.0, P[..., 2].max())
    cx = W / 2 - s * p[0, 1]
    pts = [(int(cx + s * q[1]), int(H * 0.88 - s * q[2])) for q in p]
    cv2.line(img, (0, int(H * 0.88)), (W, int(H * 0.88)), (90, 90, 90), 2)
    for a, b in BONES:
        cv2.line(img, pts[a], pts[b], (80, 200, 255), 4, cv2.LINE_AA)
    for q in pts:
        cv2.circle(img, q, 5, (255, 255, 255), -1, cv2.LINE_AA)
    label(img, "2. MotionMind SMPL + physics gate")
    m = gate["metrics"]
    ok = (90, 220, 90)
    bad = (80, 80, 255)
    rows = [("joint limits", m["joint_limit_violations"] == 0, f'{m["joint_limit_violations"]} viol'),
            ("joint speed", m["max_joint_speed_ratio"] <= 1, f'{m["max_joint_speed_ratio"]:.2f}x lim'),
            ("floor pen.", "max_floor_penetration_cm" not in gate["failed"], f'{m["max_floor_penetration_cm"]} cm'),
            ("self pen.", "max_self_penetration_cm" not in gate["failed"], f'{m["max_self_penetration_cm"]} cm'),
            ("foot slide", "max_foot_slide_cm_per_s" not in gate["failed"], f'{m["max_foot_slide_cm_per_s"]} cm/s'),
            ("CoM support", "min_com_support_ratio" not in gate["failed"], f'{m["min_com_support_ratio"]:.0%}')]
    for i, (n, good, v) in enumerate(rows):
        label(img, f'{"PASS" if good else "FAIL"}  {n}: {v}', 80 + 28 * i, ok if good else bad, 0.55)
    label(img, "GATE: PASSED" if gate["passed"] else "GATE: REJECTED", H - 20,
          ok if gate["passed"] else bad, 0.9)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", required=True)
    ap.add_argument("--video")
    ap.add_argument("--robot", default="g1", choices=list(TARGETS))
    ap.add_argument("--out", default=str(ROOT / "dist" / "robot"))
    a = ap.parse_args()

    z = np.load(a.joints)
    J, fps = z["j"], float(z["fps"]) if "fps" in z else 30.0
    name = Path(a.joints).stem
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rt = Retargeter(TARGETS[a.robot])
    Q = rt.solve(J)
    gate = check(rt, Q, fps)
    np.savez_compressed(out / f"{name}_qpos.npz", qpos=Q, fps=fps, joint_names=np.array(rt.joint_names))
    (out / f"{name}_gate.json").write_text(json.dumps(gate, indent=2))
    print(json.dumps(gate, indent=2))

    P = human_to_zup(J)
    cap = cv2.VideoCapture(a.video) if a.video else None
    rt.m.vis.global_.offwidth, rt.m.vis.global_.offheight = max(W, 640), max(H, 480)
    ren = mujoco.Renderer(rt.m, H, W)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 3.2, -12, 180
    vw = cv2.VideoWriter(str(out / f"{name}_demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * 3, H))
    for t in range(len(Q)):
        if cap is not None and (ok_frame := cap.read())[0]:
            f = ok_frame[1]
            h, w = f.shape[:2]
            sc = max(W / w, H / h)
            f = cv2.resize(f, (int(w * sc), int(h * sc)))
            y0, x0 = (f.shape[0] - H) // 2, (f.shape[1] - W) // 2
            left = f[y0:y0 + H, x0:x0 + W].copy()
        else:
            left = np.full((H, W, 3), 40, np.uint8)
            label(left, "(input video)", H // 2, (160, 160, 160))
        label(left, "1. Raw phone video")

        rt.d.qpos[:] = Q[t]
        mujoco.mj_forward(rt.m, rt.d)
        cam.lookat[:] = [Q[t, 0], Q[t, 1], 0.7]
        ren.update_scene(rt.d, cam)
        right = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
        label(right, "3. Unitree G1 (MuJoCo sim)")
        label(right, "kinematic replay - simulation", H - 20, (200, 200, 200), 0.55)

        vw.write(np.hstack([left, human_panel(P, t, gate), right]))
    vw.release()
    print("wrote", out / f"{name}_demo.mp4")


if __name__ == "__main__":
    main()
