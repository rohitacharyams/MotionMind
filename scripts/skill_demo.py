"""Learner-vs-expert squat coaching demo.

  # synthetic learner (shallow squat, slower) - no camera needed
  py -3.12 scripts/skill_demo.py --expert data/gpu_runs/kimodo_skills/squat/squat.npz --synthetic
  # real learner video -> MediaPipe Pose (downloads the model once)
  py -3.12 scripts/skill_demo.py --expert .../squat.npz --video my_squat.mp4

Writes <out>/feedback.json and <out>/compare.mp4 (learner red-highlighted vs expert).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.skill import feedback, kimodo_io, phases, skeletons as sk  # noqa: E402
from src.skill.render import draw_views, write_mp4  # noqa: E402

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
FEET = [sk.BODY.index("l_ankle"), sk.BODY.index("r_ankle")]


def height(b: np.ndarray) -> float:
    return float(np.median(b[:, sk.BODY.index("nose"), 1] - b[:, FEET, 1].min(1)))


def align(b: np.ndarray, ref_height: float, ref_facing: np.ndarray | None = None) -> np.ndarray:
    """Floor at y=0, mid-hip at x=z=0 (per frame), scaled to ref_height, yaw-matched."""
    b = b.copy()
    b[..., 1] -= np.percentile(b[:, FEET, 1], 2)
    b[..., [0, 2]] -= b[:, :1, [0, 2]]
    b *= ref_height / max(height(b), 1e-6)
    if ref_facing is not None:
        h = b[0, sk.BODY.index("l_hip")] - b[0, sk.BODY.index("r_hip")]
        ang = np.arctan2(ref_facing[2], ref_facing[0]) - np.arctan2(h[2], h[0])
        c, s = np.cos(ang), np.sin(ang)
        x, z = b[..., 0].copy(), b[..., 2].copy()
        b[..., 0], b[..., 2] = c * x - s * z, s * x + c * z
    return b


def synthetic_learner(expert: np.ndarray, raise_m: float = 0.12, seed: int = 0) -> np.ndarray:
    """Slower, shallower squat: everything above the ankles stays higher at the bottom."""
    T = len(expert)
    t = np.linspace(0, T - 1, int(T * 1.3))
    warped = np.stack([np.stack([np.interp(t, np.arange(T), expert[:, j, a]) for a in range(3)], -1)
                       for j in range(expert.shape[1])], 1)
    hip_y = warped[:, 0, 1]
    depth = (hip_y.max() - hip_y) / max(np.ptp(hip_y), 1e-6)          # 0 standing .. 1 bottom
    w = np.ones(warped.shape[1])
    w[FEET] = 0.0
    w[[sk.BODY.index("l_knee"), sk.BODY.index("r_knee")]] = 0.5
    warped[..., 1] += raise_m * depth[:, None] * w[None]
    return warped + np.random.default_rng(seed).normal(0, 0.004, warped.shape)


def video_to_body(path: Path) -> tuple[np.ndarray, float]:
    import cv2
    import mediapipe as mp
    model = ROOT / "data" / "models" / "pose_landmarker_full.task"
    if not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model)
    vision = mp.tasks.vision
    opts = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, i = [], 0
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            r = lm.detect_for_video(img, int(i * 1000 / fps))
            if r.pose_world_landmarks:
                out.append([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]])
            i += 1
    if len(out) < 10:
        raise SystemExit(f"pose found in only {len(out)} frames of {path}")
    return sk.mediapipe_to_body(np.array(out)), fps


def sentence(issue: dict) -> str:
    j = sk.PRETTY[issue["joint"]]
    dx, dy, dz = (abs(v) * 100 for v in issue["offset"])
    t = issue["expert_time_s"]
    if issue["axis"] == "y":
        return f"{j} {dy:.0f} cm too {'high' if issue['offset'][1] > 0 else 'low'} at {t:.1f}s of the expert move"
    side = "sideways" if issue["axis"] == "x" else "forward/back"
    return f"{j} {max(dx, dz):.0f} cm off {side} at {t:.1f}s of the expert move"


def progress(b: np.ndarray) -> np.ndarray:
    """Time-alignment features: normalised hip height + root-centred posture."""
    hy = b[:, 0, 1]
    p = (hy.max() - hy) / max(np.ptp(hy), 1e-6)
    rc = b - b[:, :1]
    return np.concatenate([np.repeat(p[:, None, None], 3, 2) * 2.0, rc], 1)


def resample(body: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    if abs(src_fps - dst_fps) <= 1:
        return body
    T = len(body)
    t = np.arange(0, T - 1, src_fps / dst_fps)
    return np.stack([np.stack([np.interp(t, np.arange(T), body[:, j, k]) for k in range(3)], -1)
                     for j in range(body.shape[1])], 1)


def coach(expert_raw: np.ndarray, learner_raw: np.ndarray, fps: float, tol_cm: float = 5.0):
    """Both (T,14,3) y-up at the same fps. Returns (report, aligned learner, aligned expert)."""
    E = align(expert_raw, height(expert_raw))
    facing = E[0, sk.BODY.index("l_hip")] - E[0, sk.BODY.index("r_hip")]
    L = align(learner_raw, height(expert_raw), facing)
    segs = phases.segment(E, fps)
    r = feedback.compare(L, E, sk.BODY, phases=segs, fps=fps, top_k=2,
                         tol=tol_cm / 100, normalize=False,
                         align_learner=progress(L), align_expert=progress(E))
    seen, tips = set(), []
    for iss in r["issues"]:
        key = (iss["joint"], iss["axis"])
        if key not in seen:
            seen.add(key)
            tips.append(sentence(iss))
    return {"similarity": r["similarity"], "phases": segs, "tips": tips[:5], "issues": r["issues"]}, L, E


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video")
    g.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="data/demo/squat")
    ap.add_argument("--tol-cm", type=float, default=5.0)
    a = ap.parse_args()

    em = kimodo_io.load_kimodo_npz(a.expert)
    expert_raw = sk.soma77_to_body(em.joints)
    if a.synthetic:
        learner_raw, lfps = synthetic_learner(expert_raw), em.fps
    else:
        learner_raw, lfps = video_to_body(Path(a.video))
        learner_raw = resample(learner_raw, lfps, em.fps)
    rep, L, E = coach(expert_raw, learner_raw, em.fps, a.tol_cm)
    r = {"issues": rep["issues"]}
    tips = rep["tips"]
    report = {"expert": a.expert, "learner": "synthetic" if a.synthetic else a.video, **rep}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "feedback.json").write_text(json.dumps(report, indent=1, default=int))
    print(json.dumps({k: report[k] for k in ("similarity", "tips")}, indent=1))

    # side-by-side video along the DTW path: learner (white, red circles on flagged joints) over expert (green)
    _, path = feedback.dtw(progress(L), progress(E))
    flagged = [sk.BODY.index(i["joint"]) for i in r["issues"][:3]]
    ref_all = np.concatenate([L.reshape(-1, 3), E.reshape(-1, 3)])
    frames, last = [], -1
    for li, ei in path:
        if li == last:
            continue
        last = li
        frames.append(draw_views(
            [(E[ei], sk.BODY_BONES, (90, 200, 90)), (L[li], sk.BODY_BONES, (235, 235, 235))],
            highlight={"layer": 1, "idx": flagged}, ref_all=ref_all,
            labels=["green = expert (Kimodo)   white = learner"] + tips[:2]))
    write_mp4(str(out / "compare.mp4"), frames, em.fps)
    print("wrote", out / "compare.mp4", "and", out / "feedback.json")


if __name__ == "__main__":
    main()
