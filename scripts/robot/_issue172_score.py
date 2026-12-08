import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.robot.gate import check
from src.robot.retarget import TARGETS, Retargeter

rt = Retargeter(TARGETS["g1_gmr"])
D = Path("dist/gmr172")
Qs = {}
for f in sorted(D.glob("start*.npz")):
    s = int(f.stem[5:]); Q = np.load(f)["qpos"].astype(float)
    Q[:, 2] -= np.percentile(rt.foot_heights(Q).min(1), 5)
    Qs[s] = Q
    g = check(rt, Q, 30.0)["metrics"]
    print(s, {k: g[k] for k in ("max_foot_slide_cm_per_s", "max_self_penetration_cm", "min_zmp_support_ratio", "max_joint_speed_ratio")})
# same source frame, different clip start: does the solution differ?
ref = Qs[902]
for s, Q in Qs.items():
    off = s - 902
    a = slice(max(0, off), 100 + min(0, off)); b = slice(max(0, -off), 100 - max(0, off))
    if off == 0: continue
    dq = np.abs(Q[b, 7:] - ref[a, 7:])
    print(f"start {s} vs 902: overlapping frames max joint diff {np.degrees(dq.max()):.1f} deg, first-5-frames {np.degrees(dq[:5].max()):.1f} deg, after 10 frames {np.degrees(dq[10:].max()):.2f} deg")
