import json, sys
from pathlib import Path
import numpy as np, mujoco
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.robot.retarget import TARGETS, Retargeter

a = json.load(open("dist/qa_lafan_ours/report.json"))["clips"]
b = {r["clip"]: r for r in json.load(open("dist/qa_lafan_gmr_g/report.json"))["clips"]}
keys = ["max_floor_penetration_cm", "max_self_penetration_cm", "max_foot_slide_cm_per_s", "min_zmp_support_ratio", "max_joint_speed_ratio"]
for r in a:
    g = b[r["clip"]]
    print(f"{r['clip']:26s}", " | ".join(f"{k.split('_')[1][:5]} {r.get(k)}/{g.get(k)}" for k in keys))

rt = Retargeter(TARGETS["g1_gmr"]); m, d = rt.m, rt.d
Q = np.load("dist/gmr_lafan/walk1_subject1.npz")["qpos"].astype(float)
fh = rt.foot_heights(Q)
print("GMR walk: root z p5/p50", np.percentile(Q[:, 2], [5, 50]).round(3), "foot h p1/p5/p50", np.percentile(fh, [1, 5, 50]).round(3))
print("foot geoms:", [(m.body(m.geom_bodyid[g]).name, int(m.geom_type[g])) for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name in ("left_ankle_roll_link", "left_toe_link")])
d.qpos[:] = Q[100]; mujoco.mj_forward(m, d)
pairs = sorted({(m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name, round(-c.dist * 100, 1)) for c in d.contact[:d.ncon] if c.dist < 0 and frozenset((c.geom1, c.geom2)) not in rt.rest_pairs}, key=lambda x: -x[2])[:6]
print("self contacts frame 100:", pairs)
