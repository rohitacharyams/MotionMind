"""Issue #172: does GMR's output for LAFAN1 walk1_subject1 frames 902-1002 depend on the clip start frame?
Retarget the same motion clipped at several start offsets and score each with the gate.
Run with: tools/ext/gmr-venv/Scripts/python.exe scripts/robot/gmr_issue172.py   (writes dist/gmr172/*.npz)
"""
from pathlib import Path

import numpy as np

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.utils.lafan1 import load_bvh_file

ROOT = Path(__file__).resolve().parents[2]
f = next((ROOT / "tools/ext/lafan/bvh").rglob("walk1_subject1.bvh"))
frames, h = load_bvh_file(str(f), format="lafan1")
out = ROOT / "dist/gmr172"
out.mkdir(parents=True, exist_ok=True)
# reproduce the issue exactly: write a CLIPPED .bvh (header + frames s..s+100) and load that file
txt = f.read_text().splitlines()
mi = txt.index("MOTION")
head, body = txt[:mi], txt[mi + 3:]
for s in (895, 898, 900, 902, 904, 906, 910):
    clip = out / f"walk1_subject1_{s}.bvh"
    clip.write_text("\n".join(head + ["MOTION", "Frames: 100", txt[mi + 2]] + body[s:s + 100]) + "\n")
    frames, h = load_bvh_file(str(clip), format="lafan1")
    rt = GMR(src_human="bvh_lafan1", tgt_robot="unitree_g1", actual_human_height=h)
    Q = np.array([rt.retarget(fr) for fr in frames])
    np.savez_compressed(out / f"start{s}.npz", qpos=Q.astype(np.float32), fps=np.float32(30))
    print(s, Q.shape, "height", round(float(h), 3), "root z median", round(float(np.median(Q[:, 2])), 3), flush=True)
raise SystemExit
for s in ():
    rt = GMR(src_human="bvh_lafan1", tgt_robot="unitree_g1", actual_human_height=h)   # fresh solver = clipped file
    Q = np.array([rt.retarget(fr) for fr in frames[s:s + 100]])
    np.savez_compressed(out / f"start{s}.npz", qpos=Q.astype(np.float32), fps=np.float32(30))
    print(s, Q.shape, "root z first/median", round(float(Q[0, 2]), 3), round(float(np.median(Q[:, 2])), 3), flush=True)
