"""Batch-retarget LAFAN1 BVH clips onto the Unitree G1 with GMR (headless) and save qpos npz.
Run with the GMR venv:  tools/ext/gmr-venv/Scripts/python.exe scripts/robot/gmr_batch.py
Clips are cut to 10 s windows (300 frames @30 fps) so the checker report stays comparable.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.utils.lafan1 import load_bvh_file

SRC = ROOT / "tools/ext/lafan/bvh"
OUT = ROOT / "dist/gmr_lafan"
CLIPS = sys.argv[1:] or ["walk1_subject1", "run1_subject2", "dance1_subject2", "dance2_subject1", "jumps1_subject1",
                         "fight1_subject2", "fallAndGetUp1_subject1", "ground1_subject1", "obstacles1_subject1",
                         "sprint1_subject2", "pushAndStumble1_subject2", "aiming1_subject1"]
WIN = 300


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in CLIPS:
        f = next(SRC.rglob(f"{name}.bvh"))
        frames, h = load_bvh_file(str(f), format="lafan1")
        rt = GMR(src_human="bvh_lafan1", tgt_robot="unitree_g1", actual_human_height=h)
        # LAFAN1 is 30 fps; same 10 s window as our run (frames 30..330); GMR solves frame by frame
        Q = np.array([rt.retarget(fr) for fr in frames[:30 + WIN]])[30:]
        np.savez_compressed(OUT / f"{name}.npz", qpos=Q.astype(np.float32), fps=np.float32(30), source="GMR " + f.name)
        print(name, Q.shape, flush=True)


if __name__ == "__main__":
    main()
