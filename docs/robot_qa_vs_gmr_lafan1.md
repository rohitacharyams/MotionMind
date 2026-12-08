# MotionMind vs GMR on LAFAN1 (Unitree G1), 2026-12-07

Same 12 LAFAN1 clips, same 10 s window (frames 30-330 @ 30 fps), same checker (`src/robot/gate.py`).
- Ours: `scripts/robot/bvh_to_joints.py` -> `Retargeter(G1)` -> gate.
- GMR: official repo (master, cloned 2026-12-07), `bvh_lafan1` -> `unitree_g1`, scored on GMR's own G1 MJCF.
  One constant height offset per clip applied (5th pct foot height -> 0), since raw GMR output floats ~2 cm.

| clip | floor cm ours/GMR | self-coll cm | foot slide cm/s | balance (ZMP) | joint speed |
|---|---|---|---|---|---|
| aiming1_subject1 | 0.7 / 0.27 | 0.65 / 0.0 | 28.0 / 63.7 | 0.963 / 0.943 | 0.53 / 0.34 |
| dance1_subject2 | 0.02 / 0.33 | 0.0 / 1.84 | 2.6 / 9.8 | 0.913 / 0.557 | 0.46 / 0.46 |
| dance2_subject1 | 0.17 / 0.75 | 0.0 / 1.02 | 4.4 / 35.9 | 0.887 / 0.823 | 0.90 / 0.95 |
| fallAndGetUp1_subject1 | 10.3 / 8.48 | 1.15 / 1.25 | 87.7 / 134.8 | 0.81 / 0.651 | 0.90 / 1.09 |
| fight1_subject2 | 0.36 / 1.39 | 1.71 / 0.0 | 241.5 / 169.6 | 0.663 / 0.292 | 0.83 / 1.16 |
| ground1_subject1 | 0.28 / 3.69 | 0.41 / 3.62 | 9.3 / 70.3 | 0.83 / 0.76 | 0.74 / 0.61 |
| jumps1_subject1 | 0.04 / 0.37 | 0.0 / 2.77 | 8.0 / 53.2 | 0.90 / 0.489 | 0.68 / 0.66 |
| obstacles1_subject1 | 0.08 / 1.02 | 0.0 / 3.93 | 4.5 / 42.7 | 0.784 / 0.409 | 0.90 / 0.48 |
| pushAndStumble1_subject2 | 0.28 / 0.9 | 0.0 / 0.0 | 3.7 / 27.4 | 0.90 / 0.80 | 0.80 / 0.55 |
| run1_subject2 | 0.13 / 0.53 | 0.0 / 0.0 | 5.7 / 15.2 | 0.89 / 0.733 | 0.61 / 0.41 |
| sprint1_subject2 | 0.22 / 3.23 | 0.0 / 0.39 | 10.6 / 82.3 | 0.618 / 0.226 | 0.90 / 0.81 |
| walk1_subject1 | 0.15 / 0.88 | 0.0 / 1.3 | 3.8 / 37.8 | 0.833 / 0.743 | 0.90 / 0.37 |

Gate pass: ours 3/12 (dance1, jumps1, pushAndStumble1), GMR 0/12.

## Caveats (must be stated whenever this is quoted)
- Kinematic checks only. Neither output has been tracked by a policy (BeyondMimic etc.), which is the real test.
- NOT measured: fidelity to the human (pose/trajectory error). Our retargeter deliberately changes the motion
  (stride limit, foot locking, re-anchoring the root, joint-speed clamp at 90% of the limit), so it can win these
  checks partly by deviating from the source. GMR is tuned for tracking fidelity, not for these checks.
- Our joint-speed numbers are capped at 0.90 by construction (clamp), so that column is not a fair comparison.
- The checker and the retargeter were written by the same person; thresholds were not tuned on LAFAN1, but this
  is not an independent benchmark.
- 12 clips, one 10 s window each.
