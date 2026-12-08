# MotionMind vs GMR on LAFAN1 (Unitree G1)

Updated 2026-12-08 (retargeter at the commit that adds this file revision: level swing sole, vertical lift-off,
toe pinning for floor poses, root temporal smoothing). Regenerate with `scripts/robot/_bench_table.py`.

Same 12 LAFAN1 clips, same 10 s window (frames 30-330 @ 30 fps), same checker (`src/robot/gate.py`).
- Ours: `scripts/robot/bvh_to_joints.py` -> `Retargeter(G1)` -> gate.
- GMR: official repo (master, cloned 2026-12-07), `bvh_lafan1` -> `unitree_g1`, scored on GMR's own G1 MJCF.
  One constant height offset per clip applied (5th pct foot height -> 0), since raw GMR output floats ~2 cm.

## Kinematic checks
| clip | floor cm ours/GMR | self-coll cm | foot slide cm/s | balance (ZMP) | pass |
|---|---|---|---|---|---|
| aiming1_subject1 | 0.3 / 0.27 | 0.0 / 0.0 | 3.3 / 63.7 | 0.943 / 0.943 | Y / n |
| dance1_subject2 | 0.02 / 0.33 | 0.0 / 1.84 | 3.4 / 9.8 | 0.92 / 0.557 | Y / n |
| dance2_subject1 | 0.53 / 0.75 | 0.22 / 1.02 | 6.0 / 35.9 | 0.897 / 0.823 | n / n |
| fallAndGetUp1_subject1 | 6.16 / 8.48 | 1.05 / 1.25 | 20.1 / 134.8 | 0.782 / 0.651 | n / n |
| fight1_subject2 | 2.3 / 1.39 | 1.41 / 0.0 | 42.9 / 169.6 | 0.592 / 0.292 | n / n |
| ground1_subject1 | 5.57 / 3.69 | 2.69 / 3.62 | 19.4 / 70.3 | 0.786 / 0.76 | n / n |
| jumps1_subject1 | 0.29 / 0.37 | 0.93 / 2.77 | 10.8 / 53.2 | 0.879 / 0.489 | n / n |
| obstacles1_subject1 | 0.32 / 1.02 | 2.63 / 3.93 | 11.2 / 42.7 | 0.76 / 0.409 | n / n |
| pushAndStumble1_subject2 | 0.38 / 0.9 | 0.0 / 0.0 | 3.5 / 27.4 | 0.896 / 0.8 | n / n |
| run1_subject2 | 0.23 / 0.53 | 0.0 / 0.0 | 5.7 / 15.2 | 0.907 / 0.733 | Y / n |
| sprint1_subject2 | 0.66 / 3.23 | 0.0 / 0.39 | 20.6 / 82.3 | 0.592 / 0.226 | n / n |
| walk1_subject1 | 0.22 / 0.88 | 0.0 / 1.3 | 3.8 / 37.8 | 0.787 / 0.743 | n / n |

Gate pass: ours 3/12, GMR 0/12. Median foot slide ours 8.4 vs GMR 48.0 cm/s; ours slides less on 12/12 clips.
Where ours is worse: floor penetration on fight1 (2.3 vs 1.39) and ground1 (5.57 vs 3.69), self-collision on fight1 (1.41 vs 0.0).

## Fidelity + physics (`scripts/robot/bench.py`), medians over the same 12 clips
| metric | ours | GMR | meaning |
|---|---|---|---|
| pose_err_cm | 10.09 | 10.07 | body-shape error vs leg-scaled human after best rotation (lower = closer to the human) |
| travel_ratio | 1.04 | 1.21 | robot pelvis path / scaled human path (1.0 = same travel) |
| residual_bw | 0.285 | 0.369 | pelvis-holding force needed while PD-tracking in MuJoCo, x body weight (lower = more physically consistent) |
| sat_frac | 0.000 | 0.002 | share of joint-steps at the torque limit |
| track_rad | 0.037 | 0.061 | RMS joint tracking error with assist |
| survive_s | 1.43 | 1.27 | seconds before falling with joint PD only |

Both simulated on the same G1 MJCF with Unitree torque limits.

## Caveats (must be stated whenever this is quoted)
- Fidelity: equal (10.09 vs 10.07 cm). Our foot locking / stride limit / speed clamp do not make the motion measurably
  less faithful to the human on this metric. The metric is body shape after removing global rotation; it does not
  score global root trajectory (see travel_ratio).
- Physics: joint PD with a pelvis-holding force (residual-force metric). Neither output has been tracked by a trained
  policy (BeyondMimic etc.), which is the real test. Without assist, both fall in ~1.3-1.4 s; plain joint PD has no
  balance controller, so survive_s says nothing about whether a policy could track either.
- travel_ratio: GMR is ~1.2 on every clip, consistent with a different root-scaling convention (GMR scales by human
  height; we compare against leg-length scaling), not random error.
- Joint limits differ: GMR's own G1 model is tighter (hips +-1.57 vs up to +-2.9 rad in ours). Our joint speed is
  clamped at 0.90 of the limit by construction.
- The checker and retargeter were written by the same person; thresholds were not tuned on LAFAN1, but this is not an
  independent benchmark. 12 clips, one 10 s window each.
