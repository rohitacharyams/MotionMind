"""Benchmark two retargeters on the same clips: fidelity to the human + physics tracking in MuJoCo.

    py -3.12 -B scripts/robot/bench.py            # ours vs GMR on dist/lafan_joints
Writes dist/bench/bench.json and prints a table.

Fidelity (kinematic, no physics):
  pose_err_cm  - per frame, pelvis-centred robot body positions vs the human joints they target
                 (human scaled by leg length), after the best rigid rotation (Kabsch, no scale). Mean cm.
  travel_ratio - robot pelvis horizontal path length / scaled human pelvis path length (1.0 = same travel).

Physics (both outputs simulated on the SAME G1 model, real Unitree torque limits, no learned policy):
  Joint PD tracking: tau = kp (q_ref - q) + kd (qd_ref - qd), kp = 2 * torque_limit, kd = kp / 20, clamped
  to the joint's torque limit.
  residual_bw  - "assisted" run: a virtual spring holds the pelvis on its reference; mean |force| as a
                 fraction of body weight. Lower = the motion is more physically self-consistent
                 (residual-force metric used in physics-based character animation).
  sat_frac     - fraction of joint-steps where the PD torque hit the torque limit (assisted run).
  track_rad    - RMS joint tracking error, rad (assisted run).
  survive_s    - "unassisted" run: seconds until the robot falls (pelvis < 55% of start height or
                 tilt > 60 deg). Joint PD alone has no balance controller, so short times are expected;
                 it is only meaningful as a comparison between two references of the same clip.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.robot.retarget import SMPL, TARGETS, Retargeter, human_to_zup, load_joints  # noqa: E402

HUMAN = ROOT / "dist/lafan_joints"
GMR = ROOT / "dist/gmr_lafan_grounded"
OURS = ROOT / "dist/ours_lafan"
OUT = ROOT / "dist/bench"


def kabsch_err(A: np.ndarray, B: np.ndarray) -> float:
    """Mean distance between point sets after the best rotation of B onto A (both centred)."""
    H = B.T @ A
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return float(np.linalg.norm(A - B @ R.T, axis=1).mean())


def fidelity(rt: Retargeter, Q: np.ndarray, J: np.ndarray) -> dict:
    m, d = rt.m, rt.d
    H = human_to_zup(J)
    leg = np.median(np.linalg.norm(H[:, SMPL["l_hip"]] - H[:, SMPL["l_knee"]], axis=1)
                    + np.linalg.norm(H[:, SMPL["l_knee"]] - H[:, SMPL["l_ankle"]], axis=1))
    s = rt.robot_leg / leg
    names = list(rt.t.body_map)
    bid = [m.body(b).id for b in names]
    jid = [rt.t.body_map[b][0] for b in names]
    errs, rp = [], []
    for t, q in enumerate(Q):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        R = d.xpos[bid].copy()
        rp.append(R[0, :2].copy())
        A = (H[t, jid] - H[t, SMPL["pelvis"]]) * s
        errs.append(kabsch_err(A, R - R[0]))
    rp = np.array(rp)
    hp = H[:, SMPL["pelvis"], :2] * s
    path = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    return dict(pose_err_cm=round(np.mean(errs) * 100, 2), travel_ratio=round(path(rp) / max(path(hp), 1e-6), 3))


def simulate(m: mujoco.MjModel, Q: np.ndarray, fps: float, assist: bool) -> dict:
    d = mujoco.MjData(m)
    hinge = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
    qa = np.array([m.jnt_qposadr[i] for i in hinge])
    da = np.array([m.jnt_dofadr[i] for i in hinge])
    lim = np.array([m.jnt_actfrcrange[i][1] if m.jnt_actfrclimited[i] else 100.0 for i in hinge])
    kp, kd = 2.0 * lim, 0.1 * lim
    pelvis = m.body("pelvis").id
    weight = float(m.body_subtreemass[1]) * 9.81
    n = len(Q)
    Qd = np.gradient(Q[:, qa], 1 / fps, axis=0)
    Pd = np.gradient(Q[:, :3], 1 / fps, axis=0)
    d.qpos[:] = Q[0]
    d.qvel[:] = 0
    d.qvel[da] = Qd[0]
    mujoco.mj_forward(m, d)
    h0 = d.xpos[pelvis][2]
    sub = max(1, int(round(1 / fps / m.opt.timestep)))
    res, sat, terr = [], 0, []
    for t in range(n - 1):
        for k in range(sub):
            a = k / sub
            qr = (1 - a) * Q[t, qa] + a * Q[t + 1, qa]
            qdr = (1 - a) * Qd[t] + a * Qd[t + 1]
            tau = kp * (qr - d.qpos[qa]) + kd * (qdr - d.qvel[da])
            sat += int((np.abs(tau) >= lim).sum())
            d.qfrc_applied[:] = 0
            d.qfrc_applied[da] = np.clip(tau, -lim, lim)
            d.xfrc_applied[:] = 0
            if assist:
                pr = (1 - a) * Q[t, :3] + a * Q[t + 1, :3]
                vr = (1 - a) * Pd[t] + a * Pd[t + 1]
                F = 3000 * (pr - d.qpos[:3]) + 300 * (vr - d.qvel[:3])
                qref = Q[t + 1, 3:7] if a > 0.5 else Q[t, 3:7]
                dq = np.zeros(3)
                mujoco.mju_subQuat(dq, qref, d.qpos[3:7])          # body-frame rotation error
                Rb = d.xmat[pelvis].reshape(3, 3)
                Tq = Rb @ (600 * dq) - 60 * (Rb @ d.qvel[3:6])
                d.xfrc_applied[pelvis, :3] = F
                d.xfrc_applied[pelvis, 3:] = Tq
                res.append(np.linalg.norm(F) / weight)
            mujoco.mj_step(m, d)
        terr.append(np.sqrt(np.mean((d.qpos[qa] - Q[t + 1, qa]) ** 2)))
        if not assist:
            up = d.xmat[pelvis].reshape(3, 3)[:, 2] @ np.array([0, 0, 1.0])
            if d.xpos[pelvis][2] < 0.55 * h0 or up < 0.5 or not np.isfinite(d.qpos).all():
                return dict(survive_s=round((t + 1) / fps, 2))
    if not assist:
        return dict(survive_s=round((n - 1) / fps, 2))
    steps = (n - 1) * sub
    return dict(residual_bw=round(float(np.mean(res)), 3), sat_frac=round(sat / (steps * len(qa)), 4),
                track_rad=round(float(np.mean(terr)), 4))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    OURS.mkdir(parents=True, exist_ok=True)
    rt_ours, rt_gmr = Retargeter(TARGETS["g1"]), Retargeter(TARGETS["g1_gmr"])
    sim_model = mujoco.MjModel.from_xml_path(str(TARGETS["g1"].mjcf))   # same physics for both
    rows = []
    clips = sys.argv[1:] or sorted(p.stem for p in GMR.glob("*.npz"))
    for c in clips:
        J, fps = load_joints(HUMAN / f"{c}.npz")
        f = OURS / f"{c}.npz"
        if f.exists():
            Qo = np.load(f)["qpos"].astype(float)
        else:
            Qo = rt_ours.solve(J, fps)
            np.savez_compressed(f, qpos=Qo.astype(np.float32), fps=np.float32(fps))
        Qg = np.load(GMR / f"{c}.npz")["qpos"].astype(float)
        n = min(len(Qo), len(Qg), len(J))
        Qo, Qg, J = Qo[:n], Qg[:n], J[:n]
        row = dict(clip=c)
        for tag, rt, Q in (("ours", rt_ours, Qo), ("gmr", rt_gmr, Qg)):
            r = fidelity(rt, Q, J)
            r.update(simulate(sim_model, Q, fps, assist=True))
            r.update(simulate(sim_model, Q, fps, assist=False))
            row[tag] = r
        rows.append(row)
        print(c, "ours", row["ours"], "| gmr", row["gmr"], flush=True)
    (OUT / "bench.json").write_text(json.dumps(rows, indent=1))
    keys = ["pose_err_cm", "travel_ratio", "residual_bw", "sat_frac", "track_rad", "survive_s"]
    print("\nmedian over clips (ours / gmr):")
    for k in keys:
        print(f"  {k:13s} {np.median([r['ours'][k] for r in rows]):.3f} / {np.median([r['gmr'][k] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
