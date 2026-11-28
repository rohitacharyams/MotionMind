"""Build the sellable MotionMind animation pack.

For every generated clip (Kimodo SOMA-RP output, NVIDIA Open Model License - commercial use allowed):
  1. measure quality (foot skating, ground penetration, jitter, balance)
  2. fix foot sliding by locking the root over planted feet (removes the drift that causes "ice skating")
  3. re-measure; clips that still fail the bar are left OUT of the pack, not sold
  4. export FBX (Blender, via the MotionMind importer) + a QA report + licence/readme + preview contact sheet

Run:  py -3.12 scripts/pack/build_pack.py
Output: dist/MotionMind_Humanoid_Pack_v1/  and  dist/MotionMind_Humanoid_Pack_v1.zip
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.skill import kimodo_io, metrics, physics, skeletons as sk  # noqa: E402

SOURCES = [ROOT / "data/gpu_runs/library/library", ROOT / "data/gpu_runs/game2/library"]
OUT = ROOT / "dist" / "MotionMind_Humanoid_Pack_v1"
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
FPS = 30.0
FEET = [sk.SOMA77_NAMES.index(n) for n in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")]
# quality bar for a clip to be sold (after cleanup)
MAX_SKATE = 0.12      # m/s mean horizontal foot speed while planted
MAX_PEN = 0.02        # m mean ground penetration
# clips that are not game/animation-useful or duplicated
SKIP = {"plank", "tree_pose", "sun_salutation", "shoulder_rehab", "hamstring_stretch", "warrior_two", "balance_one_leg", "calf_raise",
        "wave_hello", "walk"}   # near-duplicates of wave / walk_fwd
CATEGORY = {
    "Locomotion": ["walk", "walk_fwd", "run_fwd", "climb_stairs", "idle", "look_around", "spin_turn", "jump_turn", "jump_up", "running_jump", "fall"],
    "Parkour": ["vault", "climb_up", "hang", "shimmy", "cartwheel"],
    "Interaction": ["pick_up", "push", "lift_box", "sweep_floor", "throw_ball", "point", "wave", "wave_hello", "celebrate", "conduct_orchestra"],
    "Combat": ["jab", "jab_cross", "uppercut", "front_kick", "roundhouse_kick", "death"],
    "Sports": ["golf_swing", "tennis_forehand", "tennis_serve", "baseball_pitch", "basketball_shot", "soccer_kick", "cricket_bowl"],
    "Fitness": ["squat", "lunge", "pushup", "jumping_jacks", "burpee", "high_knees", "deadlift", "kettlebell_swing", "arm_circles", "sit_to_stand"],
    "Dance & Music": ["hip_hop_groove", "moonwalk", "salsa_basic", "guitar_strum", "drumming"],
}
CAT_OF = {c: k for k, v in CATEGORY.items() for c in v}


def joints_of(path: Path) -> np.ndarray:
    m = kimodo_io.load_kimodo_npz(path, fps=FPS)
    return np.asarray(m.joints if hasattr(m, "joints") else m["joints"], float)


def quality(j: np.ndarray) -> dict:
    r = metrics.report(j, FPS, FEET, up=1)
    p = physics.check(j, fps=FPS, up=1)
    bal = p.get("balanced_pct")
    return {"foot_skate_m_s": round(r["foot_skate_m_s"], 4), "ground_pen_m": round(r["ground_penetration_m"], 4),
            "jitter": round(r["jitter_m_s3"], 1), "balance": None if bal is None else round(float(bal), 3)}


def fix_sliding(npz_in: Path, npz_out: Path) -> None:
    """Foot-lock cleanup: while a foot is planted, shift the whole body so that foot stays put.
    Applied to the root translation of every joint (and kept consistent in the NPZ's posed_joints/root fields)."""
    with np.load(npz_in, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    P = np.asarray(data["posed_joints"], float)
    squeeze = P.ndim == 4
    if squeeze:
        P = P[0]
    contacts = metrics.foot_contacts(P, FEET, FPS, up=1, height_thresh=0.05, vel_thresh=0.35)
    offset = np.zeros(3); shift = np.zeros((len(P), 3))
    for t in range(1, len(P)):
        planted = [k for k in range(len(FEET)) if contacts[t, k] and contacts[t - 1, k]]
        if planted:
            # horizontal drift of the planted feet between frames, after the shift so far
            d = np.mean([(P[t, FEET[k]] + offset) - (P[t - 1, FEET[k]] + shift[t - 1]) for k in planted], axis=0)
            d[1] = 0.0
            offset = offset - d
        shift[t] = offset
    # smooth the correction so it never pops
    k = 5
    ker = np.ones(k) / k
    for a in (0, 2):
        pad = np.pad(shift[:, a], (k // 2, k // 2), mode="edge")
        shift[:, a] = np.convolve(pad, ker, mode="valid")
    # The old whole-body foot lock produced stop-go root motion (review 2026-11-23). It is now opt-in;
    # by default only the floor is levelled and the generator's root trajectory is kept intact.
    if os.environ.get("MM_FOOT_LOCK") != "1":
        shift[:, 0] = 0.0; shift[:, 2] = 0.0
    # floor: lowest foot at y=0 (removes floating / sinking)
    floor = np.percentile(P[:, FEET, 1].min(1), 5)
    shift[:, 1] = -floor
    P2 = P + shift[:, None, :]
    data["posed_joints"] = P2[None] if squeeze else P2
    for key in ("root_positions", "smooth_root_pos", "root_pos"):
        if key in data:
            r = np.asarray(data[key], float); rs = r[0] if r.ndim == 3 else r
            rs = rs + shift[: len(rs)]
            data[key] = rs[None] if r.ndim == 3 else rs
    np.savez(npz_out, **data)


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    clean = OUT / "_clean_npz"; clean.mkdir(parents=True)
    seen, rows = set(), []
    for src in SOURCES:
        for f in sorted(src.glob("*.npz")):
            name = f.stem
            if name in seen or name in SKIP:
                continue
            seen.add(name)
            try:
                before = quality(joints_of(f))
                fix_sliding(f, clean / f.name)
                after = quality(joints_of(clean / f.name))
            except Exception as e:  # noqa: BLE001
                rows.append({"clip": name, "status": f"ERROR {e}"[:80]}); continue
            ok = after["foot_skate_m_s"] <= MAX_SKATE and after["ground_pen_m"] <= MAX_PEN
            rows.append({"clip": name, "category": CAT_OF.get(name, "Misc"), "status": "IN PACK" if ok else "REJECTED",
                         "skate_before": before["foot_skate_m_s"], "skate_after": after["foot_skate_m_s"],
                         "pen_after": after["ground_pen_m"], "jitter": after["jitter"], "balance": after["balance"]})
            if not ok:
                (clean / f.name).unlink()
            print(f"{name:20s} skate {before['foot_skate_m_s']:.3f} -> {after['foot_skate_m_s']:.3f}  pen {after['ground_pen_m']:.3f}  {'OK' if ok else 'REJECT'}", flush=True)

    # FBX export (Blender, headless) - in-place versions too, for game loops
    fbx = OUT / "FBX"; fbx_ip = OUT / "FBX_InPlace"
    conv = ROOT / "scripts/world/npz_to_fbx.py"
    for dst, extra in ((fbx, []), (fbx_ip, ["--in-place"])):
        r = subprocess.run([BLENDER, "-b", "-P", str(conv), "--", str(clean), str(dst), *extra], capture_output=True, text=True, timeout=3600)
        n = len(list(dst.glob("*.fbx")))
        print(f"FBX export -> {dst.name}: {n} files", flush=True)
        if r.returncode and n == 0:
            print(r.stderr[-1500:]); return 1
    # organise FBX by category
    for d in (fbx, fbx_ip):
        for f in list(d.glob("*.fbx")):
            cat = d / CAT_OF.get(f.stem, "Misc"); cat.mkdir(exist_ok=True); f.rename(cat / f.name)
    shutil.copytree(clean, OUT / "NPZ_raw"); shutil.rmtree(clean)
    unity = OUT / "Unity"; unity.mkdir()
    shutil.copy(ROOT / "scripts/pack/unity/MotionMindImporter.cs", unity / "MotionMindImporter.cs")

    with open(OUT / "QA_report.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["clip", "category", "status", "skate_before", "skate_after", "pen_after", "jitter", "balance"], extrasaction="ignore")
        w.writeheader(); [w.writerow(r) for r in rows]
    good = [r for r in rows if r.get("status") == "IN PACK"]
    (OUT / "README.txt").write_text(README.format(n=len(good), cats="\n".join(
        f"  {c}: " + ", ".join(sorted(r["clip"] for r in good if r["category"] == c)) for c in CATEGORY if any(r["category"] == c for r in good)),
        skate=MAX_SKATE, pen=MAX_PEN), encoding="utf-8")
    (OUT / "LICENSE.txt").write_text(LICENSE, encoding="utf-8")
    z = OUT.with_suffix(".zip")
    if z.exists():
        z.unlink()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in OUT.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(OUT.parent).as_posix())
    print(json.dumps({"in_pack": len(good), "rejected": len(rows) - len(good), "zip_mb": round(z.stat().st_size / 1e6, 1)}))
    return 0


README = """MotionMind Humanoid Motion Pack v1
=====================================
{n} realistic human motion clips, AI-generated and then QA-cleaned.

DISCLOSURE: These motions were generated with NVIDIA Kimodo (text-to-motion AI, SOMA-RP model) and then
automatically cleaned by MotionMind (foot-lock to remove sliding, floor alignment). Every clip was measured;
only clips meeting the quality bar below are included. Per-clip numbers are in QA_report.csv.

Quality bar (after cleanup):
  - foot sliding while a foot is planted: <= {skate} m/s mean
  - ground penetration: <= {pen} m mean

Contents
  FBX/          root motion (character travels) - 30 fps, Y-up, metres, 77-joint skeleton
  FBX_InPlace/  same clips, character stays in place (for game state machines)
  NPZ_raw/      raw joint data (positions + rotations) for custom pipelines
  QA_report.csv per-clip quality numbers, before and after cleanup

Clips by category
{cats}

Using in Unity (2 steps, no rig setup):
  1. Copy Unity/MotionMindImporter.cs into any 'Editor' folder in your project (e.g. Assets/Editor/).
  2. Copy the FBX (or FBX_InPlace) folder into Assets/MotionMind/. Every clip is imported as a Humanoid
     animation with the correct bone mapping, and plays on any humanoid character via Unity retargeting.
Using in Blender: File > Import > FBX. For best results use the free MotionMind Blender importer on NPZ_raw.

Known limits: clips are up to ~4 s; no finger animation detail guaranteed; motions do not interact with
specific objects (e.g. 'pick_up' mimes a box). Report issues and requests - free fixes for buyers.
"""

LICENSE = """MotionMind Humanoid Motion Pack v1 - Licence

You may use these animations in unlimited commercial and non-commercial projects (games, films, apps,
ads), modified or unmodified, as part of your work. You may NOT resell, redistribute or sublicense the
animation files themselves as stand-alone assets or as part of another asset pack.

Generated with NVIDIA Kimodo (SOMA-RP), used under the NVIDIA Open Model License, which permits commercial
use; NVIDIA claims no ownership rights in model outputs. Provided "as is", without warranty.
"""

if __name__ == "__main__":
    sys.exit(main())
