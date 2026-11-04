"""Headless check: import a motion with the add-on and compare Blender's evaluated joints to the source.

  blender -b --factory-startup --python blender_addon/verify_import.py -- data/gpu_runs/library/library/squat.npz
"""
import sys

import bpy
import numpy as np

sys.path.insert(0, __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0])
import motionmind_importer as mm  # noqa: E402

path = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
mm.register()
obj, T = mm.build(bpy.context, path, ground=False)
P, G = mm.load_motion(path)
Pw = np.einsum("ij,tkj->tki", mm.C, P)
errs, rot_errs = [], []
for t in range(0, T, max(1, T // 12)):
    bpy.context.scene.frame_set(t + 1)
    for i, n in enumerate(mm.NAMES):
        pb = obj.pose.bones[n]
        errs.append(float(np.linalg.norm(np.array(pb.head) - Pw[t, i])))
        Rw = np.array(pb.matrix.to_3x3()) @ np.array(obj.data.bones[n].matrix_local.to_3x3()).T
        Gw = mm.C @ G[t, i] @ mm.C.T
        rot_errs.append(float(np.abs(Rw - Gw).max()))
print(f"VERIFY frames={T} bones={len(mm.NAMES)} max_joint_err_m={max(errs):.6f} mean={np.mean(errs):.6f} "
      f"max_rot_err={max(rot_errs):.6f} fcurves={len(obj.animation_data.action.fcurves) if hasattr(obj.animation_data.action, 'fcurves') else 'layered'}")
