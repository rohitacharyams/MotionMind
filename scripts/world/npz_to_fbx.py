"""Batch-convert Kimodo / MotionMind motions (.npz) to FBX for Unity (Humanoid import).

Run headless:
  blender -b -P scripts/world/npz_to_fbx.py -- <in_dir_or_file> <out_dir> [--in-place]
Uses the MotionMind Blender importer (blender_addon/motionmind_importer.py) so the result matches it exactly.
"""
import os
import sys

import bpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "blender_addon"))
import motionmind_importer as mm  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
in_place = "--in-place" in argv
os.makedirs(out, exist_ok=True)
files = [os.path.join(src, f) for f in sorted(os.listdir(src)) if f.endswith(".npz")] if os.path.isdir(src) else [src]

for f in files:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    name = os.path.splitext(os.path.basename(f))[0]
    obj, T = mm.build(bpy.context, f, root_motion=not in_place)
    obj.animation_data.action.name = name
    dst = os.path.join(out, name + ".fbx")
    bpy.ops.export_scene.fbx(filepath=dst, use_selection=False, object_types={"ARMATURE"}, add_leaf_bones=False,
                             bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                             bake_anim_simplify_factor=0.0, axis_forward="-Z", axis_up="Y", apply_unit_scale=True)
    print(f"[npz_to_fbx] {name}: {T} frames -> {dst}", flush=True)
