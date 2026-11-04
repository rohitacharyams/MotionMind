"""MotionMind Importer: bring Kimodo / MotionMind motion (.npz) into Blender as an animated armature.

Install: Edit > Preferences > Add-ons > Install from Disk... > pick this file (or the zipped folder).
Use:     File > Import > MotionMind motion (.npz)

Works with Kimodo NPZ output (posed_joints [T,J,3] + global_rot_mats [T,J,3,3], SOMA 77-joint skeleton).
Code: MIT. Motions and models you import keep their own licences.
"""
bl_info = {
    "name": "MotionMind Importer",
    "author": "MotionMind contributors",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "File > Import > MotionMind motion (.npz)",
    "description": "Import AI-generated human motion (Kimodo / MotionMind .npz) as an animated armature",
    "category": "Import-Export",
}

import os

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Quaternion, Vector


def _soma77():
    out = [("Hips", None), ("Spine1", "Hips"), ("Spine2", "Spine1"), ("Chest", "Spine2"),
           ("Neck1", "Chest"), ("Neck2", "Neck1"), ("Head", "Neck2"), ("HeadEnd", "Head"),
           ("Jaw", "Head"), ("LeftEye", "Head"), ("RightEye", "Head")]
    for s in ("Left", "Right"):
        out += [(f"{s}Shoulder", "Chest"), (f"{s}Arm", f"{s}Shoulder"),
                (f"{s}ForeArm", f"{s}Arm"), (f"{s}Hand", f"{s}ForeArm")]
        chain = [f"{s}HandThumb{i}" for i in (1, 2, 3)] + [f"{s}HandThumbEnd"]
        out += list(zip(chain, [f"{s}Hand"] + chain[:-1]))
        for f in ("Index", "Middle", "Ring", "Pinky"):
            chain = [f"{s}Hand{f}{i}" for i in (1, 2, 3, 4)] + [f"{s}Hand{f}End"]
            out += list(zip(chain, [f"{s}Hand"] + chain[:-1]))
    for s in ("Left", "Right"):
        chain = [f"{s}Leg", f"{s}Shin", f"{s}Foot", f"{s}ToeBase", f"{s}ToeEnd"]
        out += list(zip(chain, ["Hips"] + chain[:-1]))
    return out


SOMA77 = _soma77()
NAMES = [n for n, _ in SOMA77]
PARENT = {n: p for n, p in SOMA77}
# Kimodo is y-up (+z forward); Blender is z-up (-y forward). Rotate +90 deg about X.
C = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def load_motion(path):
    with np.load(path, allow_pickle=False) as z:
        if "posed_joints" not in z or "global_rot_mats" not in z:
            raise ValueError("not a Kimodo motion: needs posed_joints and global_rot_mats")
        P = np.asarray(z["posed_joints"], float)
        G = np.asarray(z["global_rot_mats"], float)
    if P.ndim == 4:
        P, G = P[0], G[0]
    if P.shape[1] != 77:
        raise ValueError(f"expected the 77-joint SOMA skeleton, got {P.shape[1]} joints")
    return P, G


def rest_pose(P, G):
    """T-pose joint positions rebuilt from constant parent-frame bone offsets."""
    idx = {n: i for i, n in enumerate(NAMES)}
    rest = np.zeros((77, 3))
    for c, p in SOMA77:
        if p:
            off = G[0, idx[p]].T @ (P[0, idx[c]] - P[0, idx[p]])
            rest[idx[c]] = rest[idx[p]] + off
    return rest


def build(context, path, scale=1.0, fps_override=0.0, ground=True, root_motion=True):
    P, G = load_motion(path)
    T = len(P)
    idx = {n: i for i, n in enumerate(NAMES)}
    rest = rest_pose(P, G)
    Pw = np.einsum("ij,tkj->tki", C, P) * scale                 # world positions, z-up
    Gw = np.einsum("ij,tkjl,ml->tkim", C, G, C)                  # world rotations, z-up
    restw = (rest @ C.T) * scale
    if ground:
        floor = float(np.percentile(Pw[:, [idx[n] for n in ("LeftToeEnd", "RightToeEnd", "LeftFoot", "RightFoot")], 2].min(1), 5))
        Pw[..., 2] -= floor
        restw[:, 2] -= restw[:, 2].min()
    if not root_motion:
        Pw[..., :2] -= Pw[:, idx["Hips"]:idx["Hips"] + 1, :2]

    name = os.path.splitext(os.path.basename(path))[0]
    arm = bpy.data.armatures.new(f"{name}_rig")
    obj = bpy.data.objects.new(name, arm)
    context.collection.objects.link(obj)
    context.view_layer.objects.active = obj
    obj.show_in_front = True
    arm.display_type = "STICK"

    # Bones point along their first child (rest pose); leaves keep their parent's direction.
    kids = {}
    for c, p in SOMA77:
        if p:
            kids.setdefault(p, []).append(c)
    bpy.ops.object.mode_set(mode="EDIT")
    for n in NAMES:
        head = Vector(restw[idx[n]])
        if n in kids:
            tail = Vector(restw[idx[kids[n][0]]]) if n not in ("Hips", "Chest", "Head") else head + Vector((0, 0, 0.1 * scale))
        else:
            p = PARENT[n]
            d = Vector(restw[idx[n]]) - Vector(restw[idx[p]])
            tail = head + (d.normalized() * max(d.length * 0.5, 0.02 * scale) if d.length > 1e-6 else Vector((0, 0, 0.03 * scale)))
        if (tail - head).length < 1e-4:
            tail = head + Vector((0, 0, 0.02 * scale))
        b = arm.edit_bones.new(n)
        b.head, b.tail = head, tail
    for n in NAMES:
        if PARENT[n]:
            arm.edit_bones[n].parent = arm.edit_bones[PARENT[n]]
    bpy.ops.object.mode_set(mode="OBJECT")

    # Rest world orientation of each bone (Blender bone frame); motion global rotation is a delta from the T-pose.
    bones = obj.data.bones
    rest_mat = {n: bones[n].matrix_local.copy() for n in NAMES}
    R0 = {n: rest_mat[n].to_3x3() for n in NAMES}
    rel_inv = {n: (rest_mat[PARENT[n]].inverted() @ rest_mat[n]).inverted() if PARENT[n] else rest_mat[n].inverted()
               for n in NAMES}
    fps = fps_override or 30.0
    scene = context.scene
    scene.render.fps = int(round(fps))
    scene.frame_start, scene.frame_end = 1, T
    for pb in obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    prev = {}
    for t in range(T):
        pose = {}
        for n in NAMES:                                          # parents always precede children
            M = (Matrix(Gw[t, idx[n]].tolist()) @ R0[n]).to_4x4()
            M.translation = Vector(Pw[t, idx[n]])
            pose[n] = M
            p = PARENT[n]
            # Blender: pose(b) = pose(parent) @ rest_rel(b) @ basis(b)  ->  basis = rest_rel^-1 @ pose(parent)^-1 @ pose(b)
            basis = rel_inv[n] @ (pose[p].inverted() @ M if p else M)
            pb = obj.pose.bones[n]
            q = basis.to_quaternion()
            if n in prev and q.dot(prev[n]) < 0:              # hemisphere continuity: no 360-degree flips
                q.negate()
            prev[n] = q
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=t + 1, group=n)
            if p is None:
                pb.location = basis.to_translation()
                pb.keyframe_insert("location", frame=t + 1, group=n)
    return obj, T


class IMPORT_OT_motionmind(bpy.types.Operator, ImportHelper):
    """Import a Kimodo / MotionMind motion (.npz) as an animated armature"""
    bl_idname = "import_anim.motionmind_npz"
    bl_label = "Import MotionMind motion"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".npz"
    filter_glob: StringProperty(default="*.npz", options={"HIDDEN"})
    scale: FloatProperty(name="Scale", default=1.0, min=0.01, max=100.0)
    ground: BoolProperty(name="Put feet on the floor", default=True)
    root_motion: BoolProperty(name="Keep root motion", default=True,
                              description="Off = motion stays in place (useful for game loops)")

    def execute(self, context):
        try:
            obj, n = build(context, self.filepath, self.scale, 0.0, self.ground, self.root_motion)
        except Exception as e:
            self.report({"ERROR"}, f"MotionMind import failed: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported {obj.name}: {n} frames")
        return {"FINISHED"}


def _menu(self, context):
    self.layout.operator(IMPORT_OT_motionmind.bl_idname, text="MotionMind motion (.npz)")


def register():
    bpy.utils.register_class(IMPORT_OT_motionmind)
    bpy.types.TOPBAR_MT_file_import.append(_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(_menu)
    bpy.utils.unregister_class(IMPORT_OT_motionmind)


if __name__ == "__main__":
    register()
