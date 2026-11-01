"""Kaggle GPU job: skin Kimodo motions onto the SOMA body mesh and render a
cinematic reel with Blender Cycles on the T4 (CUDA). No HF token needed.

Input : private dataset with <skill>.npz files from the generation job.
Output: /kaggle/working/reel/<skill>.mp4 and reel.mp4 (1080x1920, 30 fps).
"""
import glob
import json
import os
import subprocess
import sys
import time

REEL = ["squat", "jab"]          # order in the final reel
SAMPLES = int(os.environ.get("SAMPLES", "96"))
W, H = 1080, 1920
BLENDER = "https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz"


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


t0 = time.time()
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
npz = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob("/kaggle/input/**/*.npz", recursive=True)}
print("motions:", sorted(npz), flush=True)
missing = [s for s in REEL if s not in npz]
if missing:
    raise SystemExit(f"missing motions {missing}")

# 1) skin with Kimodo's SOMA skin (CPU is fine for 120 frames)
sh("git clone --depth 1 https://github.com/nv-tlabs/kimodo.git /kaggle/temp/kimodo")
os.environ["SKIP_MOTION_CORRECTION_IN_SETUP"] = "1"
sh(f"{sys.executable} -m pip install -q /kaggle/temp/kimodo")
import importlib.util  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from kimodo.skeleton import SOMASkeleton77  # noqa: E402

# kimodo.viz/__init__ imports the viser web UI; load only the skinning module
_spec = importlib.util.spec_from_file_location("soma_skin", "/kaggle/temp/kimodo/kimodo/viz/soma_skin.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SOMASkin = _mod.SOMASkin

skin = SOMASkin(SOMASkeleton77())
mesh_dir = "/kaggle/temp/mesh"
os.makedirs(mesh_dir, exist_ok=True)
for s in REEL:
    with np.load(npz[s], allow_pickle=False) as z:
        rots = torch.tensor(z["global_rot_mats"], dtype=torch.float)
        pos = torch.tensor(z["posed_joints"], dtype=torch.float)
    with torch.no_grad():
        v = skin.skin(rots, pos, rot_is_global=True).numpy().astype(np.float32)
    np.savez(f"{mesh_dir}/{s}.npz", verts=v, faces=skin.faces.cpu().numpy().astype(np.int32))
    print(s, "verts", v.shape, flush=True)

# 2) Blender
if not os.path.exists("/kaggle/temp/blender/blender"):
    sh(f"curl -sL {BLENDER} | tar -xJ -C /kaggle/temp && mv /kaggle/temp/blender-4.2.3-linux-x64 /kaggle/temp/blender")
here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/kaggle/src"
scene_py = "/kaggle/temp/render_scene.py"
with open(scene_py, "w") as f:
    f.write(SCENE_SRC := r'''
import bpy, math, sys, numpy as np, os
from mathutils import Vector
args = sys.argv[sys.argv.index("--") + 1:]
mesh_path, out_dir, samples, W, H = args[0], args[1], int(args[2]), int(args[3]), int(args[4])
d = np.load(mesh_path)
V, F = d["verts"], d["faces"]
V = np.stack([V[..., 0], -V[..., 2], V[..., 1]], -1)          # y-up -> z-up
V[..., 2] -= V[..., 2].min()                                  # feet on floor
c = V[:, :, :2].reshape(-1, 2).mean(0); V[..., :2] -= c       # centre the action
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
pref = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        pref.compute_device_type = kind; pref.get_devices()
        if any(dv.type == kind for dv in pref.devices): break
    except Exception: pass
for dv in pref.devices: dv.use = dv.type != "CPU"
print("devices", [(dv.name, dv.type, dv.use) for dv in pref.devices], flush=True)
sc.cycles.device = "GPU"; sc.cycles.samples = samples; sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.image_settings.file_format = "PNG"
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Punchy"
def mat(name, color, rough, spec=0.5, emit=None):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough
    if emit: b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = 3
    return m
# room: polished concrete floor, warm back wall, neon accent strip
bpy.ops.mesh.primitive_plane_add(size=30); fl = bpy.context.object
fl.data.materials.append(mat("floor", (0.08, 0.08, 0.09), 0.25))
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 4, 6), rotation=(math.pi / 2, 0, 0))
bpy.context.object.data.materials.append(mat("wall", (0.16, 0.13, 0.11), 0.8))
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 3.9, 2.4)); st = bpy.context.object
st.scale = (6, 0.02, 0.03); st.data.materials.append(mat("neon", (0, 0, 0), 0.5, emit=(1.0, 0.25, 0.6)))
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.01, 0.012, 0.02, 1)
def light(name, loc, energy, size, color):
    L = bpy.data.lights.new(name, "AREA"); L.energy = energy; L.size = size; L.color = color
    o = bpy.data.objects.new(name, L); o.location = loc; sc.collection.objects.link(o)
    o.rotation_euler = (Vector((0, 0, 1)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
light("key", (-2.5, -3, 4), 900, 2.5, (1, 0.93, 0.85))
light("rim", (2.5, 2.5, 3.5), 700, 1.5, (0.55, 0.7, 1))
light("fill", (3, -3, 1.5), 150, 3, (1, 1, 1))
# body
me = bpy.data.meshes.new("body"); me.from_pydata(V[0].tolist(), [], F.tolist()); me.update()
for p in me.polygons: p.use_smooth = True
body = bpy.data.objects.new("body", me); sc.collection.objects.link(body)
body.data.materials.append(mat("skin", (0.62, 0.42, 0.32), 0.45))
# camera: slow orbit + push-in, tracking the hips
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam)
cam.data.lens = 40; sc.camera = cam
tgt = bpy.data.objects.new("tgt", None); sc.collection.objects.link(tgt)
tc = cam.constraints.new("TRACK_TO"); tc.target = tgt; tc.track_axis = "TRACK_NEGATIVE_Z"; tc.up_axis = "UP_Y"
T = len(V); co = np.empty(V.shape[1] * 3, np.float32)
os.makedirs(out_dir, exist_ok=True)
for t in range(T):
    co[:] = V[t].ravel(); me.vertices.foreach_set("co", co); me.update()
    u = t / max(T - 1, 1)
    ang = math.radians(-35 + 50 * u); r = 4.6 - 0.8 * u
    cam.location = (r * math.sin(ang), -r * math.cos(ang), 1.25 + 0.2 * math.sin(u * math.pi))
    hip = V[t].mean(0); tgt.location = (hip[0] * 0.5, hip[1] * 0.5, 0.95)
    sc.render.filepath = f"{out_dir}/f{t:04d}.png"
    bpy.ops.render.render(write_still=True)
    if t % 10 == 0: print("frame", t, flush=True)
''')

out = "/kaggle/working/reel"
os.makedirs(out, exist_ok=True)
stats = {}
for s in REEL:
    fr = f"/kaggle/temp/frames/{s}"
    t1 = time.time()
    sh(f"/kaggle/temp/blender/blender -b --python-exit-code 1 -P {scene_py} -- "
       f"{mesh_dir}/{s}.npz {fr} {SAMPLES} {W} {H} 2>&1 | grep -E 'devices|frame|Error|error' | head -40")
    n = len(glob.glob(f"{fr}/*.png"))
    stats[s] = {"frames": n, "seconds": round(time.time() - t1, 1)}
    sh(f"ffmpeg -y -loglevel error -framerate 30 -i {fr}/f%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 {out}/{s}.mp4")
with open("/kaggle/temp/list.txt", "w") as f:
    f.writelines(f"file '{out}/{s}.mp4'\n" for s in REEL)
sh(f"ffmpeg -y -loglevel error -f concat -safe 0 -i /kaggle/temp/list.txt -c copy {out}/reel.mp4")
stats["total_seconds"] = round(time.time() - t0, 1)
json.dump(stats, open("/kaggle/working/render_status.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
