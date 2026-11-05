"""Download realistic CC0 trees/shrubs from Poly Haven and bake them into billboard textures for phones.

A full Poly Haven tree is 0.3-5 million triangles (far too heavy for a phone). We render each one in Blender
from the side with a transparent background, then the game shows it on crossed quads ("billboards") -
the standard trick mobile games use for realistic trees at a cost of 8 triangles each.

Run:  py -3.12 scripts/world/bake_trees.py      (needs Blender 5.1 installed)
Output: unity/Sandbox/Assets/MotionMind/Resources/Trees/<id>.png  (+ trees.json with heights)
Assets: Poly Haven, CC0 (https://polyhaven.com/license)
"""
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "polyhaven"
OUT = ROOT / "unity" / "Sandbox" / "Assets" / "MotionMind" / "Resources" / "Trees"
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
UA = {"User-Agent": "MotionMind-game-dev/0.1"}
# id -> kind (used by the game to pick per city: broadleaf / palm / conifer / shrub)
TREES = {"jacaranda_tree": "broadleaf", "island_tree_01": "broadleaf", "island_tree_02": "broadleaf",
         "island_tree_03": "broadleaf", "tree_small_02": "broadleaf", "quiver_tree_01": "palm",
         "fir_sapling": "conifer", "pine_sapling_small": "conifer",
         "shrub_01": "shrub", "shrub_02": "shrub", "shrub_03": "shrub", "shrub_04": "shrub"}


def fetch(asset):
    d = CACHE / asset
    if (d / "done").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    files = json.load(urllib.request.urlopen(urllib.request.Request(f"https://api.polyhaven.com/files/{asset}", headers=UA)))
    g = files["gltf"]["1k"]["gltf"]
    urls = {g["url"]: d / Path(g["url"]).name}
    for rel, info in g.get("include", {}).items():
        urls[info["url"]] = d / rel
    for u, p in urls.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_bytes(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=300).read())
    (d / "done").write_text("ok")
    return d


BLENDER_SCRIPT = r'''
import bpy, sys, math, json, mathutils
src, dst = sys.argv[sys.argv.index("--")+1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
pts = [o.matrix_world @ mathutils.Vector(c) for o in objs for c in o.bound_box]
mn = mathutils.Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
mx = mathutils.Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
size = mx - mn; h = size.z; w = max(size.x, size.y)
sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE"
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
res = 1024; sc.render.resolution_x = res; sc.render.resolution_y = int(res * min(2.0, max(1.0, h / w)))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = "ORTHO"; cam.data.ortho_scale = max(w * 1.04, h * 1.04 * sc.render.resolution_x / sc.render.resolution_y)
c = (mn + mx) / 2
cam.location = (c.x, mn.y - 50, c.z); cam.rotation_euler = (math.radians(90), 0, 0)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sc.collection.objects.link(sun)
sun.data.energy = 3.2; sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(-30))
world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.82, 0.95, 1); world.node_tree.nodes["Background"].inputs[1].default_value = 0.9
sc.render.filepath = dst; bpy.ops.render.render(write_still=True)
# frame occupancy -> real-world size of the billboard quad
ow = cam.data.ortho_scale if sc.render.resolution_x >= sc.render.resolution_y else cam.data.ortho_scale * sc.render.resolution_x / sc.render.resolution_y
oh = ow * sc.render.resolution_y / sc.render.resolution_x
print("BAKED", json.dumps({"w": ow, "h": oh, "ground": mn.z - (c.z - oh / 2), "trunk": h}))
'''


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    script = CACHE / "_bake.py"; CACHE.mkdir(parents=True, exist_ok=True); script.write_text(BLENDER_SCRIPT)
    meta = {}
    for asset, kind in TREES.items():
        try:
            d = fetch(asset)
        except Exception as e:  # noqa: BLE001
            print("skip", asset, e); continue
        gltf = next(d.glob("*.gltf"))
        png = OUT / f"{asset}.png"
        r = subprocess.run([BLENDER, "-b", "-P", str(script), "--", str(gltf), str(png)], capture_output=True, text=True, timeout=1800)
        line = next((l for l in r.stdout.splitlines() if l.startswith("BAKED")), None)
        if not line or not png.exists():
            print("FAILED", asset, (r.stdout + r.stderr)[-800:]); continue
        info = json.loads(line[6:]); info["kind"] = kind; meta[asset] = info
        print(f"{asset:20s} {kind:9s} quad {info['w']:.1f} x {info['h']:.1f} m")
    (OUT / "trees.json").write_text(json.dumps({"items": [{"id": k, **v} for k, v in meta.items()]}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
