"""Pack the Unitree G1 visual meshes into one small GLB for the website viewer.

    py -3.12 -B scripts/robot/pack_g1_glb.py

Meshes come from the Unitree G1 description (unitree_ros, BSD-3-Clause), as vendored in the
MJCF we retarget onto. Each mesh is decimated and stored as a named node; geom placement
(body, local pos/quat) is written to app/static/qa-demo/g1_geoms.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.robot.retarget import G1  # noqa: E402

OUT = ROOT / "app/static/qa-demo"
TARGET_FACES = 2500


def main() -> None:
    m = mujoco.MjModel.from_xml_path(str(G1.mjcf))
    meshdir = G1.mjcf.parent.parent / "meshes" / "g1"
    scene = trimesh.Scene()
    geoms, done = [], set()
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        name = m.mesh(m.geom_dataid[g]).name
        if name not in done:
            # use MuJoCo's compiled vertices: they are already in the geom frame (MuJoCo recentres meshes)
            mid = m.geom_dataid[g]
            va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            mesh = trimesh.Trimesh(m.mesh_vert[va:va + vn].copy(), m.mesh_face[fa:fa + fn].copy(), process=True)
            if len(mesh.faces) > TARGET_FACES:
                try:
                    mesh = mesh.simplify_quadric_decimation(face_count=TARGET_FACES)
                except Exception as e:  # noqa: BLE001
                    print("no decimation for", name, e)
            # MuJoCo may recentre meshes: apply the same offset it used
            scene.add_geometry(mesh, node_name=name, geom_name=name)
            done.add(name)
        geoms.append(dict(body=int(m.geom_bodyid[g]) - 1, mesh=name,
                          pos=np.round(m.geom_pos[g], 5).tolist(), quat=np.round(m.geom_quat[g], 6).tolist(),
                          rgba=np.round(m.geom_rgba[g], 3).tolist()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "g1.glb").write_bytes(scene.export(file_type="glb"))
    (OUT / "g1_geoms.json").write_text(json.dumps(geoms))
    print(len(done), "meshes", len(geoms), "geoms", round((OUT / "g1.glb").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
