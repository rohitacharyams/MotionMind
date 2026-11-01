"""Render Kimodo skill NPZs as front+side skeleton MP4s.

  py -3.12 scripts/render_skills.py data/gpu_runs/kimodo_skills
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.skill import kimodo_io, skeletons  # noqa: E402
from src.skill.render import draw_views, write_mp4  # noqa: E402

src = Path(sys.argv[1] if len(sys.argv) > 1 else "data/gpu_runs/kimodo_skills")
out = src / "videos"
out.mkdir(exist_ok=True)
bones = skeletons.bones77()
for f in sorted(src.rglob("*.npz")):
    m = kimodo_io.load_kimodo_npz(f)
    if m.joints.shape[1] != 77:
        print("skip", f.name, m.joints.shape)
        continue
    frames = [draw_views([(j, bones, (80, 220, 255))], ref_all=m.joints.reshape(-1, 3),
                         labels=[f"{f.stem}  t={t / m.fps:4.2f}s", "Kimodo (generated)"])
              for t, j in enumerate(m.joints)]
    dst = out / f"{f.stem}.mp4"
    write_mp4(str(dst), frames, m.fps)
    print("wrote", dst, len(frames), "frames")
