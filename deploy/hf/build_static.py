# Build MotionMind Studio as a fully STATIC site (no server) and optionally upload it to a free
# Hugging Face *static* Space (Docker/Gradio Spaces now need HF PRO; static Spaces are free).
# Usage:  py -3.12 deploy/hf/build_static.py --out dist/studio_static [--repo <user>/motionmind-studio]
# Ships only redistributable avatars (COMMERCIAL_AVATARS in app/server.py) and the Kimodo-generated library.
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["MM_PUBLIC"] = "1"          # must be set before importing the server: hides private avatars

README = """---
title: MotionMind Studio
emoji: 🕺
colorFrom: purple
colorTo: pink
sdk: static
app_file: index.html
license: mit
---
MotionMind Studio - several 3D characters, each with its own motion track, two-character interactions,
GLB export for Blender/Unity/Unreal and reel recording. Open source: https://github.com/rohitacharyams/MotionMind
"""


def build(out: Path) -> None:
    from fastapi.testclient import TestClient
    from app import server
    c = TestClient(server.app)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "app" / "static", out, ignore=shutil.ignore_patterns("coach.html", "quest*", "duel*", "app.js", "style.css"))
    # landing page becomes the site root; the editor moves to studio.html
    (out / "index.html").replace(out / "studio.html")
    (out / "home.html").replace(out / "index.html")
    qa = ROOT / "dist" / "robot_qa" / "report.html"
    if qa.exists():
        shutil.copy2(qa, out / "robot-qa.html")
    for page in ("studio.html", "arena.html", "village.html"):
        html = (out / page).read_text(encoding="utf-8").replace('href="index.html">Studio', 'href="studio.html">Studio')
        (out / page).write_text(html.replace("<head>", '<head>\n<meta name="mm-static" content="1">', 1), encoding="utf-8")
    api = out / "api"; (api / "motion").mkdir(parents=True)
    avatars = c.get("/api/avatars").json()
    motions = [m for m in c.get("/api/motions").json() if m.get("kind") == "kimodo"]   # never ship user uploads
    (api / "avatars.json").write_text(json.dumps(avatars))
    (api / "motions.json").write_text(json.dumps(motions))
    for m in motions:
        r = c.get(f"/api/motion/{m['id']}"); r.raise_for_status()
        (api / "motion" / f"{m['id']}.json").write_text(r.text)
    (out / "avatars").mkdir()
    for a in avatars:
        shutil.copy2(server.AVATAR_DIR / Path(a["url"]).name, out / "avatars")
    (out / "README.md").write_text(README, encoding="utf-8")
    allowed = {f"{n}.vrm" for n in server.COMMERCIAL_AVATARS}
    bad = [p for p in out.rglob("*.vrm") if p.name not in allowed] + list(out.rglob(".env"))
    assert not bad, f"refusing: private files staged {bad}"
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"static site: {out}  {len(motions)} motions, {len(avatars)} avatars, {size:.1f} MB")
    # prompt-edit prototype + issue-agent reports (small JSON/npz files for a public preview)
    pe = out / "prompt-edit"; pe.mkdir(exist_ok=True)
    src_pe = ROOT / "dist" / "prompt_edit"
    if src_pe.exists():
        for p in src_pe.iterdir():
            if p.is_file(): shutil.copy2(p, pe / p.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist" / "studio_static"))
    ap.add_argument("--repo")
    a = ap.parse_args()
    out = Path(a.out); build(out)
    if a.repo:
        from huggingface_hub import HfApi
        hf = HfApi()
        hf.create_repo(a.repo, repo_type="space", space_sdk="static", exist_ok=True)
        hf.upload_folder(folder_path=str(out), repo_id=a.repo, repo_type="space", commit_message="Deploy MotionMind Studio (static)")
        print(f"https://huggingface.co/spaces/{a.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
