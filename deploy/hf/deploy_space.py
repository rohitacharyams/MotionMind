# Stage + upload MotionMind Studio to a Hugging Face Docker Space.
# Usage:  py -3.12 deploy/hf/deploy_space.py --repo <hf-username>/motionmind-studio [--dry-run]
# Needs a prior `hf auth login` (write token). Only publicly licensed assets are shipped:
#   - avatars: the COMMERCIAL_AVATARS set from app/server.py (licence read from each .vrm)
#   - motions: Kimodo SOMA-RP generated library (NVIDIA Open Model License: outputs usable commercially)
# Private avatars, user uploads, .env files and API keys are never copied.
from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def commercial_avatars() -> set[str]:
    m = re.search(r"COMMERCIAL_AVATARS = \{([^}]*)\}", (ROOT / "app" / "server.py").read_text())
    return set(re.findall(r'"([^"]+)"', m.group(1)))


def stage(dst: Path) -> None:
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".env", "uploads", "user_avatars")
    shutil.copytree(ROOT / "app", dst / "app", ignore=ign)
    shutil.copytree(ROOT / "src", dst / "src", ignore=ign)
    (dst / "scripts" / "gpu" / "kaggle_library").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / "skill_demo.py", dst / "scripts")
    lib = ROOT / "scripts" / "gpu" / "kaggle_library" / "library.json"
    if lib.exists():
        shutil.copy2(lib, dst / "scripts" / "gpu" / "kaggle_library")
    shutil.copytree(ROOT / "data" / "gpu_runs" / "library" / "library", dst / "data" / "gpu_runs" / "library" / "library", ignore=ign)
    (dst / "data" / "avatars").mkdir(parents=True)
    for name in commercial_avatars():
        shutil.copy2(ROOT / "data" / "avatars" / f"{name}.vrm", dst / "data" / "avatars")
    for f in ("Dockerfile", "README.md"):
        shutil.copy2(HERE / f, dst / f)
    leaks = [p for p in dst.rglob("*") if p.name == ".env" or p.suffix == ".vrm" and p.stem not in commercial_avatars()]
    assert not leaks, f"refusing to deploy private files: {leaks}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "space"
        stage(dst)
        files = [p for p in dst.rglob("*") if p.is_file()]
        print(f"staged {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB;",
              "avatars:", sorted(p.name for p in (dst / "data" / "avatars").iterdir()))
        if a.dry_run:
            return 0
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.repo, repo_type="space", space_sdk="docker", exist_ok=True)
        api.upload_folder(folder_path=str(dst), repo_id=a.repo, repo_type="space", commit_message="Deploy MotionMind Studio")
        print(f"https://huggingface.co/spaces/{a.repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
