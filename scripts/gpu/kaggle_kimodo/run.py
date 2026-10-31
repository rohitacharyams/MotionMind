"""Kaggle GPU job: generate physical-skill motions with NVIDIA Kimodo.

Runs remotely on a free Kaggle T4. Outputs land in /kaggle/working and are
pulled back with `kaggle kernels output`; scoring happens locally.
"""
import json
import os
import subprocess
import sys
import time

os.environ["TEXT_ENCODER_DEVICE"] = "cpu"   # keeps VRAM < ~3 GB on a T4


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


t0 = time.time()
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("git clone --depth 1 https://github.com/nv-tlabs/kimodo.git /kaggle/temp/kimodo")
sh(f"{sys.executable} -m pip install -q -e /kaggle/temp/kimodo")
sh("kimodo_gen --help | head -60")

SKILLS = {
    "squat": "a person performs a slow bodyweight squat and stands back up",
    "golf_swing": "a person swings a golf club with a full backswing and follow through",
    "jab": "a person in a boxing stance throws a left jab and returns to guard",
    "shoulder_rehab": "a person slowly raises both arms sideways to shoulder height and lowers them",
}
out = "/kaggle/working/skills"
os.makedirs(out, exist_ok=True)
status = {}
for name, prompt in SKILLS.items():
    try:
        sh(f'kimodo_gen "{prompt}" --duration 4 --num_samples 1 --seed 0 --output {out}/{name}')
        status[name] = "ok"
    except subprocess.CalledProcessError as e:
        status[name] = f"failed: {e.returncode}"
json.dump({"status": status, "seconds": round(time.time() - t0, 1)},
          open("/kaggle/working/run_status.json", "w"), indent=1)
print(json.dumps(status, indent=1))
