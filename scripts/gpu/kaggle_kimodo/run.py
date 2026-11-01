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
# Kaggle "T4 x2": with >1 visible GPU, LLM2Vec.encode spawns a process pool and
# pickles the 8B encoder through /dev/shm -> "unable to allocate shared memory".
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
try:  # HF token for the gated Llama-3 text encoder, stored as a Kaggle Secret named HF_TOKEN
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN secret loaded", flush=True)
except Exception as e:  # never print the value
    print(f"HF_TOKEN secret not available: {type(e).__name__}", flush=True)


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


t0 = time.time()
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("git clone --depth 1 https://github.com/nv-tlabs/kimodo.git /kaggle/temp/kimodo")
sh("cmake --version | head -1; g++ --version | head -1; python3 --version")
POSTPROCESS = True
r = subprocess.run(f"{sys.executable} -m pip install -v '/kaggle/temp/kimodo[soma]' 2>&1 | tail -80",
                   shell=True)
if subprocess.run(f"{sys.executable} -c 'import motion_correction, kimodo'", shell=True).returncode:
    print("== full build failed; retrying without the C++ MotionCorrection extension ==", flush=True)
    os.environ["SKIP_MOTION_CORRECTION_IN_SETUP"] = "1"
    sh(f"{sys.executable} -m pip install -q '/kaggle/temp/kimodo[soma]'")
    POSTPROCESS = False
sh(f"{sys.executable} -m pip install -q 'torchao>=0.16.0' || {sys.executable} -m pip uninstall -y torchao")
sh("kimodo_gen --help | head -60")

# kimodo_gen moves an in-process text encoder onto the GPU with the motion model
# (8B Llama in bf16 = ~16 GB > T4). Run Kimodo's own text-encoder server in a
# separate CPU-only process; kimodo_gen uses it automatically at 127.0.0.1:9550.
import urllib.request
enc_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TEXT_ENCODER_DEVICE": "cpu"}
enc_log = open("/kaggle/working/text_encoder.log", "w")
enc = subprocess.Popen(["kimodo_textencoder"], env=enc_env, stdout=enc_log, stderr=subprocess.STDOUT)
for i in range(120):                     # up to 20 min for download + load
    if enc.poll() is not None:
        raise SystemExit(f"text encoder server exited with {enc.returncode}; see text_encoder.log")
    try:
        urllib.request.urlopen("http://127.0.0.1:9550/", timeout=5)
        print(f"text encoder server ready after {i * 10}s", flush=True)
        break
    except Exception:
        time.sleep(10)
else:
    raise SystemExit("text encoder server not ready after 20 min")

enc.terminate()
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
        sh(f'kimodo_gen "{prompt}" --duration 4 --num_samples 1 --seed 0 --output {out}/{name}'
           + ("" if POSTPROCESS else " --no-postprocess"))
        status[name] = "ok"
    except subprocess.CalledProcessError as e:
        status[name] = f"failed: {e.returncode}"
json.dump({"status": status, "postprocess": POSTPROCESS, "seconds": round(time.time() - t0, 1)},
          open("/kaggle/working/run_status.json", "w"), indent=1)
print(json.dumps(status, indent=1))
