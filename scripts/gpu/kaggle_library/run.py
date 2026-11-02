"""Kaggle GPU job: generate a whole library of motions with ONE model load.

Reads prompts from library.json next to this file (id -> {prompt, duration, category, title}).
Uses Kimodo's text-encoder server on CPU (8B Llama does not fit next to the motion model on a T4).
Outputs /kaggle/working/library/<id>.npz + library_status.json.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN secret loaded", flush=True)
except Exception as e:
    print(f"HF_TOKEN secret not available: {type(e).__name__}", flush=True)


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


t0 = time.time()
LIB = json.loads(r'''__LIBRARY_JSON__''')    # filled in by build.ps1 from library.json
print(f"{len(LIB)} prompts", flush=True)

sh("git clone --depth 1 https://github.com/nv-tlabs/kimodo.git /kaggle/temp/kimodo")
os.environ["SKIP_MOTION_CORRECTION_IN_SETUP"] = "1"
sh(f"{sys.executable} -m pip install -q '/kaggle/temp/kimodo[soma]'")
sh(f"{sys.executable} -m pip install -q 'torchao>=0.16.0' || {sys.executable} -m pip uninstall -y torchao")

enc_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TEXT_ENCODER_DEVICE": "cpu"}
enc = subprocess.Popen(["kimodo_textencoder"], env=enc_env, stdout=open("/kaggle/working/text_encoder.log", "w"),
                       stderr=subprocess.STDOUT)
for i in range(120):
    if enc.poll() is not None:
        raise SystemExit(f"text encoder server exited with {enc.returncode}")
    try:
        urllib.request.urlopen("http://127.0.0.1:9550/", timeout=5)
        print(f"text encoder ready after {i * 10}s", flush=True)
        break
    except Exception:
        time.sleep(10)
else:
    raise SystemExit("text encoder not ready")

import torch  # noqa: E402
from kimodo import load_model  # noqa: E402
from kimodo.exports.motion_io import save_kimodo_npz  # noqa: E402
from kimodo.tools import seed_everything  # noqa: E402

model = load_model("kimodo-soma-rp", device="cuda:0", default_family="Kimodo")
print("model loaded, fps", model.fps, flush=True)
out_dir = "/kaggle/working/library"
os.makedirs(out_dir, exist_ok=True)
status = {}
for mid, spec in LIB.items():
    t1 = time.time()
    try:
        seed_everything(spec.get("seed", 0))
        texts = [s.strip() + "." for s in spec["prompt"].split(".") if s.strip()]
        nf = [int(spec.get("duration", 4.0) / len(texts) * model.fps)] * len(texts)
        with torch.no_grad():
            o = model(texts, nf, constraint_lst=[], num_denoising_steps=100, num_samples=1,
                      multi_prompt=True, num_transition_frames=5, post_processing=False, return_numpy=True)
        save_kimodo_npz(f"{out_dir}/{mid}.npz", {k: (v[0] if hasattr(v, "shape") and v.shape[:1] == (1,) else v)
                                                 for k, v in o.items()})
        status[mid] = {"ok": True, "s": round(time.time() - t1, 1)}
    except Exception as e:
        status[mid] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    print(mid, status[mid], flush=True)
    json.dump({"status": status, "seconds": round(time.time() - t0, 1)},
              open("/kaggle/working/library_status.json", "w"), indent=1)
enc.terminate()
print("done", sum(v["ok"] for v in status.values()), "/", len(status), flush=True)
