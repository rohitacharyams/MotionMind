"""Live Kimodo generation on Modal (pay-per-second GPU, scales to zero when idle).

One-time:   py -3.12 -m modal setup                      (browser login)
            py -3.12 -m modal secret create huggingface HF_TOKEN=<token>   (type it yourself)
Deploy:     py -3.12 -m modal deploy scripts/gpu/modal_kimodo.py
Then put the printed URL in app/.env as  MODAL_GENERATE_URL=https://...modal.run
and a shared secret in app/.env as      MOTIONMIND_SECRET=<random string>
plus the same value in Modal:           py -3.12 -m modal secret create motionmind MOTIONMIND_SECRET=<same string>

The app server enforces the weekly GPU budget before calling this endpoint.
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "cmake", "g++")
    .run_commands("git clone --depth 1 https://github.com/nv-tlabs/kimodo.git /kimodo")
    .env({"SKIP_MOTION_CORRECTION_IN_SETUP": "1"})
    .run_commands("pip install '/kimodo[soma]' 'torchao>=0.16.0' fastapi")
)
app = modal.App("motionmind-kimodo", image=image)
cache = modal.Volume.from_name("motionmind-hf-cache", create_if_missing=True)


@app.cls(gpu="L4", memory=32768, timeout=600, scaledown_window=120,
         secrets=[modal.Secret.from_name("huggingface"), modal.Secret.from_name("motionmind")],
         volumes={"/root/.cache/huggingface": cache})
class Generator:
    @modal.enter()
    def load(self):
        from kimodo import load_model
        self.model = load_model("kimodo-soma-rp", device="cuda:0", default_family="Kimodo")   # 24 GB L4 fits encoder + model

    @modal.fastapi_endpoint(method="POST")
    def generate(self, req: dict):
        import base64
        import io
        import os
        import tempfile
        import time

        import numpy as np
        import torch
        from fastapi import HTTPException
        from kimodo.exports.motion_io import save_kimodo_npz
        from kimodo.tools import seed_everything

        if req.get("secret") != os.environ.get("MOTIONMIND_SECRET"):
            raise HTTPException(401, "bad secret")
        prompt = str(req.get("prompt", ""))[:300]
        dur = float(min(max(float(req.get("duration", 4.0)), 1.0), 10.0))
        if len(prompt) < 3:
            raise HTTPException(400, "prompt required")
        t0 = time.time()
        seed_everything(int(req.get("seed", 0)))
        texts = [s.strip() + "." for s in prompt.split(".") if s.strip()]
        nf = [int(dur / len(texts) * self.model.fps)] * len(texts)
        with torch.no_grad():
            o = self.model(texts, nf, constraint_lst=[], num_denoising_steps=100, num_samples=1, multi_prompt=True,
                           num_transition_frames=5, post_processing=False, return_numpy=True)
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name
        save_kimodo_npz(path, {k: (v[0] if hasattr(v, "shape") and v.shape[:1] == (1,) else v) for k, v in o.items()})
        data = open(path, "rb").read()
        os.unlink(path)
        return {"npz_b64": base64.b64encode(data).decode(), "gpu_seconds": round(time.time() - t0, 2)}
