"""MotionMind app backend: avatar library, motion library, video upload,
camera practice feedback, step-by-step teaching and a chat/voice brain.

  py -3.12 -m uvicorn app.server:app --host 127.0.0.1 --port 8780
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
for _line in (ROOT / "app" / ".env").read_text().splitlines() if (ROOT / "app" / ".env").exists() else []:
    if "=" in _line and not _line.lstrip().startswith("#"):
        _k, _v = _line.split("=", 1)
        os.environ.setdefault(_k.strip(), _v.strip())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import skill_demo as sd  # noqa: E402
from src.skill import describe, kimodo_io, physics, retarget_vrm as rv, skeletons as sk  # noqa: E402

DATA = ROOT / "data"
AVATAR_DIR = DATA / "avatars"
MOTION_DIRS = [DATA / "gpu_runs" / "kimodo_skills" / "skills", DATA / "gpu_runs" / "library" / "library",
               DATA / "gpu_runs" / "live"]
LIVE_DIR = DATA / "gpu_runs" / "live"
LIBRARY_META = ROOT / "scripts" / "gpu" / "kaggle_library" / "library.json"
UPLOAD_DIR = DATA / "app" / "uploads"
QUEUE = DATA / "app" / "generation_queue.json"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD = 80 * 1024 * 1024
VIDEO_EXT = {".mp4", ".mov", ".webm", ".m4v", ".avi"}
SAFE_ID = re.compile(r"^[a-z0-9_\-]{1,64}$")

AVATAR_INFO = {
    "masc_vroid": ("Jin", "VRoid model by jin: commercial use allowed, everyone may use"),
    "fem_vroid": ("Mia", "VRoid model by jin: commercial use allowed, everyone may use"),
    "mymodel1": ("Rohit 1", "Your own model (author: rohit), private use"),
    "mymodel2": ("Rohit 2", "Your own model (author: rohit), private use"),
    "Theobro": ("Theo", "Personal non-profit only (VRM Public License 1.0)"),
    "AvatarSample_A": ("Ava", "VRoid sample model (pixiv): no redistribution"),
    "AvatarSample_B": ("Bea", "VRoid sample model (pixiv): no redistribution"),
    "Seed-san": ("Seed", "VRM Public License 1.0, VirtualCast, Inc. - commercial use + redistribution allowed"),
    "VRM1_Constraint_Twist_Sample": ("Twist", "VRM Public License 1.0, (c) 2022 pixiv Inc. - commercial use + redistribution allowed"),
}
AVATAR_ORDER = list(AVATAR_INFO)
# Only these built-in avatars may be offered on a PUBLIC deployment. Verified from the licence metadata embedded
# in each .vrm (VRM 1.0 meta): commercialUsage="corporation" AND allowRedistribution=true.
# Everything else is personal/non-commercial/no-redistribution and is hidden when MM_PUBLIC=1.
COMMERCIAL_AVATARS = {"Seed-san", "VRM1_Constraint_Twist_Sample"}
PUBLIC = os.environ.get("MM_PUBLIC") == "1"
USER_AVATAR_DIR = DATA / "app" / "user_avatars"
USER_AVATAR_DIR.mkdir(parents=True, exist_ok=True)
MAX_VRM = 40 * 1024 * 1024
TITLES = {"squat": "Bodyweight squat", "jab": "Boxing jab", "golf_swing": "Golf swing",
          "shoulder_rehab": "Shoulder raise (rehab)"}
ALIASES = {"squat": ["squat", "squats", "legs", "glutes"], "jab": ["jab", "punch", "boxing", "box"],
           "golf_swing": ["golf", "swing"], "shoulder_rehab": ["shoulder", "rehab", "physio", "arm raise", "arms"]}

app = FastAPI(title="MotionMind")
_cache: dict[str, dict] = {}


@app.middleware("http")
async def _revalidate(request, call_next):
    resp = await call_next(request)
    if not request.url.path.startswith(("/api/", "/avatars/")):
        resp.headers["Cache-Control"] = "no-cache"      # always revalidate app code so updates reach users
    return resp


# ---------------- library ----------------

def _library() -> dict[str, dict]:
    meta = json.loads(LIBRARY_META.read_text()) if LIBRARY_META.exists() else {}
    lib = {}
    for d in MOTION_DIRS:
        for f in sorted(d.glob("*.npz")) if d.exists() else []:
            m = meta.get(f.stem) or (json.loads(f.with_suffix(".json").read_text()) if f.with_suffix(".json").exists() else {})
            lib[f.stem] = {"id": f.stem, "title": m.get("title") or TITLES.get(f.stem, f.stem.replace("_", " ").title()),
                           "category": m.get("category", "Generated live" if d == LIVE_DIR else "Fitness"),
                           "source": "AI-generated (Kimodo)", "kind": "kimodo", "path": f}
    if "jump_turn" in lib and "jump_forward" not in lib:      # straight jump derived from the turning jump
        lib["jump_forward"] = {**lib["jump_turn"], "id": "jump_forward", "title": "Jump forward",
                               "category": "Acrobatics", "derive": "strip_yaw"}
    for f in sorted(UPLOAD_DIR.glob("*.npz")):
        meta = json.loads(f.with_suffix(".json").read_text()) if f.with_suffix(".json").exists() else {}
        lib[f.stem] = {"id": f.stem, "title": meta.get("title", "From your video"), "category": "Your videos",
                       "source": "Your video", "kind": "body", "path": f}
    return lib


def _motion(mid: str) -> dict:
    if not SAFE_ID.match(mid):
        raise HTTPException(400, "bad motion id")
    if mid in _cache:
        return _cache[mid]
    item = _library().get(mid)
    if not item:
        raise HTTPException(404, "motion not found")
    if item["kind"] == "kimodo":
        vrm = rv.kimodo_to_vrm(str(item["path"]))
        if item.get("derive") == "strip_yaw":
            vrm = rv.strip_yaw(vrm)
        soma = kimodo_io.load_kimodo_npz(item["path"]).joints
        body = sk.soma77_to_body(soma)
        fps = 30.0
        phys = physics.check(soma)
    else:
        with np.load(item["path"], allow_pickle=False) as z:
            body, fps = np.asarray(z["body"], float), float(z["fps"])
        vrm = rv.body_to_vrm(body, fps)
        phys = None
    out = {"id": mid, "title": item["title"], "source": item["source"], "fps": fps,
           "duration_s": round(len(body) / fps, 2), "steps": describe.steps(body, fps), "physics": phys,
           "vrm": vrm, "_body": body}
    _cache[mid] = out
    return out


@app.get("/api/avatars")
def avatars():
    out = []
    files = sorted(AVATAR_DIR.glob("*.vrm"),
                   key=lambda f: AVATAR_ORDER.index(f.stem) if f.stem in AVATAR_ORDER else 99)
    for f in files:
        if PUBLIC and f.stem not in COMMERCIAL_AVATARS:
            continue
        name, lic = AVATAR_INFO.get(f.stem, (f.stem, "unknown - check license"))
        out.append({"id": f.stem, "name": name, "license": lic, "url": f"/avatars/{f.name}"})
    return out


def _allowed_avatar_files() -> dict[str, Path]:
    allowed = {f.name: f for f in AVATAR_DIR.glob("*.vrm") if not PUBLIC or f.stem in COMMERCIAL_AVATARS}
    allowed.update({f.name: f for f in USER_AVATAR_DIR.glob("*.vrm")})
    return allowed


@app.get("/avatars/{fname}")
def avatar_file(fname: str):
    f = _allowed_avatar_files().get(fname)
    if not f:
        raise HTTPException(404)
    return FileResponse(f, media_type="application/octet-stream")


@app.post("/api/avatars/upload")
async def upload_avatar(file: UploadFile = File(...)):
    """User brings their own VRM. Stored under a random id; only the uploader gets the URL (not listed publicly)."""
    if Path(file.filename or "").suffix.lower() != ".vrm":
        raise HTTPException(400, "please upload a .vrm file")
    data = await file.read(MAX_VRM + 1)
    if len(data) > MAX_VRM:
        raise HTTPException(413, "VRM must be under 40 MB")
    if data[:4] != b"glTF":                                   # VRM is binary glTF; reject anything else
        raise HTTPException(400, "not a valid VRM (binary glTF) file")
    name = f"u_{uuid.uuid4().hex}.vrm"
    (USER_AVATAR_DIR / name).write_bytes(data)
    return {"id": name[:-4], "name": Path(file.filename).stem[:40], "license": "Uploaded by you",
            "url": f"/avatars/{name}"}


@app.get("/api/motions")
def motions():
    return [{k: v for k, v in m.items() if k != "path"} for m in _library().values()]


@app.get("/api/motion/{mid}")
def motion(mid: str):
    m = _motion(mid)
    return {k: v for k, v in m.items() if not k.startswith("_")}


# ---------------- video upload & feedback ----------------

async def _save_upload(file: UploadFile) -> Path:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"video must be one of {sorted(VIDEO_EXT)}")
    tmp = Path(tempfile.gettempdir()) / f"mm_{uuid.uuid4().hex}{ext}"
    size = 0
    with tmp.open("wb") as fh:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                fh.close()
                tmp.unlink(missing_ok=True)
                raise HTTPException(413, "video too large (max 80 MB)")
            fh.write(chunk)
    return tmp


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), title: str = Form("From your video")):
    """Turn a filmed movement into a motion the avatar can perform and teach."""
    tmp = await _save_upload(file)
    try:
        body, fps = sd.video_to_body(tmp)
    except SystemExit as e:
        raise HTTPException(422, str(e))
    finally:
        tmp.unlink(missing_ok=True)
    body = sd.resample(body, fps, 30.0)
    mid = "upload_" + uuid.uuid4().hex[:10]
    np.savez(UPLOAD_DIR / f"{mid}.npz", body=body.astype(np.float32), fps=np.float32(30.0))
    (UPLOAD_DIR / f"{mid}.json").write_text(json.dumps({"title": title[:60], "created": time.time()}))
    return motion(mid)


def _feedback(mid: str, learner: np.ndarray, fps: float) -> dict:
    m = _motion(mid)
    learner = sd.resample(learner, fps, m["fps"])
    if len(learner) < 10:
        raise HTTPException(422, "not enough frames with a visible body")
    rep, _, _ = sd.coach(m["_body"], learner, m["fps"])
    score = int(round(100 * rep["similarity"]))
    return {"score": score, "tips": rep["tips"] or ["Great match - no joint was off by more than 5 cm."],
            "issues": rep["issues"][:6]}


class PoseClip(BaseModel):
    motion_id: str
    fps: float = Field(gt=1, le=120)
    landmarks: list[list[list[float]]]          # T x 33 x 3 MediaPipe world landmarks


@app.post("/api/compare")
def compare(clip: PoseClip):
    arr = np.asarray(clip.landmarks, float)
    if arr.ndim != 3 or arr.shape[1:] != (33, 3) or not 10 <= len(arr) <= 3000:
        raise HTTPException(400, "landmarks must be T x 33 x 3 with 10..3000 frames")
    return _feedback(clip.motion_id, sk.mediapipe_to_body(arr), clip.fps)


@app.post("/api/compare_video")
async def compare_video(motion_id: str = Form(...), file: UploadFile = File(...)):
    tmp = await _save_upload(file)
    try:
        body, fps = sd.video_to_body(tmp)
    except SystemExit as e:
        raise HTTPException(422, str(e))
    finally:
        tmp.unlink(missing_ok=True)
    return _feedback(motion_id, body, fps)


# ---------------- generation queue ----------------

class GenRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=200)


def _queue(prompt: str) -> int:
    q = json.loads(QUEUE.read_text()) if QUEUE.exists() else []
    if any(x["prompt"].lower() == prompt.lower() and x["status"] == "queued" for x in q):
        return len([x for x in q if x["status"] == "queued"])
    q.append({"prompt": prompt, "time": time.time(), "status": "queued"})
    QUEUE.write_text(json.dumps(q, indent=1))
    return len([x for x in q if x["status"] == "queued"])


# GPU budget: 1 GPU-hour per week. Measured on a free T4: 45 motions in ~1215 s incl. ~5 min
# start-up, i.e. ~20 s per motion + ~6 min fixed per batch run.
WEEKLY_GPU_S = float(os.environ.get("MM_WEEKLY_GPU_SECONDS", 3600))
SECONDS_PER_MOTION, BATCH_OVERHEAD_S = 20.0, 360.0


def budget() -> dict:
    q = json.loads(QUEUE.read_text()) if QUEUE.exists() else []
    week = time.time() - 7 * 86400
    used = sum(x.get("gpu_s", 0) for x in q if x.get("done_time", 0) > week)
    queued = [x for x in q if x["status"] == "queued"]
    need = (BATCH_OVERHEAD_S + SECONDS_PER_MOTION * len(queued)) if queued else 0
    left = max(0.0, WEEKLY_GPU_S - used)
    return {"weekly_s": WEEKLY_GPU_S, "used_s": round(used), "left_s": round(left), "queued": len(queued),
            "next_batch_s": round(need), "fits": need <= left,
            "max_new_moves_this_week": max(0, int((left - BATCH_OVERHEAD_S) // SECONDS_PER_MOTION))}


@app.get("/api/budget")
def get_budget():
    return budget()


@app.post("/api/generate")
def generate(req: GenRequest):
    b = budget()
    if b["queued"] >= b["max_new_moves_this_week"]:
        raise HTTPException(429, "This week's GPU budget is used up - new moves resume next week. "
                                 "Try a move from the library or upload a video.")
    prompt = req.prompt.strip()
    url = os.environ.get("MODAL_GENERATE_URL")
    if url:
        return _generate_live(url, prompt)
    n = _queue(prompt)
    return {"queued": True, "position": n, "budget": budget(),
            "message": "Queued for the GPU motion generator. New motions are produced in batches."}


def _generate_live(url: str, prompt: str) -> dict:
    import base64
    body = json.dumps({"prompt": prompt, "duration": 4.0, "secret": os.environ.get("MOTIONMIND_SECRET", "")}).encode()
    t0 = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}),
                                    timeout=300) as r:
            out = json.loads(r.read())
        data = base64.b64decode(out["npz_b64"])
    except Exception as e:
        raise HTTPException(502, f"live generator unavailable ({type(e).__name__})")
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    mid = ("live_" + re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_"))[:48] + "_" + uuid.uuid4().hex[:4]
    (LIVE_DIR / f"{mid}.npz").write_bytes(data)
    try:                                                       # reject anything that is not a valid Kimodo motion
        kimodo_io.load_kimodo_npz(LIVE_DIR / f"{mid}.npz")
    except Exception:
        (LIVE_DIR / f"{mid}.npz").unlink(missing_ok=True)
        raise HTTPException(502, "generator returned an invalid motion")
    (LIVE_DIR / f"{mid}.json").write_text(json.dumps({"title": prompt[:60].capitalize(), "prompt": prompt}))
    q = json.loads(QUEUE.read_text()) if QUEUE.exists() else []
    q.append({"prompt": prompt, "time": t0, "status": "done", "done_time": time.time(), "motion_id": mid,
              "gpu_s": float(out.get("gpu_seconds", time.time() - t0))})
    QUEUE.write_text(json.dumps(q, indent=1))
    return {"queued": False, "motion_id": mid, "budget": budget()}


# ---------------- chat / voice brain ----------------

class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    motion_id: str | None = None
    last_feedback: dict | None = None
    history: list[dict] = Field(default_factory=list, max_length=12)


def _find_motion(text: str) -> str | None:
    t = text.lower()
    lib = _library()
    for mid, words in ALIASES.items():
        if mid in lib and any(re.search(rf"\b{re.escape(w)}", t) for w in words):
            return mid
    best, score = None, 0
    for mid, item in lib.items():
        words = set(re.findall(r"[a-z]+", (item["title"] + " " + mid.replace("_", " ")).lower())) - {"the", "a", "with"}
        hit = sum(1 for w in words if len(w) > 2 and re.search(rf"\b{w}", t))
        if hit > score:
            best, score = mid, hit
    return best


def _has(t: str, *words: str) -> bool:
    return any(re.search(rf"\b{re.escape(w)}\b", t) for w in words)


def _rule_brain(msg: str, cur: str | None, fb: dict | None) -> dict:
    t = msg.lower()
    acts: list[dict] = []
    parts = [p for p in re.split(r"\bthen\b|,|\band after that\b|\bfollowed by\b", t) if p.strip()]
    if len(parts) >= 2:
        ids = [m for m in (_find_motion(p) for p in parts) if m]
        if len(ids) >= 2:
            names = ", then ".join(_motion(i)["title"] for i in ids)
            return {"reply": f"Here's the sequence: {names}.", "actions": [{"type": "sequence", "ids": ids}]}
    m = re.search(r"\bstep\s*(\d+)", t)
    if m and cur:
        n = int(m.group(1))
        st = _motion(cur)["steps"]
        if 1 <= n <= len(st):
            return {"reply": f"Step {n}: {st[n - 1]['text']}. Watch me, then try it.",
                    "actions": [{"type": "step", "index": n}]}
    if _has(t, "next step", "next") and cur:
        return {"reply": "Next step.", "actions": [{"type": "step", "index": "next"}]}
    if _has(t, "slow", "slower", "slow down"):
        return {"reply": "Slowing it down to half speed.", "actions": [{"type": "speed", "value": 0.5}]}
    if _has(t, "faster", "normal speed", "full speed"):
        return {"reply": "Back to normal speed.", "actions": [{"type": "speed", "value": 1.0}]}
    if _has(t, "mirror"):
        return {"reply": "Mirrored, so you can follow me like a mirror.", "actions": [{"type": "mirror"}]}
    if _has(t, "practice", "check me", "camera", "watch me", "my turn", "try it"):
        return {"reply": "Get your whole body in the camera. I'll count you in.",
                "actions": [{"type": "practice"}]}
    if _has(t, "how did i", "feedback", "score", "how am i"):
        if fb and fb.get("tips"):
            return {"reply": f"Score {fb.get('score')}. " + " ".join(fb["tips"][:2]), "actions": []}
        return {"reply": "Do one round in front of the camera first, then I can tell you.", "actions": []}
    found = _find_motion(t)
    generic = re.sub(r"\b(teach|show|me|how|do|i|to|a|an|the|please|can|you|learn|want|it|this|move|again|"
                     r"break|down|steps|explain|step|by)\b", " ", t)
    asked_new = not found and _has(t, "teach", "show", "how do", "learn") and len(generic.split()) >= 1
    if asked_new:
        if budget()["max_new_moves_this_week"] <= budget()["queued"]:
            return {"reply": "I don't know that move yet and this week's generation budget is used up. "
                              "Upload a video of it and I'll learn it right now.", "actions": []}
        n = _queue(msg.strip())
        return {"reply": f"I don't know that move yet, so I've queued it for my motion generator "
                         f"(position {n}). If you have a video of it, upload it and I'll learn it right now.",
                "actions": []}
    if _has(t, "break it down", "steps", "explain", "teach", "how do", "show") or found:
        mid = found or cur
        if mid:
            st = _motion(mid)["steps"]
            lines = " ".join(f"Step {s['index']}: {s['text']}." for s in st[:4])
            acts = [{"type": "select", "motion_id": mid}, {"type": "play"}] if mid != cur else [{"type": "play"}]
            return {"reply": f"{_motion(mid)['title']}. {lines} Say 'step 1' to drill a step, or 'practice' "
                             "when you're ready.", "actions": acts}
    if _has(t, "hi", "hello", "hey"):
        return {"reply": "Hi! Tell me what you want to learn, upload a video, or pick a move below.",
                "actions": []}
    if len(t.split()) >= 2:
        n = _queue(msg.strip())
        return {"reply": f"I don't have '{msg.strip()}' yet. I've queued it for my motion generator "
                         f"(position {n}). Meanwhile you can upload a video of it and I'll learn it from that.",
                "actions": []}
    return {"reply": "Try: 'teach me a squat', 'slower', 'step 2', 'mirror', or 'practice'.", "actions": []}


def llm_json(messages: list[dict], timeout: int = 25) -> dict | None:
    """Chat completion that must return a JSON object. Azure OpenAI first, Groq as fallback."""
    ep, key = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/"), os.environ.get("AZURE_OPENAI_API_KEY")
    if ep and key:
        dep = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
        ver = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")
        url, headers = f"{ep}/openai/deployments/{dep}/chat/completions?api-version={ver}", {"api-key": key}
        body = {"messages": messages, "response_format": {"type": "json_object"}}
    elif os.environ.get("GROQ_API_KEY"):
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}
        body = {"model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"), "messages": messages,
                "response_format": {"type": "json_object"}}
    else:
        return None
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={**headers, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(json.loads(r.read())["choices"][0]["message"]["content"])
    except Exception as e:  # never log the key; status/type only
        print("LLM call failed:", type(e).__name__, getattr(e, "code", ""), flush=True)
        return None


def _llm_brain(msg: str, cur: str | None, fb: dict | None, history: list[dict]) -> dict | None:
    lib = _library()
    ctx = {"library": {k: v["title"] for k, v in lib.items()}, "current": cur,
           "steps": _motion(cur)["steps"] if cur else None, "last_feedback": fb}
    system = ("You are MotionMind, a warm, concise movement coach inside a mobile app with a 3D avatar. "
              "Only use facts in CONTEXT; never invent measurements. Reply in <=3 short sentences. "
              "Return JSON {\"reply\": str, \"actions\": [ ... ]} where actions are any of "
              "{\"type\":\"select\",\"motion_id\":id} {\"type\":\"play\"} {\"type\":\"pause\"} "
              "{\"type\":\"speed\",\"value\":0.25-1.5} {\"type\":\"step\",\"index\":n|\"next\"} {\"type\":\"mirror\"} "
              "{\"type\":\"practice\"} {\"type\":\"sequence\",\"ids\":[id,...]} "
              "{\"type\":\"generate\",\"prompt\":str} (only if the move is not in the library). "
              "Rules: when the user wants 2+ moves, use ONE sequence action (not several selects). "
              "If a requested move is not in the library, say so honestly, add a generate action with a precise "
              "one-sentence motion description, and offer the closest library move clearly labelled as a stand-in. "
              "For pain or injury, suggest gentle options and recommend checking with a physiotherapist. "
              f"CONTEXT: {json.dumps(ctx)}")
    msgs = [{"role": "system", "content": system}]
    msgs += [{"role": h.get("role", "user"), "content": str(h.get("content", ""))[:500]}
             for h in history[-8:] if h.get("role") in ("user", "assistant")]
    msgs.append({"role": "user", "content": msg})
    out = llm_json(msgs)
    if not isinstance(out, dict):
        return None
    acts = [a for a in out.get("actions", []) if isinstance(a, dict) and a.get("type") in
            {"select", "play", "pause", "speed", "step", "mirror", "practice", "generate", "sequence"}]
    for a in acts:
        if a["type"] == "sequence" and not all(i in lib for i in a.get("ids", [])):
            return None
    for a in acts:
        if a["type"] == "select" and a.get("motion_id") not in lib:
            return None
        if a["type"] == "generate" and not os.environ.get("MODAL_GENERATE_URL"):
            _queue(str(a.get("prompt", msg))[:200])
    return {"reply": str(out.get("reply", ""))[:600], "actions": acts}


@app.post("/api/chat")
def chat(inp: ChatIn):
    cur = inp.motion_id if inp.motion_id and inp.motion_id in _library() else None
    return _llm_brain(inp.message, cur, inp.last_feedback, inp.history) or _rule_brain(inp.message, cur, inp.last_feedback)


@app.get("/api/health")
def health():
    return {"ok": True, "motions": len(_library()), "avatars": len(list(AVATAR_DIR.glob("*.vrm"))),
            "llm": bool(os.environ.get("AZURE_OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY")),
            "live_gpu": bool(os.environ.get("MODAL_GENERATE_URL"))}


from app import game as _game  # noqa: E402

_game.register(app, _library, llm_json)


def _similarity(expert_body, learner_body, learner_fps, expert_fps):
    lb = sd.resample(learner_body, learner_fps, expert_fps)
    if len(lb) < 10:
        return 0.0
    rep, _, _ = sd.coach(expert_body, lb, expert_fps)
    return rep["similarity"]


from app import quest as _quest  # noqa: E402

_quest.register(app, _library, llm_json, _queue, _motion, _similarity)

from app import sandbox as _sandbox  # noqa: E402

_sandbox.register(app, _library, llm_json)
app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True), name="static")
