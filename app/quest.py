"""Motion Quest: a never-ending adventure where the player gets their hero past obstacles by
TYPING / SAYING what the hero should do, or by ACTING IT OUT on camera.

* Language -> motion: synonyms first (instant, offline), then Azure OpenAI picks from the library.
* Validity is decided by game rules here, never by the LLM (so it can't be talked into a pass).
* Unknown verbs are queued for the motion generator: players grow the library.
"""
from __future__ import annotations

import json
import re

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.skill import kimodo_io, skeletons as sk

router = APIRouter()

# id: title, story, primary solutions, creative solutions, forbidden (reaction), hint, min level, prop
OBSTACLES = {
    "gap": dict(title="The Broken Path", story="The path crumbles into a dark crack.",
                ok=["jump_forward", "jump_turn"], creative=["cartwheel"], hint="Get over it - in the air.", lvl=1, prop="gap"),
    "steps": dict(title="Old Stone Steps", story="Steep steps lead up to the next ledge.",
                  ok=["climb_stairs"], creative=[], hint="Go up.", lvl=1, prop="steps"),
    "crate": dict(title="The Heavy Crate", story="A heavy crate blocks the corridor.",
                  ok=["lift_box"], creative=["deadlift", "front_kick", "soccer_kick"],
                  hint="Pick it up - with a straight back.", lvl=1, prop="crate"),
    "bell": dict(title="The Bell Gate", story="A gate opens only when the bell high above it rings. A ball lies at your feet.",
                 ok=["throw_ball", "basketball_shot"], creative=["baseball_pitch", "cricket_bowl", "tennis_serve"],
                 hint="Get the ball up to the bell.", lvl=2, prop="bell"),
    "guard": dict(title="The Grumpy Guard", story="A guard blocks the bridge. He hates violence and loves music.",
                  ok=["guitar_strum", "drumming", "hip_hop_groove", "salsa_basic"], creative=["moonwalk", "wave_hello"],
                  bad=["jab", "jab_cross", "uppercut", "roundhouse_kick", "front_kick", "soccer_kick"],
                  hint="Win him over. What does he love?", lvl=2, prop="guard"),
    "dust": dict(title="The Dusty Hall", story="Thick dust hides a pressure plate somewhere on the floor.",
                 ok=["sweep_floor"], creative=[], hint="Clean up.", lvl=3, prop="dust"),
    "beam": dict(title="The Wobbly Beam", story="A narrow beam crosses a pit. One wrong lean and you fall.",
                 ok=["balance_one_leg"], creative=["tree_pose"], hint="Find your balance.", lvl=3, prop="beam"),
    "blade": dict(title="The Swinging Blade", story="A blade swings at chest height across the corridor.",
                  ok=["squat"], creative=["plank", "pushup", "burpee", "sun_salutation"], hint="Get low.", lvl=4, prop="blade"),
    "boulder": dict(title="The Lever Boulder", story="A boulder sits on a lever. Knock it off to open the way.",
                    ok=["soccer_kick", "front_kick"], creative=["roundhouse_kick", "kettlebell_swing"],
                    hint="Use your legs.", lvl=4, prop="boulder"),
    "statues": dict(title="The Silent Orchestra", story="Stone musicians wait for someone to lead them.",
                    ok=["conduct_orchestra"], creative=["drumming", "guitar_strum"], hint="Lead the music.", lvl=5, prop="statues"),
    "golf": dict(title="The Tiny Hole", story="A small ball must roll into a hole across the lawn to open a hatch.",
                 ok=["golf_swing"], creative=["soccer_kick"], hint="A gentle, precise swing.", lvl=5, prop="golf"),
    "shadow": dict(title="The Dancing Shadow", story="Your own shadow blocks the way and only moves if you out-dance it.",
                   ok=["hip_hop_groove", "moonwalk", "spin_turn"], creative=["salsa_basic", "jumping_jacks"],
                   hint="Dance!", lvl=6, prop="shadow"),
}

SYN = {  # word stems -> motion ids (fast path, no LLM needed)
    "jump": ["jump_forward"], "leap": ["jump_forward"], "hop": ["jump_forward"], "spin jump": ["jump_turn"], "turn": ["jump_turn"], "cartwheel": ["cartwheel"],
    "climb": ["climb_stairs"], "stair": ["climb_stairs"], "step up": ["climb_stairs"],
    "lift": ["lift_box"], "pick": ["lift_box"], "carry": ["lift_box"], "deadlift": ["deadlift"],
    "throw": ["throw_ball"], "toss": ["throw_ball"], "shoot": ["basketball_shot"], "pitch": ["baseball_pitch"],
    "bowl": ["cricket_bowl"], "serve": ["tennis_serve"], "guitar": ["guitar_strum"], "strum": ["guitar_strum"],
    "drum": ["drumming"], "dance": ["hip_hop_groove"], "salsa": ["salsa_basic"], "moonwalk": ["moonwalk"],
    "spin": ["spin_turn"], "wave": ["wave_hello"], "greet": ["wave_hello"], "sweep": ["sweep_floor"],
    "broom": ["sweep_floor"], "clean": ["sweep_floor"], "balance": ["balance_one_leg"], "tree pose": ["tree_pose"],
    "squat": ["squat"], "duck": ["squat"], "crouch": ["squat"], "plank": ["plank"], "push-up": ["pushup"],
    "pushup": ["pushup"], "kick": ["front_kick"], "roundhouse": ["roundhouse_kick"], "punch": ["jab"],
    "jab": ["jab"], "uppercut": ["uppercut"], "conduct": ["conduct_orchestra"], "golf": ["golf_swing"],
    "putt": ["golf_swing"], "walk": ["walk"], "burpee": ["burpee"], "jumping jack": ["jumping_jacks"],
}


def _syn(text: str, lib: dict) -> list[str]:
    t = text.lower()
    hits = []
    for part in re.split(r"\bthen\b|,|\band then\b|;", t):
        best = None
        for w, ids in SYN.items():
            m = re.search(rf"\b{re.escape(w)}", part)
            if m and ids[0] in lib and (best is None or m.start() < best[0]):
                best = (m.start(), ids[0])
        if best:
            hits.append(best[1])
    return hits


class ActIn(BaseModel):
    steps: list[str] = Field(min_length=1, max_length=4)       # obstacle ids still to solve, in order
    text: str = Field(min_length=1, max_length=200)
    used: list[str] = Field(default_factory=list, max_length=40)
    no_repeat: bool = False


def judge(steps: list[str], ids: list[str], used: list[str], no_repeat: bool) -> list[dict]:
    """Deterministic rules: walk the requested motions against the remaining obstacle steps."""
    out, k = [], 0
    for mid in ids:
        if k >= len(steps):
            break
        ob = OBSTACLES[steps[k]]
        if no_repeat and (mid in used or any(o["motion"] == mid for o in out)):
            out.append({"step": steps[k], "motion": mid, "result": "repeat"})
            break
        if mid in ob["ok"]:
            out.append({"step": steps[k], "motion": mid, "result": "pass"}); k += 1
        elif mid in ob["creative"]:
            out.append({"step": steps[k], "motion": mid, "result": "creative"}); k += 1
        elif mid in ob.get("bad", []):
            out.append({"step": steps[k], "motion": mid, "result": "bad"}); break
        else:
            out.append({"step": steps[k], "motion": mid, "result": "fail"}); break
    return out


SAY = {"gap": "jump forward over the crack", "steps": "climb up the stairs", "crate": "lift the crate",
       "bell": "throw the ball at the bell", "guard": "play the guitar for him", "dust": "sweep the floor",
       "beam": "balance on one leg", "blade": "squat down low", "boulder": "kick the boulder",
       "statues": "conduct the orchestra", "golf": "swing the golf club", "shadow": "dance hip hop"}


def register(app, library_fn, llm_json, queue_fn, motion_fn, coach_fn):
    @router.get("/api/quest/obstacles")
    def obstacles():
        lib = library_fn()
        return {k: {**{kk: vv for kk, vv in v.items() if kk not in ("ok", "creative", "bad")}, "say": SAY.get(k)}
                for k, v in OBSTACLES.items() if all(m in lib for m in v["ok"])}

    @router.post("/api/quest/act")
    def act(inp: ActIn):
        lib = library_fn()
        if any(s not in OBSTACLES for s in inp.steps):
            raise HTTPException(400, "unknown obstacle")
        ids = _syn(inp.text, lib)
        narration = None
        if not ids:
            ctx = {k: v["title"] for k, v in lib.items() if not k.startswith("upload_")}
            scene = [OBSTACLES[s]["story"] for s in inp.steps]
            out = llm_json([{"role": "system", "content":
                "You are the motion parser of an adventure game. The hero can ONLY perform motions from LIBRARY. "
                "For each action the player asks for (in order, max 3), pick the CLOSEST library motion that a person "
                "would physically do to carry it out, and rate confidence 0-1 that it matches what they mean. "
                "Examples: 'leap across' -> jump_forward 0.9; 'serenade him' -> guitar_strum 0.8; "
                "'get under it' -> squat 0.7; 'boot the rock' -> soccer_kick 0.8; 'lead the band' -> conduct_orchestra 0.9; "
                "'swim across' -> walk 0.1; 'fly' -> jump_forward 0.2. "
                "Return JSON {\"picks\": [{\"id\": library id, \"confidence\": number, \"action\": the player's verb phrase}], "
                "\"narration\": one vivid present-tense sentence of the hero doing it}. "
                "Do NOT judge whether it solves the scene. "
                f"SCENE: {json.dumps(scene)} LIBRARY: {json.dumps(ctx)}"},
                {"role": "user", "content": inp.text}])
            if isinstance(out, dict):
                picks = [p for p in (out.get("picks") or []) if isinstance(p, dict)][:3]
                conf = lambda p: float(p.get("confidence") or 0) if isinstance(p.get("confidence"), (int, float, str)) else 0.0
                ids = [p["id"] for p in picks if p.get("id") in lib and conf(p) >= 0.45]
                narration = str(out.get("narration") or "")[:200] or None
                low = [p for p in picks if conf(p) < 0.45]
                if not ids and low:
                    what = str(low[0].get("action") or inp.text)[:80]
                    n = queue_fn(what)
                    return {"motions": [], "results": [], "learning": what, "queue": n,
                            "narration": f"Your hero doesn't know how to {what} yet - it's been added to their "
                                         "training. Try another way!"}
        if not ids:
            return {"motions": [], "results": [], "narration": "Your hero looks at you, puzzled. Try describing a body movement."}
        res = judge(inp.steps, ids, inp.used, inp.no_repeat)
        return {"motions": [r["motion"] for r in res], "results": res, "narration": narration}

    class RecIn(BaseModel):
        steps: list[str] = Field(min_length=1, max_length=4)
        fps: float = Field(gt=1, le=120)
        landmarks: list[list[list[float]]]

    @router.post("/api/quest/recognize")
    def recognize(inp: RecIn):
        """Which library motion did the player just act out? Compare to the plausible candidates."""
        arr = np.asarray(inp.landmarks, float)
        if arr.ndim != 3 or arr.shape[1:] != (33, 3) or not 10 <= len(arr) <= 1500:
            raise HTTPException(400, "landmarks must be T x 33 x 3")
        lib = library_fn()
        ob = OBSTACLES.get(inp.steps[0])
        if not ob:
            raise HTTPException(400, "unknown obstacle")
        cands = [m for m in dict.fromkeys(ob["ok"] + ob["creative"] + ob.get("bad", []) +
                                          ["squat", "wave_hello", "jab", "walk"]) if m in lib]
        learner = sk.mediapipe_to_body(arr)
        scores = []
        for m in cands:
            mm = motion_fn(m)
            body = mm["_body"]
            lr = coach_fn(body, learner, inp.fps, mm["fps"])
            scores.append((lr, m))
        scores.sort(reverse=True)
        best_sim, best = scores[0]
        res = judge(inp.steps, [best], [], False)
        return {"motion": best, "similarity": round(float(best_sim), 3), "ranking": [[m, round(float(s), 3)] for s, m in scores[:5]],
                "results": res}

    @router.get("/api/quest/events/{mid}")
    def events(mid: str):
        """Key moments for prop interaction, measured from the motion itself."""
        lib = library_fn()
        if mid not in lib or lib[mid]["kind"] != "kimodo":
            raise HTTPException(404)
        j = kimodo_io.load_kimodo_npz(lib[mid]["path"]).joints
        I = {n: i for i, n in enumerate(sk.SOMA77_NAMES)}
        fps = 30.0
        hands = j[:, [I["LeftHand"], I["RightHand"]]]
        sp = {}
        for limb in ("LeftHand", "RightHand", "LeftFoot", "RightFoot"):
            v = np.linalg.norm(np.diff(j[:, I[limb]], axis=0), axis=1) * fps
            k = int(v.argmax())
            sp[limb] = {"t": round((k + 1) / fps, 3), "speed": round(float(v[k]), 2)}
        fastest = max(sp, key=lambda k: sp[k]["speed"])
        hy = hands[:, :, 1].mean(1)
        grab = int(hy[: int(len(hy) * 0.6)].argmin())
        return {"fastest_limb": fastest, "release_t": sp[fastest]["t"], "limbs": sp,
                "grab_t": round(grab / fps, 3), "duration_s": round(len(j) / fps, 3)}

    app.include_router(router)
