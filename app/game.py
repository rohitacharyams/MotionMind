"""Shadow Duel: camera-controlled reaction/sparring game built on the motion library.

The opponent attacks with real generated motions. Impact moments are measured from
the motion data itself (peak reach of a hand/foot), so dodge windows line up with
what the player actually sees.
"""
from __future__ import annotations

import json

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.skill import kimodo_io, skeletons as sk

router = APIRouter()
ATTACKS = {           # motion id -> (name, defences that work)
    "jab": ("Jab", ["slip", "duck", "block"]),
    "jab_cross": ("Jab-cross", ["duck", "block"]),
    "uppercut": ("Uppercut", ["slip", "block"]),
    "roundhouse_kick": ("Roundhouse kick", ["duck", "block"]),
    "front_kick": ("Front kick", ["block"]),
}
_I = {n: i for i, n in enumerate(sk.SOMA77_NAMES)}
_cache: dict[str, list] = {}


def impacts(npz_path, fps: float = 30.0, min_reach: float = 0.55) -> list[dict]:
    """Peaks of horizontal reach of any hand/foot away from the hips."""
    key = str(npz_path)
    if key in _cache:
        return _cache[key]
    j = kimodo_io.load_kimodo_npz(npz_path).joints
    hip = j[:, _I["Hips"]]
    hits = []
    for limb in ("LeftHand", "RightHand", "LeftFoot", "RightFoot"):
        d = np.linalg.norm((j[:, _I[limb]] - hip)[:, [0, 2]], axis=1)
        need = min_reach + (0.2 if "Foot" in limb else 0.0)       # feet: ignore ordinary stepping
        for k in range(2, len(d) - 2):
            if d[k] >= need and d[k] == d[k - 2:k + 3].max():
                h = float(j[k, _I[limb], 1] - hip[k, 1])
                hits.append({"t": round(k / fps, 3), "limb": limb, "reach": round(float(d[k]), 2),
                             "height": "high" if h > 0.35 else "mid"})
    hits.sort(key=lambda x: x["t"])
    merged = []                                  # drop near-duplicates (same strike seen by two joints)
    for h in hits:
        if not merged or h["t"] - merged[-1]["t"] > 0.25:
            merged.append(h)
    _cache[key] = merged
    return merged


def attack_list(library: dict) -> list[dict]:
    out = []
    for mid, (name, defences) in ATTACKS.items():
        if mid in library:
            hits = impacts(library[mid]["path"])
            if hits:
                out.append({"id": mid, "name": name, "defences": defences, "impacts": hits})
    return out


class RoundStats(BaseModel):
    level: int = Field(ge=1, le=50)
    score: int = Field(ge=0, le=10_000_000)
    events: list[dict] = Field(max_length=400)      # {attack, defence, result, reaction_ms}


def coach_prompt(stats: RoundStats) -> list[dict]:
    ev = stats.events[-200:]
    by = {}
    for e in ev:
        a = str(e.get("attack", "?"))[:30]
        d = by.setdefault(a, {"n": 0, "defended": 0, "rt": []})
        d["n"] += 1
        d["defended"] += e.get("result") == "defended"
        if isinstance(e.get("reaction_ms"), (int, float)):
            d["rt"].append(float(e["reaction_ms"]))
    summary = {a: {"attempts": d["n"], "defended": d["defended"],
                   "median_reaction_ms": int(np.median(d["rt"])) if d["rt"] else None} for a, d in by.items()}
    used = {}
    for e in ev:
        used[str(e.get("defence"))[:12]] = used.get(str(e.get("defence"))[:12], 0) + 1
    ctx = {"level": stats.level, "score": stats.score, "per_attack": summary, "defences_used": used}
    return [{"role": "system", "content":
             "You are the corner coach in a camera-controlled boxing reaction game. Using ONLY the numbers in "
             "CONTEXT, return JSON {\"headline\": str (<=8 words), \"tips\": [2-3 short, specific tips], "
             "\"next_focus\": one attack id from CONTEXT}. Mention real numbers (ms, counts). Be upbeat and "
             "concrete. If a defence is overused, say so. CONTEXT: " + json.dumps(ctx)}]


def fallback_coach(stats: RoundStats) -> dict:
    ev = stats.events
    worst, rate = None, 2.0
    for a in {e.get("attack") for e in ev}:
        xs = [e for e in ev if e.get("attack") == a]
        r = sum(e.get("result") == "defended" for e in xs) / max(len(xs), 1)
        if r < rate:
            worst, rate = a, r
    rts = [e["reaction_ms"] for e in ev if isinstance(e.get("reaction_ms"), (int, float))]
    tips = [f"You defended {sum(e.get('result') == 'defended' for e in ev)} of {len(ev)} attacks."]
    if rts:
        tips.append(f"Median reaction {int(np.median(rts))} ms - react on the shoulder, not the fist.")
    if worst:
        tips.append(f"Weakest against {worst} ({int(rate * 100)}% defended).")
    return {"headline": "Round complete", "tips": tips, "next_focus": worst}


def register(app, library_fn, llm_json):
    @router.get("/api/game/attacks")
    def game_attacks():
        return attack_list(library_fn())

    @router.post("/api/game/coach")
    def game_coach(stats: RoundStats):
        if not stats.events:
            raise HTTPException(400, "no events")
        out = llm_json(coach_prompt(stats))
        if not isinstance(out, dict) or not out.get("tips"):
            out = fallback_coach(stats)
        return {"headline": str(out.get("headline", ""))[:80],
                "tips": [str(t)[:200] for t in out.get("tips", [])][:3],
                "next_focus": out.get("next_focus")}

    app.include_router(router)
