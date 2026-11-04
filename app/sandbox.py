"""Open-world sandbox brain: turn what the player says to the companion into concrete actions.

The Unity client does the moving (NavMesh + root motion); this only decides WHAT to do.
Action schema (list, executed in order):
  {"do": "move",  "dir": "forward|back|left|right", "meters": 3}
  {"do": "goto",  "target": "car"}            # any tagged object name in the scene
  {"do": "grab",  "target": "crate"} / {"do": "drop"} / {"do": "push", "target": "car"}
  {"do": "climb", "target": "ladder"} / {"do": "follow"} / {"do": "stop"}
  {"do": "emote", "motion": "<library id>"}   # dance, wave, ... from the motion library
"""
from __future__ import annotations

import re

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter()
DIRS = {"forward": "forward", "ahead": "forward", "straight": "forward", "back": "back", "backward": "back",
        "backwards": "back", "left": "left", "right": "right"}
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10, "a few": 3, "few": 3}
VERBS = {"grab": "grab", "pick up": "grab", "pick": "grab", "lift": "grab", "carry": "grab", "hold": "grab",
         "drop": "drop", "put down": "drop", "let go": "drop", "push": "push", "shove": "push",
         "climb": "climb", "follow": "follow", "come": "follow", "stop": "stop", "wait": "stop", "stay": "stop",
         "go to": "goto", "walk to": "goto", "run to": "goto", "go near": "goto"}


class Cmd(BaseModel):
    text: str = Field(..., max_length=300)
    objects: list[str] = Field(default_factory=list, max_length=200)  # names of interactable objects nearby
    emotes: list[str] = Field(default_factory=list, max_length=200)   # animations the client can play


def _emote(p: str, emotes: list[str]) -> str | None:
    """Best emote whose name words mostly appear in the phrase ('sit down' -> sit_down_chair)."""
    words = set(re.findall(r"[a-z]+", p))
    best, score = None, 0.0
    for e in emotes:
        toks = [t for t in re.split(r"[_\W\d]+", e.lower()) if t and t not in ("chair", "idle", "f", "m")]
        s = sum(t in words for t in toks) / len(toks) if toks else 0
        if s > score:
            best, score = e, s
    return best if score >= 0.6 else None


def _rule(text: str, objects: list[str], emotes: list[str]) -> list[dict] | None:
    """Fast, deterministic parse for the common game commands; None means 'ask the LLM'."""
    out = []
    for part in re.split(r"\b(?:then|and then|and|,)\b", text.lower()):
        p = part.strip()
        if not p:
            continue
        m = re.search(r"(?:move|walk|go|run|step)?\s*(\d+(?:\.\d+)?|" + "|".join(NUM) + r")?\s*(?:steps?|m|meters?|metres?)?\s*\b("
                      + "|".join(DIRS) + r")\b(?:\s*(\d+(?:\.\d+)?|" + "|".join(NUM) + r"))?", p)
        if m and not any(o in p for o in objects):
            n = m.group(1) or m.group(3)
            meters = float(NUM.get(n, n)) if n else 3.0
            out.append({"do": "move", "dir": DIRS[m.group(2)], "meters": min(meters, 50.0),
                        "run": "run" in p})
            continue
        verb = next((v for k, v in VERBS.items() if re.search(rf"\b{k}\b", p)), None)
        target = next((o for o in sorted(objects, key=len, reverse=True) if o.lower() in p), None)
        if verb in ("drop", "follow", "stop"):
            out.append({"do": verb})
        elif verb and target:
            out.append({"do": verb, "target": target, "run": "run" in p})
        else:
            emote = _emote(p, emotes)
            if not emote:
                return None
            out.append({"do": "emote", "motion": emote})
    return out or None


def register(app, library_fn, llm_json):
    @router.post("/api/sandbox/command")
    def command(c: Cmd):
        emotes = c.emotes or sorted(library_fn())
        acts = _rule(c.text, c.objects, emotes)
        src = "rules"
        if acts is None:
            r = llm_json([
                {"role": "system", "content": (
                    "You control a game companion in an open-world town. Convert the player's request into JSON "
                    '{"actions":[...],"say":"short in-character reply"}. Allowed actions: '
                    '{"do":"move","dir":"forward|back|left|right","meters":N}, {"do":"goto","target":OBJ}, '
                    '{"do":"grab","target":OBJ}, {"do":"drop"}, {"do":"push","target":OBJ}, {"do":"climb","target":OBJ}, '
                    '{"do":"follow"}, {"do":"stop"}, {"do":"emote","motion":EMOTE}. '
                    f"OBJ must be one of {c.objects}. EMOTE must be one of {emotes}. "
                    "If impossible, return no actions and say why in character.")},
                {"role": "user", "content": c.text}]) or {}
            ok = {"move", "goto", "grab", "drop", "push", "climb", "follow", "stop", "emote"}
            acts = [a for a in r.get("actions", []) if isinstance(a, dict) and a.get("do") in ok
                    and (a.get("target") is None or a["target"] in c.objects)
                    and (a.get("motion") is None or a["motion"] in emotes)][:8]
            return {"actions": acts, "say": str(r.get("say", ""))[:200], "source": "llm"}
        return {"actions": acts, "say": "", "source": src}

    app.include_router(router)
