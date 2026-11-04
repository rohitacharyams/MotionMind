"""Fetch real street layouts from OpenStreetMap for each game location and bake them for Unity.

Output per location: unity/Sandbox/Assets/MotionMind/Resources/Locations/<id>.json with buildings
(footprint polygons in local metres + height), roads (polylines + width), parks and water.
Also writes a world map image (Natural Earth, public domain) for the where-on-Earth guess.

Data (c) OpenStreetMap contributors, ODbL. The game must show that credit (it does, in the HUD).
Run:  py -3.12 scripts/world/fetch_osm.py
"""
from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "unity" / "Sandbox" / "Assets" / "MotionMind" / "Resources" / "Locations"
RADIUS = 260  # metres around the centre
UA = {"User-Agent": "MotionMind-game-dev/0.1 (offline bake; contact via GitHub)"}

LOCATIONS = [
    {"id": "taj_mahal", "name": "Taj Mahal", "city": "Agra, India", "lat": 27.17375, "lon": 78.04210,
     "clues": ["This white marble tomb took about 22 years to build.",
               "An emperor built it in memory of his wife, Mumtaz Mahal.",
               "The river Yamuna flows right behind it."]},
    {"id": "times_square", "name": "Times Square", "city": "New York City, USA", "lat": 40.75800, "lon": -73.98550,
     "clues": ["A glowing ball drops here every New Year's Eve.",
               "Broadway theatres are all around you.",
               "The streets here are numbered - you are near 42nd Street."]},
    {"id": "colosseum", "name": "Colosseum", "city": "Rome, Italy", "lat": 41.89021, "lon": 12.49223,
     "clues": ["Gladiators fought in the arena here nearly 2,000 years ago.",
               "It could hold about 50,000 spectators.",
               "The ancient Forum of an empire is just next door."]},
    {"id": "eiffel_tower", "name": "Eiffel Tower", "city": "Paris, France", "lat": 48.85837, "lon": 2.29448,
     "clues": ["This iron tower was built for a World's Fair in 1889.",
               "It is about 330 metres tall.",
               "The river Seine runs alongside."]},
    {"id": "shibuya", "name": "Shibuya Crossing", "city": "Tokyo, Japan", "lat": 35.65950, "lon": 139.70060,
     "clues": ["Up to thousands of people cross here at once when the lights change.",
               "A statue of a loyal dog named Hachiko waits nearby.",
               "You are in the world's biggest metropolitan area."]},
    {"id": "sydney_opera", "name": "Sydney Opera House", "city": "Sydney, Australia", "lat": -33.85680, "lon": 151.21530,
     "clues": ["Its roof looks like white sails or shells.",
               "It sits on a harbour famous for a big arched bridge.",
               "It's summer here at Christmas."]},
]


def overpass(lat: float, lon: float) -> dict:
    q = f"""[out:json][timeout:60];
(
  way["building"](around:{RADIUS},{lat},{lon});
  way["highway"](around:{RADIUS},{lat},{lon});
  way["leisure"~"park|garden"](around:{RADIUS},{lat},{lon});
  way["landuse"~"grass|park|recreation_ground"](around:{RADIUS},{lat},{lon});
  way["natural"="water"](around:{RADIUS},{lat},{lon});
  way["waterway"="riverbank"](around:{RADIUS},{lat},{lon});
);
out geom tags;"""
    for url in ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"):
        try:
            req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(), headers=UA)
            return json.load(urllib.request.urlopen(req, timeout=120))
        except Exception as e:  # noqa: BLE001 - try the mirror
            print("  overpass failed:", url, e)
            time.sleep(5)
    raise RuntimeError("all Overpass mirrors failed")


def height(tags: dict) -> float:
    for k in ("height", "building:height"):
        v = tags.get(k)
        if v:
            try:
                return max(3.0, min(float(v.split()[0].replace("m", "")), 330.0))
            except ValueError:
                pass
    lv = tags.get("building:levels")
    if lv:
        try:
            return max(3.0, float(lv.split(";")[0]) * 3.2)
        except ValueError:
            pass
    return 9.0


ROAD_W = {"motorway": 14, "trunk": 12, "primary": 11, "secondary": 9, "tertiary": 8, "residential": 6,
          "unclassified": 6, "service": 4, "pedestrian": 6, "footway": 2.5, "path": 2, "cycleway": 2, "steps": 2.5}


def bake(loc: dict) -> dict:
    lat0, lon0 = loc["lat"], loc["lon"]
    kx = 111320 * math.cos(math.radians(lat0))
    xy = lambda p: [round((p["lon"] - lon0) * kx, 2), round((p["lat"] - lat0) * 110540, 2)]  # east, north metres
    data = overpass(lat0, lon0)
    out = {k: v for k, v in loc.items()}
    out.update(buildings=[], roads=[], parks=[], water=[], credit="(c) OpenStreetMap contributors, ODbL")
    for el in data.get("elements", []):
        g, t = el.get("geometry"), el.get("tags", {})
        if not g or len(g) < 2:
            continue
        pts = [xy(p) for p in g]
        if "building" in t and len(pts) >= 4:
            out["buildings"].append({"p": pts[:-1] if pts[0] == pts[-1] else pts, "h": height(t),
                                     "name": t.get("name", ""), "min": float(t.get("min_height", 0) or 0)})
        elif "highway" in t:
            out["roads"].append({"p": pts, "w": ROAD_W.get(t["highway"], 5), "kind": t["highway"]})
        elif t.get("natural") == "water" or t.get("waterway") == "riverbank":
            out["water"].append({"p": pts})
        else:
            out["parks"].append({"p": pts})
    return out


def world_map():
    """Equirectangular land map 2048x1024 from Natural Earth (public domain)."""
    import cv2
    import numpy as np
    url = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
    gj = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))
    W, H = 2048, 1024
    img = np.zeros((H, W, 3), np.uint8); img[:] = (92, 62, 30)          # ocean (BGR)
    for f in gj["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            ring = np.array([[(lo + 180) / 360 * W, (90 - la) / 180 * H] for lo, la in poly[0]], np.int32)
            cv2.fillPoly(img, [ring], (120, 170, 140))
            cv2.polylines(img, [ring], True, (200, 230, 210), 2, cv2.LINE_AA)
    for i in range(1, 12):  # graticule
        cv2.line(img, (i * W // 12, 0), (i * W // 12, H), (110, 80, 45), 1)
    for i in range(1, 6):
        cv2.line(img, (0, i * H // 6), (W, i * H // 6), (110, 80, 45), 1)
    dst = OUT.parent / "worldmap.png"
    cv2.imwrite(str(dst), img)
    print("world map ->", dst)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for loc in LOCATIONS:
        f = OUT / f"{loc['id']}.json"
        if not f.exists():
            print("fetching", loc["name"])
            d = bake(loc)
            f.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
            time.sleep(3)  # be polite to the free Overpass servers
        d = json.loads(f.read_text(encoding="utf-8"))
        for k in ("buildings", "roads", "parks", "water"):   # Unity JsonUtility can't read [[x,y],...]
            for it in d[k]:
                if it["p"] and isinstance(it["p"][0], list):
                    it["p"] = [c for pt in it["p"] for c in pt]
        d.update(loc)   # clue text / names may have been edited after the fetch
        f.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        print(f"  {loc['id']:14s} buildings {len(d['buildings']):4d} roads {len(d['roads']):4d} parks {len(d['parks']):3d} water {len(d['water']):3d}")
        index.append(loc["id"])
    (OUT / "index.json").write_text(json.dumps({"ids": index}), encoding="utf-8")
    world_map()
