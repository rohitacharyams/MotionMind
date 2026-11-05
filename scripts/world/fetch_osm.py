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
RADIUS = 200  # metres around the centre
UA = {"User-Agent": "MotionMind-game-dev/0.1 (offline bake; contact via GitHub)"}

LOCATIONS = [
    {"id": "taj_mahal", "name": "Taj Mahal", "city": "Agra, India", "lat": 27.17375, "lon": 78.04210,
     "lm": {"kind": "taj", "lat": 27.17510, "lon": 78.04215}, "wall": [0.86, 0.66, 0.5], "ground": [0.72, 0.6, 0.45],
     "clues": ["This white marble tomb took about 22 years to build.",
               "An emperor built it in memory of his wife, Mumtaz Mahal.",
               "The river Yamuna flows right behind it."]},
    {"id": "times_square", "name": "Times Square", "city": "New York City, USA", "lat": 40.75800, "lon": -73.98550,
     "lm": {"kind": "times_square", "lat": 40.75645, "lon": -73.98620}, "wall": [0.62, 0.55, 0.5], "ground": [0.5, 0.5, 0.5],
     "clues": ["A glowing ball drops here every New Year's Eve.",
               "Broadway theatres are all around you.",
               "The streets here are numbered - you are near 42nd Street."]},
    {"id": "colosseum", "name": "Colosseum", "city": "Rome, Italy", "lat": 41.89021, "lon": 12.49223,
     "lm": {"kind": "colosseum"}, "wall": [0.88, 0.62, 0.42], "ground": [0.62, 0.58, 0.5],
     "clues": ["Gladiators fought in the arena here nearly 2,000 years ago.",
               "It could hold about 50,000 spectators.",
               "The ancient Forum of an empire is just next door."]},
    {"id": "eiffel_tower", "name": "Eiffel Tower", "city": "Paris, France", "lat": 48.85837, "lon": 2.29448,
     "lm": {"kind": "eiffel"}, "wall": [0.88, 0.84, 0.74], "ground": [0.6, 0.6, 0.55],
     "clues": ["This iron tower was built for a World's Fair in 1889.",
               "It is about 330 metres tall.",
               "The river Seine runs alongside."]},
    {"id": "shibuya", "name": "Shibuya Crossing", "city": "Tokyo, Japan", "lat": 35.65950, "lon": 139.70060,
     "lm": {"kind": "shibuya"}, "wall": [0.78, 0.78, 0.8], "ground": [0.5, 0.5, 0.52],
     "clues": ["Up to thousands of people cross here at once when the lights change.",
               "A statue of a loyal dog named Hachiko waits nearby.",
               "You are in the world's biggest metropolitan area."]},
    {"id": "sydney_opera", "name": "Sydney Opera House", "city": "Sydney, Australia", "lat": -33.85680, "lon": 151.21530,
     "lm": {"kind": "opera"}, "wall": [0.8, 0.72, 0.62], "ground": [0.6, 0.6, 0.58],
     "clues": ["Its roof looks like white sails or shells.",
               "It sits on a harbour famous for a big arched bridge.",
               "It's summer here at Christmas."]},
    {"id": "big_ben", "name": "Big Ben", "city": "London, United Kingdom", "lat": 51.50073, "lon": -0.12463,
     "lm": {"kind": "clocktower", "h": 96, "w": 12}, "wall": [0.82, 0.74, 0.58], "ground": [0.5, 0.52, 0.5],
     "clues": ["The great bell in this tower weighs more than 13 tonnes.",
               "Parliament meets in the long Gothic palace beside it.",
               "Red double-decker buses drive past - on the left."]},
    {"id": "burj_khalifa", "name": "Burj Khalifa", "city": "Dubai, UAE", "lat": 25.19720, "lon": 55.27440,
     "lm": {"kind": "skyscraper", "h": 828, "w": 60}, "wall": [0.9, 0.85, 0.75], "ground": [0.85, 0.78, 0.62],
     "clues": ["You're standing next to the tallest building on Earth.",
               "A huge dancing fountain plays here every evening.",
               "This city was a small pearl-diving town just a century ago."]},
    {"id": "india_gate", "name": "India Gate", "city": "New Delhi, India", "lat": 28.61290, "lon": 77.22950,
     "lm": {"kind": "arch", "h": 42, "w": 30, "d": 10}, "wall": [0.85, 0.68, 0.52], "ground": [0.6, 0.66, 0.45],
     "clues": ["This war memorial carries the names of over 13,000 soldiers.",
               "A long royal avenue leads from here to the President's house.",
               "The capital of the world's most populous country."]},
    {"id": "brandenburg", "name": "Brandenburg Gate", "city": "Berlin, Germany", "lat": 52.51628, "lon": 13.37770,
     "lm": {"kind": "gate", "h": 26, "w": 65, "d": 11}, "wall": [0.82, 0.8, 0.74], "ground": [0.55, 0.55, 0.52],
     "clues": ["A chariot pulled by four horses stands on top of this gate.",
               "A wall once divided this city right here.",
               "The wall fell in 1989."]},
    {"id": "st_basil", "name": "St Basil's Cathedral", "city": "Moscow, Russia", "lat": 55.75253, "lon": 37.62308,
     "lm": {"kind": "onion"}, "wall": [0.75, 0.4, 0.32], "ground": [0.45, 0.42, 0.42],
     "clues": ["Colourful onion-shaped domes, each one different.",
               "A huge red-walled fortress is right next to this square.",
               "Winters here drop below -20 C."]},
    {"id": "hagia_sophia", "name": "Hagia Sophia", "city": "Istanbul, Turkey", "lat": 41.00860, "lon": 28.98020,
     "lm": {"kind": "mosque", "h": 55, "w": 75}, "wall": [0.85, 0.72, 0.6], "ground": [0.6, 0.58, 0.52],
     "clues": ["Its giant dome has stood for almost 1,500 years.",
               "This city sits on two continents.",
               "It was once called Constantinople."]},
    {"id": "sagrada", "name": "Sagrada Familia", "city": "Barcelona, Spain", "lat": 41.40363, "lon": 2.17436,
     "lm": {"kind": "spires", "h": 172}, "wall": [0.86, 0.78, 0.64], "ground": [0.62, 0.6, 0.55],
     "clues": ["This church has been under construction since 1882.",
               "Its architect was Antoni Gaudi.",
               "The city's streets form a famous grid of cut-corner blocks."]},
    {"id": "marina_bay", "name": "Marina Bay Sands", "city": "Singapore", "lat": 1.28340, "lon": 103.86070,
     "lm": {"kind": "mbs"}, "wall": [0.8, 0.82, 0.84], "ground": [0.5, 0.6, 0.5],
     "clues": ["Three towers hold up a giant ship-shaped deck with a pool on top.",
               "You're about 1 degree north of the equator.",
               "This tiny country is also a single city."]},
    {"id": "gateway_india", "name": "Gateway of India", "city": "Mumbai, India", "lat": 18.92200, "lon": 72.83470,
     "lm": {"kind": "arch", "h": 26, "w": 24, "d": 15}, "wall": [0.8, 0.66, 0.5], "ground": [0.55, 0.52, 0.48],
     "clues": ["This basalt arch faces the Arabian Sea.",
               "It was built to welcome a British king in 1911.",
               "India's film industry, Bollywood, is based in this city."]},
    {"id": "tiananmen", "name": "Tiananmen", "city": "Beijing, China", "lat": 39.90750, "lon": 116.39130,
     "lm": {"kind": "palace_gate", "w": 66, "h": 34}, "wall": [0.7, 0.3, 0.25], "ground": [0.55, 0.53, 0.5],
     "clues": ["Behind this red gate lies the Forbidden City.",
               "The square in front is one of the largest in the world.",
               "Emperors ruled from here for about 500 years."]},
    {"id": "giza", "name": "Pyramids of Giza", "city": "Giza, Egypt", "lat": 29.97920, "lon": 31.13420,
     "lm": {"kind": "pyramid", "h": 138, "w": 230}, "wall": [0.85, 0.72, 0.52], "ground": [0.86, 0.74, 0.54],
     "clues": ["The last surviving wonder of the ancient world.",
               "Built around 4,500 years ago for a pharaoh.",
               "The longest river in the world flows nearby."]},
    {"id": "petronas", "name": "Petronas Towers", "city": "Kuala Lumpur, Malaysia", "lat": 3.15790, "lon": 101.71160,
     "lm": {"kind": "twin", "h": 452, "w": 46}, "wall": [0.8, 0.82, 0.84], "ground": [0.5, 0.58, 0.5],
     "clues": ["Two steel towers joined by a sky bridge.",
               "They were the world's tallest buildings from 1998 to 2004.",
               "The rainforest climate here is hot and humid all year."]},
]


def overpass(lat: float, lon: float) -> dict:
    q = f"""[out:json][timeout:90];
(
  way["building"](around:{RADIUS},{lat},{lon});
  way["highway"](around:{RADIUS},{lat},{lon});
  way["leisure"~"park|garden"](around:{RADIUS},{lat},{lon});
  way["landuse"~"grass|park|recreation_ground"](around:{RADIUS},{lat},{lon});
  way["natural"="water"](around:{RADIUS},{lat},{lon});
  way["waterway"="riverbank"](around:{RADIUS},{lat},{lon});
);
out geom tags;"""
    mirrors = ("https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
               "https://overpass.kumi.systems/api/interpreter")
    for attempt in range(3):
        for url in mirrors:
            try:
                req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(), headers=UA)
                return json.load(urllib.request.urlopen(req, timeout=180))
            except Exception as e:  # noqa: BLE001 - try the next mirror
                print("  overpass failed:", url, e)
        time.sleep(20 * (attempt + 1))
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
            try:
                d = bake(loc)
            except RuntimeError as e:
                print("  SKIPPED", loc["id"], e)
                continue
            f.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
            time.sleep(3)  # be polite to the free Overpass servers
        d = json.loads(f.read_text(encoding="utf-8"))
        for k in ("buildings", "roads", "parks", "water"):   # Unity JsonUtility can't read [[x,y],...]
            for it in d[k]:
                if it["p"] and isinstance(it["p"][0], list):
                    it["p"] = [c for pt in it["p"] for c in pt]
        d.update(loc)   # clue text / names may have been edited after the fetch
        facts_file = Path(__file__).with_name("facts.json")
        if facts_file.exists():
            d["facts"] = json.loads(facts_file.read_text(encoding="utf-8")).get(loc["id"], [])
        f.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        print(f"  {loc['id']:14s} buildings {len(d['buildings']):4d} roads {len(d['roads']):4d} parks {len(d['parks']):3d} water {len(d['water']):3d}")
        index.append(loc["id"])
    (OUT / "index.json").write_text(json.dumps({"ids": index}), encoding="utf-8")
    world_map()

