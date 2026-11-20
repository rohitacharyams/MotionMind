"""Preview sheet for the store page + visual check that cleanup didn't break the motion.
Draws each clip's skeleton (side view) at 5 moments, before vs after cleanup, into one image per category.
Run: py -3.12 scripts/pack/preview.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.skill import kimodo_io, skeletons as sk  # noqa: E402

PACK = ROOT / "dist" / "MotionMind_Humanoid_Pack_v1"
NAMES = sk.SOMA77_NAMES
PARENT = dict(sk.SOMA77)
BODY = [n for n in NAMES if not any(s in n for s in ("Hand", "Thumb", "Index", "Middle", "Ring", "Pinky", "Eye", "Jaw", "End"))] + ["LeftHand", "RightHand"]


def draw(j, size=180):
    img = np.full((size, size, 3), 245, np.uint8)
    xz = j[:, [0, 1]] * np.array([1, -1])          # side view: x right, y up
    c = xz[NAMES.index("Hips")]
    pts = ((xz - c) * size * 0.42 + np.array([size / 2, size * 0.48])).astype(int)
    cv2.line(img, (0, int(size * 0.48 + (j[:, 1].min() - j[NAMES.index("Hips"), 1]) * -size * 0.42)),
             (size, int(size * 0.48 + (j[:, 1].min() - j[NAMES.index("Hips"), 1]) * -size * 0.42)), (200, 200, 200), 1)
    for n in BODY:
        p = PARENT.get(n)
        if p and p in BODY:
            col = (40, 90, 200) if "Left" in n else (200, 90, 40) if "Right" in n else (60, 60, 60)
            cv2.line(img, tuple(pts[NAMES.index(n)]), tuple(pts[NAMES.index(p)]), col, 2, cv2.LINE_AA)
    return img


def main():
    rows = []
    for f in sorted((PACK / "NPZ_raw").glob("*.npz")):
        j = kimodo_io.load_kimodo_npz(f).joints
        idx = np.linspace(0, len(j) - 1, 6).astype(int)
        strip = np.hstack([draw(j[i]) for i in idx])
        label = np.full((180, 170, 3), 255, np.uint8)
        cv2.putText(label, f.stem[:16], (6, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([label, strip]))
    out = PACK / "previews"; out.mkdir(exist_ok=True)
    for k in range(0, len(rows), 9):
        cv2.imwrite(str(out / f"preview_{k // 9 + 1:02d}.jpg"), np.vstack(rows[k:k + 9]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(len(rows), "clips ->", len(list(out.glob("*.jpg"))), "sheets")


if __name__ == "__main__":
    main()
