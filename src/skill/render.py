"""Minimal OpenCV skeleton renderer (front + side orthographic views) -> H.264 MP4."""
from __future__ import annotations

import subprocess

import cv2
import imageio_ffmpeg
import numpy as np


def _project(p: np.ndarray, axis_h: int, center: np.ndarray, scale: float, size: int,
             floor_y: float) -> np.ndarray:
    x = (p[..., axis_h] - center[axis_h]) * scale + size / 2
    y = size * 0.9 - (p[..., 1] - floor_y) * scale
    return np.stack([x, y], -1)


def draw_views(frames: list[tuple[np.ndarray, list, tuple]], size: int = 480,
               highlight: dict | None = None, labels: list[str] | None = None,
               ref_all: np.ndarray | None = None) -> np.ndarray:
    """frames: [(joints (J,3), bones, bgr)] drawn overlaid in each view."""
    allp = ref_all if ref_all is not None else np.concatenate([f[0] for f in frames])
    center = (allp.min(0) + allp.max(0)) / 2
    floor = allp[:, 1].min()
    scale = size * 0.8 / max(np.ptp(allp, 0).max(), 1e-6)
    img = np.full((size, size * 2, 3), 24, np.uint8)
    for v, axis_h in enumerate((0, 2)):           # front (x-y), side (z-y)
        off = v * size
        gy = int(size * 0.9)
        cv2.line(img, (off + 10, gy), (off + size - 10, gy), (70, 70, 70), 1)
        cv2.putText(img, ("front", "side")[v], (off + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (160, 160, 160), 1, cv2.LINE_AA)
        for li, (joints, bones, color) in enumerate(frames):
            p2 = _project(joints, axis_h, center, scale, size, floor)
            p2[:, 0] += off
            for a, b in bones:
                cv2.line(img, tuple(map(int, p2[a])), tuple(map(int, p2[b])), color, 2, cv2.LINE_AA)
            if highlight and highlight.get("layer") == li:
                for j in highlight["idx"]:
                    cv2.circle(img, tuple(map(int, p2[j])), 9, (0, 0, 255), 2, cv2.LINE_AA)
    for i, t in enumerate(labels or []):
        cv2.putText(img, t, (10, size - 12 - 22 * (len(labels) - 1 - i)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def write_mp4(path: str, frames: list[np.ndarray], fps: float) -> None:
    h, w = frames[0].shape[:2]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")
