"""Creates the synthetic test image and test video (no downloads needed).

The pictures are drawn with OpenCV primitives: gradients, shapes, text, a
checkerboard and light noise, so there are many edges of different strength.
"""

from pathlib import Path

import cv2
import numpy as np


def _background(width, height):
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[np.newaxis, :]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, np.newaxis]
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[..., 0] = 60 + 120 * x
    img[..., 1] = 80 + 100 * y
    img[..., 2] = 140 + 60 * (1 - x) * (1 - y)
    return img


def _checkerboard(img, x0, y0, size, cells):
    for i in range(cells):
        for j in range(cells):
            if (i + j) % 2 == 0:
                p1 = (x0 + i * size, y0 + j * size)
                p2 = (x0 + (i + 1) * size - 1, y0 + (j + 1) * size - 1)
                cv2.rectangle(img, p1, p2, (255, 255, 255), thickness=-1)


def make_sample_image(width=640, height=480, seed=7):
    """Return a deterministic BGR uint8 test image."""
    rng = np.random.default_rng(seed)
    img = _background(width, height)
    img = np.clip(img, 0, 255).astype(np.uint8)
    s = min(width, height)
    cv2.circle(img, (int(width * 0.25), int(height * 0.35)), int(s * 0.18), (40, 40, 220), -1)
    cv2.circle(img, (int(width * 0.25), int(height * 0.35)), int(s * 0.18), (255, 255, 255), 3)
    cv2.rectangle(img, (int(width * 0.50), int(height * 0.15)), (int(width * 0.85), int(height * 0.45)),
                  (30, 200, 30), -1)
    cv2.rectangle(img, (int(width * 0.55), int(height * 0.20)), (int(width * 0.80), int(height * 0.40)),
                  (10, 10, 10), 2)
    triangle = np.array([[int(width * 0.15), int(height * 0.90)], [int(width * 0.40), int(height * 0.55)],
                         [int(width * 0.45), int(height * 0.92)]], dtype=np.int32)
    cv2.fillPoly(img, [triangle], (200, 120, 20))
    cv2.polylines(img, [triangle], True, (0, 0, 0), 2)
    cell = max(4, s // 24)
    _checkerboard(img, int(width * 0.58), int(height * 0.55), cell, 6)
    cv2.line(img, (0, int(height * 0.5)), (width - 1, int(height * 0.62)), (255, 255, 255), 2)
    cv2.putText(img, "GPU EDGE DEMO", (int(width * 0.08), int(height * 0.08) + 10),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.5, s / 480.0), (255, 255, 255), 2, cv2.LINE_AA)
    noise = rng.normal(0.0, 3.0, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def make_sample_video(path, width=640, height=360, frames=45, fps=30, seed=11):
    """Write a short synthetic video (MJPG .avi recommended). Returns the output Path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    background = np.clip(_background(width, height) + rng.normal(0.0, 2.0, (height, width, 3)), 0, 255)
    background = background.astype(np.uint8)
    suffix = path.suffix.lower()
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if suffix == ".mp4" else "MJPG"))
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    try:
        radius = max(6, height // 8)
        for t in range(frames):
            frame = background.copy()
            u = t / max(1, frames - 1)
            cx = int(width * (0.15 + 0.7 * u))
            cy = int(height * (0.5 + 0.25 * np.sin(2 * np.pi * u)))
            cv2.circle(frame, (cx, cy), radius, (40, 40, 230), -1)
            cv2.circle(frame, (cx, cy), radius, (255, 255, 255), 2)
            rx = int(width * (0.75 - 0.6 * u))
            cv2.rectangle(frame, (rx, int(height * 0.1)), (rx + width // 6, int(height * 0.1) + height // 5),
                          (30, 200, 30), -1)
            angle = 2 * np.pi * u
            center = (width // 2, int(height * 0.8))
            tip = (int(center[0] + 0.15 * width * np.cos(angle)), int(center[1] + 0.12 * height * np.sin(angle)))
            cv2.line(frame, center, tip, (255, 255, 255), 3)
            cv2.putText(frame, f"frame {t}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                        cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
    return path
