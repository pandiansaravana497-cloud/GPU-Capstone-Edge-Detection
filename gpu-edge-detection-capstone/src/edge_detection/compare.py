"""Image comparison metrics and visual comparison images."""

import cv2
import numpy as np


def compare_images(a: np.ndarray, b: np.ndarray) -> dict:
    """Compare two uint8 images of the same shape.

    psnr_db is None when the images are identical (infinite PSNR).
    """
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    diff = a.astype(np.float64) - b.astype(np.float64)
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    psnr = None if mse == 0.0 else float(10.0 * np.log10(255.0 * 255.0 / mse))
    return {
        "mae": float(abs_diff.mean()),
        "rmse": float(np.sqrt(mse)),
        "max_abs_diff": int(abs_diff.max()),
        "pct_pixels_equal": float(np.mean(abs_diff == 0) * 100.0),
        "psnr_db": psnr,
        "identical": bool(mse == 0.0),
    }


def _to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def side_by_side(items, label_height=26):
    """Join labelled images horizontally. items: list of (label, image)."""
    h = max(_to_bgr(img).shape[0] for _, img in items)
    tiles = []
    for label, img in items:
        img = _to_bgr(img)
        if img.shape[0] != h:
            scale = h / img.shape[0]
            img = cv2.resize(img, (max(1, round(img.shape[1] * scale)), h))
        bar = np.full((label_height, img.shape[1], 3), 30, dtype=np.uint8)
        cv2.putText(bar, label, (6, label_height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
        tiles.append(np.vstack([bar, img]))
    return np.hstack(tiles)


def difference_heatmap(a: np.ndarray, b: np.ndarray, gain=40.0) -> np.ndarray:
    """Colour-coded absolute difference (blue = equal, red = large). gain amplifies small differences."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    if diff.ndim == 3:
        diff = diff.max(axis=2)
    scaled = np.clip(diff * gain, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
