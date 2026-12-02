"""Reading and writing images.

cv2.imread / cv2.imwrite fail on Windows when the path contains non-ASCII
characters, so we read/write the raw bytes ourselves and let OpenCV only
encode/decode them.
"""

from pathlib import Path

import cv2
import numpy as np


def load_image(path) -> np.ndarray:
    """Load an image as a BGR uint8 array of shape (H, W, 3).

    Grayscale images are expanded to 3 channels, alpha channels are dropped.
    Raises FileNotFoundError if the file is missing and ValueError if it is not a valid image.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")
    data = np.fromfile(str(p), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Image file is empty: {p}")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"File is not a valid or supported image: {p}")
    return img


def save_image(path, img: np.ndarray) -> Path:
    """Save an image (format chosen from the file extension, PNG if none)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".png"
    if not p.suffix:
        p = p.with_suffix(ext)
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"Could not encode image as {ext}")
    buf.tofile(str(p))
    return p


def image_info(img: np.ndarray) -> dict:
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    return {"width": int(w), "height": int(h), "channels": int(channels),
            "dtype": str(img.dtype), "megapixels": round(w * h / 1e6, 4)}
