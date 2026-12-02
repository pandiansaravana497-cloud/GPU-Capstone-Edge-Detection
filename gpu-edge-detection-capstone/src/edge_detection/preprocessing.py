"""Image pre-processing helpers (validation, resizing, type conversion)."""

import cv2
import numpy as np


def validate_bgr_uint8(img) -> np.ndarray:
    """Check that img is a non-empty (H, W, 3) uint8 array and return it."""
    if not isinstance(img, np.ndarray):
        raise TypeError("image must be a numpy array")
    if img.dtype != np.uint8:
        raise ValueError(f"image dtype must be uint8, got {img.dtype}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {img.shape}")
    if img.shape[0] < 3 or img.shape[1] < 3:
        raise ValueError("image must be at least 3x3 pixels")
    return img


def resize_to(img: np.ndarray, width: int, height: int) -> np.ndarray:
    if width < 3 or height < 3:
        raise ValueError("target size must be at least 3x3")
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if (width * height) < (w * h) else cv2.INTER_LINEAR
    return cv2.resize(img, (int(width), int(height)), interpolation=interp)


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    """Shrink the image so its longest side is at most max_side (never upscales)."""
    if max_side < 3:
        raise ValueError("max_side must be >= 3")
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    return resize_to(img, max(3, round(w * scale)), max(3, round(h * scale)))


def to_float32(img_u8: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] -> float32 [0, 1]."""
    return img_u8.astype(np.float32) * np.float32(1.0 / 255.0)


def to_uint8(img_f32: np.ndarray) -> np.ndarray:
    """float32 [0, 1] -> uint8 [0, 255] with rounding and clipping."""
    return np.clip(img_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8)


def preprocess(img: np.ndarray, max_side: int = None) -> np.ndarray:
    """Validate, optionally downscale, and make the array contiguous."""
    validate_bgr_uint8(img)
    if max_side is not None:
        img = resize_max_side(img, max_side)
    return np.ascontiguousarray(img)
