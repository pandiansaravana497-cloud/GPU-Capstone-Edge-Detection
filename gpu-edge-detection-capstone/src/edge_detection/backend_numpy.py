"""Pure NumPy CPU implementation, written from scratch for learning.

Every operation (grayscale, Gaussian blur, Sobel, edge thickening, overlay) is
implemented here by hand with shifted-array sums. No OpenCV filter is used.
This code runs on the CPU only.
"""

import numpy as np

from .backend_base import Backend, PipelineResult
from .kernels import GRAY_WEIGHTS_BGR, SOBEL_X, SOBEL_Y, gaussian_kernel_1d
from .preprocessing import to_float32, to_uint8


def grayscale(img_f32: np.ndarray) -> np.ndarray:
    """(H, W, 3) BGR float32 -> (H, W) float32 luma."""
    wb, wg, wr = (np.float32(w) for w in GRAY_WEIGHTS_BGR)
    return (img_f32[..., 0] * wb + img_f32[..., 1] * wg + img_f32[..., 2] * wr).astype(np.float32)


def correlate2d(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D correlation with replicated borders, same output size as the input.

    Works by adding one shifted copy of the image per kernel tap, which is
    fast in NumPy because every addition is a vectorised array operation.
    """
    kernel = np.asarray(kernel, dtype=np.float32)
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    h, w = a.shape
    padded = np.pad(a, ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros((h, w), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            c = kernel[i, j]
            if c != 0.0:
                out += c * padded[i:i + h, j:j + w]
    return out


def gaussian_blur(gray: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    """Separable Gaussian filter (row pass then column pass)."""
    k = gaussian_kernel_1d(ksize, sigma)
    tmp = correlate2d(gray, k.reshape(1, -1))
    return correlate2d(tmp, k.reshape(-1, 1))


def sobel_gradients(gray: np.ndarray):
    """Return (gx, gy): horizontal and vertical Sobel responses."""
    return correlate2d(gray, SOBEL_X), correlate2d(gray, SOBEL_Y)


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    gx, gy = sobel_gradients(gray)
    return np.sqrt(gx * gx + gy * gy).astype(np.float32)


def box_blur3(a: np.ndarray) -> np.ndarray:
    k = np.full((1, 3), 1.0 / 3.0, dtype=np.float32)
    return correlate2d(correlate2d(a, k), k.reshape(3, 1))


def thicken(edges: np.ndarray, thickness: int, boost: float) -> np.ndarray:
    """Repeat: smooth, multiply by boost, clamp at 1. Spreads and thickens edges."""
    e = edges
    for _ in range(thickness):
        e = np.minimum(box_blur3(e) * np.float32(boost), np.float32(1.0))
    return e


def overlay(img_f32: np.ndarray, edges: np.ndarray, color_bgr) -> np.ndarray:
    """Blend a solid colour into the image where edges are strong."""
    color = (np.asarray(color_bgr, dtype=np.float32) / np.float32(255.0)).reshape(1, 1, 3)
    e3 = edges[..., np.newaxis]
    return img_f32 * (np.float32(1.0) - e3) + color * e3


class NumpyCpuBackend(Backend):
    name = "numpy-cpu"
    kind = "cpu"
    description = "Hand-written NumPy implementation (CPU only)."

    def _process(self, img_u8, params, keep_stages, timer):
        timer.start()
        img_f = to_float32(img_u8)
        timer.lap("convert_to_float")
        gray = grayscale(img_f)
        timer.lap("grayscale")
        blurred = gaussian_blur(gray, params.gaussian_ksize, params.gaussian_sigma)
        timer.lap("gaussian")
        mag = sobel_magnitude(blurred)
        edges = np.clip(mag * np.float32(params.edge_gain), 0.0, 1.0).astype(np.float32)
        timer.lap("sobel")
        edges = thicken(edges, params.thickness, params.boost)
        timer.lap("thicken")
        out = overlay(img_f, edges, params.overlay_color_bgr)
        timer.lap("overlay")
        overlay_u8 = to_uint8(out)
        edges_u8 = to_uint8(edges)
        timer.lap("convert_to_uint8")
        stages = {"gray": gray, "blurred": blurred, "sobel": mag, "edges": edges} if keep_stages else None
        return PipelineResult(self.name, self.kind, edges_u8, overlay_u8, stages,
                              list(getattr(timer, "laps", [])))
