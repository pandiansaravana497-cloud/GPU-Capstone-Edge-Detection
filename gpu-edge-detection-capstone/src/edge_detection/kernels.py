"""Small constant kernels and the Gaussian kernel generator."""

import numpy as np

# ITU-R BT.601 luma weights, in OpenCV's B, G, R channel order.
GRAY_WEIGHTS_BGR = (0.114, 0.587, 0.299)

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float32)

SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float32)


def gaussian_kernel_1d(ksize: int, sigma: float) -> np.ndarray:
    """Normalised 1-D Gaussian kernel (sums to 1)."""
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError("ksize must be an odd integer >= 3")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    x = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
    w = np.exp(-(x * x) / (2.0 * sigma * sigma))
    w /= w.sum()
    return w.astype(np.float32)
