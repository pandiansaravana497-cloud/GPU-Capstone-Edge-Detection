import unittest

import numpy as np
import cv2

from tests.helpers import random_image, step_edge_image
from edge_detection.backend_numpy import sobel_gradients, sobel_magnitude
from edge_detection.backends import get_backend
from edge_detection.backend_opencv import OpenCvOpenClBackend


class SobelTests(unittest.TestCase):
    def test_constant_image_has_no_edges(self):
        flat = np.full((20, 20), 0.5, dtype=np.float32)
        self.assertEqual(float(sobel_magnitude(flat).max()), 0.0)

    def test_vertical_step_gives_horizontal_gradient_only(self):
        gray = np.zeros((20, 20), dtype=np.float32)
        gray[:, 10:] = 1.0
        gx, gy = sobel_gradients(gray)
        self.assertAlmostEqual(float(gx[10, 9]), 4.0, places=5)   # (1+2+1) * step of 1
        self.assertAlmostEqual(float(gx[10, 10]), 4.0, places=5)
        self.assertEqual(float(np.abs(gy).max()), 0.0)
        self.assertEqual(float(gx[10, 2]), 0.0)                    # far from the edge

    def test_horizontal_step_gives_vertical_gradient_only(self):
        gray = np.zeros((20, 20), dtype=np.float32)
        gray[10:, :] = 1.0
        gx, gy = sobel_gradients(gray)
        self.assertAlmostEqual(float(gy[9, 10]), 4.0, places=5)
        self.assertEqual(float(np.abs(gx).max()), 0.0)

    def test_magnitude_peaks_at_the_edge(self):
        gray = np.zeros((20, 20), dtype=np.float32)
        gray[:, 10:] = 1.0
        mag = sobel_magnitude(gray)
        self.assertIn(int(np.argmax(mag[10])), (9, 10))

    def test_magnitude_is_never_negative(self):
        rng = np.random.default_rng(5)
        self.assertGreaterEqual(float(sobel_magnitude(rng.random((30, 30)).astype(np.float32)).min()), 0.0)

    def test_matches_opencv_sobel(self):
        rng = np.random.default_rng(6)
        img = rng.random((40, 50)).astype(np.float32)
        gx, gy = sobel_gradients(img)
        cx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
        cy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
        self.assertLess(float(np.abs(gx - cx).max()), 1e-4)
        self.assertLess(float(np.abs(gy - cy).max()), 1e-4)

    def test_full_pipeline_finds_the_step_edge(self):
        img = step_edge_image(40, 60)
        res = get_backend("numpy-cpu").process(img)
        col = res.edges_u8[20]
        self.assertGreater(int(col[28:32].max()), 200)   # bright at the edge
        self.assertEqual(int(col[2]), 0)                  # dark in the flat area
        self.assertEqual(int(col[-3]), 0)

    def test_all_cpu_backends_agree_within_one_level(self):
        img = random_image(60, 80, seed=9)
        a = get_backend("numpy-cpu").process(img)
        b = get_backend("opencv-cpu").process(img)
        c = OpenCvOpenClBackend(require_gpu=False).process(img)   # UMat code path (CPU if no OpenCL)
        for x, y in ((a, b), (b, c), (a, c)):
            self.assertLessEqual(int(np.abs(x.edges_u8.astype(int) - y.edges_u8).max()), 1)
            self.assertLessEqual(int(np.abs(x.overlay_u8.astype(int) - y.overlay_u8).max()), 1)


if __name__ == "__main__":
    unittest.main()
