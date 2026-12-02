import unittest

import numpy as np

from tests.helpers import random_image
from edge_detection.backend_numpy import grayscale
from edge_detection.preprocessing import to_float32
import cv2


class GrayscaleTests(unittest.TestCase):
    def _pixel(self, b, g, r):
        return to_float32(np.array([[[b, g, r]] * 3] * 3, dtype=np.uint8))

    def test_pure_colours_use_bt601_weights(self):
        self.assertAlmostEqual(float(grayscale(self._pixel(255, 0, 0))[1, 1]), 0.114, places=5)  # blue
        self.assertAlmostEqual(float(grayscale(self._pixel(0, 255, 0))[1, 1]), 0.587, places=5)  # green
        self.assertAlmostEqual(float(grayscale(self._pixel(0, 0, 255))[1, 1]), 0.299, places=5)  # red

    def test_white_is_one_and_black_is_zero(self):
        self.assertAlmostEqual(float(grayscale(self._pixel(255, 255, 255))[1, 1]), 1.0, places=5)
        self.assertAlmostEqual(float(grayscale(self._pixel(0, 0, 0))[1, 1]), 0.0, places=6)

    def test_output_shape_and_dtype(self):
        g = grayscale(to_float32(random_image(10, 12)))
        self.assertEqual(g.shape, (10, 12))
        self.assertEqual(g.dtype, np.float32)

    def test_grey_input_stays_unchanged(self):
        v = np.full((5, 5, 3), 100, dtype=np.uint8)
        self.assertTrue(np.allclose(grayscale(to_float32(v)), 100 / 255.0, atol=1e-6))

    def test_matches_opencv(self):
        f = to_float32(random_image(30, 40, seed=3))
        ours = grayscale(f)
        theirs = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        self.assertLess(float(np.abs(ours - theirs).max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
