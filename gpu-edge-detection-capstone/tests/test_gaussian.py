import unittest

import numpy as np

from tests.helpers import random_image
from edge_detection.backend_numpy import gaussian_blur
from edge_detection.kernels import gaussian_kernel_1d
import cv2


class GaussianTests(unittest.TestCase):
    def test_kernel_sums_to_one_and_is_symmetric(self):
        for ksize, sigma in ((3, 0.8), (5, 1.0), (7, 2.0)):
            k = gaussian_kernel_1d(ksize, sigma)
            self.assertAlmostEqual(float(k.sum()), 1.0, places=6)
            self.assertTrue(np.allclose(k, k[::-1]))
            self.assertEqual(int(np.argmax(k)), ksize // 2)

    def test_invalid_kernel_arguments(self):
        for ksize, sigma in ((4, 1.0), (1, 1.0), (5, 0.0)):
            with self.assertRaises(ValueError):
                gaussian_kernel_1d(ksize, sigma)

    def test_constant_image_is_unchanged(self):
        img = np.full((20, 20), 0.37, dtype=np.float32)
        self.assertTrue(np.allclose(gaussian_blur(img, 5, 1.0), 0.37, atol=1e-6))

    def test_impulse_response_equals_kernel_outer_product(self):
        img = np.zeros((15, 15), dtype=np.float32)
        img[7, 7] = 1.0
        out = gaussian_blur(img, 5, 1.0)
        k = gaussian_kernel_1d(5, 1.0)
        expected = np.outer(k, k)
        self.assertTrue(np.allclose(out[5:10, 5:10], expected, atol=1e-6))

    def test_blur_reduces_noise_variance(self):
        rng = np.random.default_rng(1)
        noise = rng.random((64, 64)).astype(np.float32)
        self.assertLess(float(gaussian_blur(noise, 5, 1.5).var()), float(noise.var()))

    def test_mean_is_preserved_in_flat_regions(self):
        rng = np.random.default_rng(2)
        img = rng.random((40, 40)).astype(np.float32)
        self.assertAlmostEqual(float(gaussian_blur(img, 5, 1.0).mean()), float(img.mean()), places=2)

    def test_matches_opencv(self):
        rng = np.random.default_rng(4)
        img = rng.random((40, 50)).astype(np.float32)
        ours = gaussian_blur(img, 5, 1.0)
        theirs = cv2.GaussianBlur(img, (5, 5), sigmaX=1.0, sigmaY=1.0, borderType=cv2.BORDER_REPLICATE)
        self.assertLess(float(np.abs(ours - theirs).max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
