import unittest

import numpy as np

from tests.helpers import random_image
from edge_detection.params import PipelineParams
from edge_detection.preprocessing import (preprocess, resize_max_side, resize_to, to_float32, to_uint8,
                                          validate_bgr_uint8)


class PreprocessingTests(unittest.TestCase):
    def test_validate_accepts_good_image(self):
        validate_bgr_uint8(random_image())

    def test_validate_rejects_wrong_dtype(self):
        with self.assertRaises(ValueError):
            validate_bgr_uint8(random_image().astype(np.float32))

    def test_validate_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            validate_bgr_uint8(np.zeros((10, 10), dtype=np.uint8))

    def test_validate_rejects_non_array(self):
        with self.assertRaises(TypeError):
            validate_bgr_uint8([[1, 2, 3]])

    def test_validate_rejects_tiny_image(self):
        with self.assertRaises(ValueError):
            validate_bgr_uint8(np.zeros((2, 2, 3), dtype=np.uint8))

    def test_to_float32_range_and_type(self):
        f = to_float32(np.array([[[0, 128, 255]]], dtype=np.uint8))
        self.assertEqual(f.dtype, np.float32)
        self.assertAlmostEqual(float(f[0, 0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(f[0, 0, 2]), 1.0, places=6)

    def test_uint8_float_round_trip(self):
        img = random_image()
        self.assertTrue(np.array_equal(to_uint8(to_float32(img)), img))

    def test_to_uint8_clips(self):
        out = to_uint8(np.array([-0.5, 0.5, 1.5], dtype=np.float32))
        self.assertEqual(list(out), [0, 128, 255])

    def test_resize_max_side_shrinks(self):
        out = resize_max_side(random_image(200, 400), 100)
        self.assertEqual(out.shape[:2], (50, 100))

    def test_resize_max_side_never_upscales(self):
        img = random_image(20, 30)
        self.assertEqual(resize_max_side(img, 500).shape, img.shape)

    def test_resize_to_exact_size(self):
        self.assertEqual(resize_to(random_image(), 100, 80).shape[:2], (80, 100))

    def test_preprocess_returns_contiguous(self):
        img = random_image()[:, ::-1, :]
        self.assertTrue(preprocess(img).flags["C_CONTIGUOUS"])

    def test_parameter_validation(self):
        PipelineParams().validate()
        for bad in (PipelineParams(gaussian_ksize=4), PipelineParams(gaussian_ksize=1),
                    PipelineParams(gaussian_sigma=0), PipelineParams(thickness=-1),
                    PipelineParams(boost=0), PipelineParams(edge_gain=-1),
                    PipelineParams(overlay_color_bgr=(0, 0, 300))):
            with self.assertRaises(ValueError):
                bad.validate()


if __name__ == "__main__":
    unittest.main()
