import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.helpers import random_image
from edge_detection.image_io import image_info, load_image, save_image


class ImageLoadingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_png_round_trip_is_lossless(self):
        img = random_image()
        path = save_image(self.dir / "a.png", img)
        back = load_image(path)
        self.assertEqual(back.shape, img.shape)
        self.assertTrue(np.array_equal(back, img))

    def test_loaded_image_is_bgr_uint8(self):
        path = save_image(self.dir / "b.png", random_image())
        img = load_image(path)
        self.assertEqual(img.dtype, np.uint8)
        self.assertEqual(img.ndim, 3)
        self.assertEqual(img.shape[2], 3)

    def test_grayscale_file_becomes_three_channels(self):
        import cv2
        gray = (np.arange(40 * 40).reshape(40, 40) % 256).astype(np.uint8)
        ok, buf = cv2.imencode(".png", gray)
        self.assertTrue(ok)
        path = self.dir / "gray.png"
        buf.tofile(str(path))
        img = load_image(path)
        self.assertEqual(img.shape, (40, 40, 3))

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_image(self.dir / "does_not_exist.png")

    def test_empty_file_raises(self):
        path = self.dir / "empty.png"
        path.write_bytes(b"")
        with self.assertRaises(ValueError):
            load_image(path)

    def test_corrupt_file_raises(self):
        path = self.dir / "corrupt.png"
        path.write_bytes(b"this is not an image at all")
        with self.assertRaises(ValueError):
            load_image(path)

    def test_non_ascii_path_works(self):
        folder = self.dir / "bilder_\u00fc\u00e4"
        path = save_image(folder / "bild_\u00e9.png", random_image())
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(load_image(path).shape[2], 3)

    def test_image_info(self):
        info = image_info(random_image(10, 20))
        self.assertEqual((info["width"], info["height"], info["channels"]), (20, 10, 3))

    def test_sample_image_in_data_folder_loads(self):
        sample = Path(__file__).resolve().parents[1] / "data" / "sample_image.png"
        if not sample.is_file():
            self.skipTest("data/sample_image.png not created yet (run scripts\\setup.ps1)")
        self.assertEqual(load_image(sample).shape[2], 3)


if __name__ == "__main__":
    unittest.main()
