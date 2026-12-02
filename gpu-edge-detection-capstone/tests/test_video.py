import tempfile
import unittest
from pathlib import Path

import cv2

from edge_detection.backend_base import BackendUnavailable
from edge_detection.backends import get_backend
from edge_detection.sample_data import make_sample_video
from edge_detection.video import process_video


class VideoProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.video = make_sample_video(cls.dir / "in.avi", width=160, height=120, frames=8, fps=10)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _count_frames(self, path):
        cap = cv2.VideoCapture(str(path))
        n = 0
        size = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            size = frame.shape[:2]
            n += 1
        cap.release()
        return n, size

    def test_sample_video_was_created(self):
        self.assertEqual(self._count_frames(self.video)[0], 8)

    def test_process_every_frame_with_each_cpu_backend(self):
        for name in ("numpy-cpu", "opencv-cpu"):
            out = self.dir / f"out_{name}.avi"
            stats = process_video(self.video, out, get_backend(name))
            self.assertEqual(stats["frames"], 8)
            self.assertEqual((stats["width"], stats["height"]), (160, 120))
            self.assertEqual(stats["kind"], "cpu")
            n, size = self._count_frames(out)
            self.assertEqual(n, 8)
            self.assertEqual(size, (120, 160))

    def test_timings_are_positive_and_consistent(self):
        stats = process_video(self.video, self.dir / "t.avi", get_backend("opencv-cpu"))
        self.assertGreater(stats["compute_ms_per_frame"], 0)
        self.assertGreaterEqual(stats["incl_io_ms_per_frame"], stats["compute_ms_per_frame"])
        self.assertGreater(stats["fps_incl_io"], 0)

    def test_max_frames_limits_work(self):
        stats = process_video(self.video, self.dir / "m.avi", get_backend("opencv-cpu"), max_frames=3)
        self.assertEqual(stats["frames"], 3)

    def test_no_output_mode_writes_nothing(self):
        out = self.dir / "none.avi"
        process_video(self.video, out, get_backend("opencv-cpu"), write_output=False)
        self.assertFalse(out.exists())

    def test_missing_input_raises(self):
        with self.assertRaises(FileNotFoundError):
            process_video(self.dir / "nope.avi", self.dir / "x.avi", get_backend("opencv-cpu"))

    def test_not_a_video_raises(self):
        bad = self.dir / "bad.avi"
        bad.write_bytes(b"not a video")
        with self.assertRaises(ValueError):
            process_video(bad, self.dir / "x.avi", get_backend("opencv-cpu"))

    def test_unsupported_output_extension_raises(self):
        with self.assertRaises(ValueError):
            process_video(self.video, self.dir / "x.mkv", get_backend("opencv-cpu"))

    def test_invalid_max_frames_raises(self):
        with self.assertRaises(ValueError):
            process_video(self.video, self.dir / "x.avi", get_backend("opencv-cpu"), max_frames=0)

    def test_unavailable_backend_is_refused(self):
        from unittest import mock
        gpu = get_backend("gpu")
        with mock.patch("edge_detection.gpu_info.opencl_status",
                        return_value={"is_gpu": False, "reason": "mocked: no GPU", "device_name": None}):
            with self.assertRaises(BackendUnavailable):
                process_video(self.video, self.dir / "g.avi", gpu)


if __name__ == "__main__":
    unittest.main()
