import unittest

import numpy as np

from tests.helpers import random_image
from edge_detection.backends import get_backend
from edge_detection.benchmark import run_image_benchmark, run_stage_profile, speedups, STAGE_ORDER
from edge_detection.memory import traced_peak_mb
from edge_detection.timing import StageTimer, measure, summarize


class CpuPerformanceTests(unittest.TestCase):
    """Sanity checks of the measuring tools. These are NOT strict speed requirements."""

    def test_summarize_statistics(self):
        s = summarize([1.0, 2.0, 3.0])
        self.assertEqual(s["median_ms"], 2.0)
        self.assertAlmostEqual(s["mean_ms"], 2.0)
        self.assertEqual((s["min_ms"], s["max_ms"]), (1.0, 3.0))

    def test_measure_runs_expected_number_of_calls(self):
        calls = []
        stats = measure(lambda: calls.append(1), repeats=4, warmup=2)
        self.assertEqual(len(calls), 6)
        self.assertEqual(stats["n"], 4)
        self.assertEqual(len(stats["samples_ms"]), 4)

    def test_measure_rejects_zero_repeats(self):
        with self.assertRaises(ValueError):
            measure(lambda: None, repeats=0)

    def test_cpu_backends_finish_a_vga_image_in_reasonable_time(self):
        img = random_image(480, 640)
        for name in ("numpy-cpu", "opencv-cpu"):
            stats = measure(lambda n=name: get_backend(n).process(img), repeats=2, warmup=1)
            self.assertLess(stats["median_ms"], 5000.0, f"{name} unexpectedly slow")
            self.assertGreater(stats["median_ms"], 0.0)

    def test_stage_timer_records_all_stages(self):
        timer = StageTimer()
        res = get_backend("opencv-cpu").process(random_image(), timer=timer)
        names = [n for n, _ in res.stage_timings_ms]
        self.assertEqual(names, STAGE_ORDER)
        self.assertTrue(all(ms >= 0 for _, ms in res.stage_timings_ms))

    def test_image_benchmark_rows_are_complete(self):
        base = random_image(120, 160)
        backends = [get_backend("numpy-cpu"), get_backend("opencv-cpu")]
        rows = run_image_benchmark(base, backends, sizes=[(64, 48), (128, 96)], repeats=2, warmup=1)
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual(r["kind"], "cpu")
            self.assertGreater(r["median_ms"], 0)
            self.assertGreater(r["mpix_per_s"], 0)
            self.assertGreaterEqual(r["traced_peak_mb"], 0)
        sp = speedups(rows)
        self.assertEqual({r["backend"] for r in sp}, {"opencv-cpu"})

    def test_stage_profile_rows(self):
        rows = run_stage_profile(random_image(90, 120), [get_backend("numpy-cpu")], size=(96, 64), repeats=2,
                                 warmup=0)
        self.assertEqual([r["stage"] for r in rows], STAGE_ORDER)

    def test_memory_measurement_sees_a_large_allocation(self):
        _, peak = traced_peak_mb(lambda: np.ones((1000, 1000), dtype=np.float64))
        self.assertGreater(peak, 7.0)   # 8 MB array

    def test_numpy_and_opencv_cpu_outputs_match(self):
        img = random_image(100, 140, seed=12)
        a = get_backend("numpy-cpu").process(img).overlay_u8.astype(int)
        b = get_backend("opencv-cpu").process(img).overlay_u8.astype(int)
        self.assertLessEqual(int(np.abs(a - b).max()), 1)


if __name__ == "__main__":
    unittest.main()
