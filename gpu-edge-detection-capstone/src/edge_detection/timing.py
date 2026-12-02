"""Wall-clock timing helpers (time.perf_counter based)."""

import statistics
import time


def summarize(samples_ms):
    """Statistics for a list of timings in milliseconds."""
    if not samples_ms:
        raise ValueError("no samples")
    return {
        "n": len(samples_ms),
        "mean_ms": statistics.fmean(samples_ms),
        "median_ms": statistics.median(samples_ms),
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
        "std_ms": statistics.pstdev(samples_ms) if len(samples_ms) > 1 else 0.0,
    }


def measure(fn, repeats=7, warmup=2):
    """Call fn() warmup+repeats times; return statistics of the timed calls."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    for _ in range(max(0, warmup)):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    stats = summarize(samples)
    stats["samples_ms"] = samples
    return stats


class NullTimer:
    """Do-nothing stage timer used for normal (non-profiling) runs."""

    def start(self):
        pass

    def lap(self, name):
        pass


class StageTimer:
    """Records how long each pipeline stage takes.

    sync: optional callable that waits until all queued work has finished
    (needed for a GPU, where calls return before the work is done).
    """

    def __init__(self, sync=None):
        self._sync = sync
        self.laps = []
        self._t = None

    def start(self):
        if self._sync:
            self._sync()
        self.laps = []
        self._t = time.perf_counter()

    def lap(self, name):
        if self._sync:
            self._sync()
        now = time.perf_counter()
        self.laps.append((name, (now - self._t) * 1000.0))
        self._t = now
