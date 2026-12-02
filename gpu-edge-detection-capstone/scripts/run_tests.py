"""Runs all tests, prints the output, and saves results/test_results.txt + results/test_summary.json."""

import datetime
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def main():
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_*.py", top_level_dir=str(ROOT))
    with open(results_dir / "test_results.txt", "w", encoding="utf-8") as f:
        runner = unittest.TextTestRunner(stream=Tee(sys.stdout, f), verbosity=2)
        result = runner.run(suite)
    summary = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": [{"test": str(t), "reason": r} for t, r in result.skipped],
        "passed": result.wasSuccessful(),
    }
    with open(results_dir / "test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary: {summary['tests_run']} run, {summary['failures']} failures, {summary['errors']} errors, "
          f"{len(summary['skipped'])} skipped -> {'PASSED' if summary['passed'] else 'FAILED'}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
