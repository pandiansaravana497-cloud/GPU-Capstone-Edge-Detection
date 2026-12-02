"""Generate all results (images, benchmarks, graphs) and then the report.

    python scripts/generate_results.py            full run
    python scripts/generate_results.py --quick    fewer repeats, smaller sizes
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from edge_detection.results_runner import generate_all  # noqa: E402
import make_report  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    generate_all(ROOT, repeats=args.repeats, warmup=args.warmup, quick=args.quick)
    out = make_report.build_report(ROOT)
    print(f"Report written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
