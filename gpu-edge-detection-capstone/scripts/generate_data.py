"""Create data/sample_image.png and data/sample_video.avi (same as: python -m edge_detection make-data)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edge_detection.results_runner import ensure_sample_data  # noqa: E402

if __name__ == "__main__":
    image_path, video_path = ensure_sample_data(ROOT)
    print(f"Sample image: {image_path}")
    print(f"Sample video: {video_path}")
