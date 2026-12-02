"""Frame-by-frame video processing with per-stage timing (read / compute / write)."""

import time
from pathlib import Path

import cv2

from .backend_base import BackendUnavailable
from .params import PipelineParams
from .preprocessing import validate_bgr_uint8


def _fourcc_for(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".avi":
        return cv2.VideoWriter_fourcc(*"MJPG")
    if suffix == ".mp4":
        return cv2.VideoWriter_fourcc(*"mp4v")
    raise ValueError("Output video must end in .avi or .mp4")


def process_video(input_path, output_path, backend, params=None, max_frames=None, write_output=True):
    """Run the edge-detection pipeline on every frame of a video.

    Returns a dictionary with frame counts and timings. 'compute' time is the
    pipeline call only (for a GPU backend it includes host<->device transfers).
    Use ASCII-only file paths: OpenCV's video I/O can fail on non-ASCII Windows paths.
    """
    ok, reason = backend.availability()
    if not ok:
        raise BackendUnavailable(f"Backend '{backend.name}' is not available: {reason}")
    params = (params or PipelineParams()).validate()
    input_path, output_path = Path(input_path), Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Video file not found: {input_path}")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be >= 1")

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open the video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 25.0
    writer = None
    n = 0
    t_read = t_compute = t_write = 0.0
    width = height = 0
    wall_start = time.perf_counter()
    try:
        while max_frames is None or n < max_frames:
            t0 = time.perf_counter()
            got, frame = cap.read()
            t1 = time.perf_counter()
            if not got:
                break
            validate_bgr_uint8(frame)
            result = backend.process(frame, params)
            t2 = time.perf_counter()
            if write_output:
                if writer is None:
                    height, width = result.overlay_u8.shape[:2]
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(output_path), _fourcc_for(output_path), float(fps),
                                             (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open video writer for {output_path}")
                writer.write(result.overlay_u8)
            t3 = time.perf_counter()
            t_read += t1 - t0
            t_compute += t2 - t1
            t_write += t3 - t2
            n += 1
            if n == 1 and not width:
                height, width = result.overlay_u8.shape[:2]
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    wall = time.perf_counter() - wall_start
    if n == 0:
        raise ValueError(f"No frames could be read from {input_path}")
    return {
        "backend": backend.name,
        "kind": backend.kind,
        "frames": n,
        "width": int(width),
        "height": int(height),
        "source_fps": float(fps),
        "total_s": wall,
        "read_ms_per_frame": t_read / n * 1000.0,
        "compute_ms_per_frame": t_compute / n * 1000.0,
        "write_ms_per_frame": t_write / n * 1000.0,
        "incl_io_ms_per_frame": wall / n * 1000.0,
        "fps_incl_io": n / wall,
        "fps_compute_only": n / t_compute if t_compute > 0 else float("nan"),
        "output": str(output_path) if write_output else None,
    }
