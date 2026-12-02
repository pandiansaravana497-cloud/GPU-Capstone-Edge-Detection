"""Real, measured benchmarks. Nothing in this file produces made-up numbers.

Only backends that report themselves as available are measured. Backends that
cannot run (for example the GPU backend on a machine without an OpenCL GPU) are
listed under "skipped" together with the reason.
"""

import csv
import datetime
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

from . import gpu_info
from .backends import list_backends
from .memory import process_peak_mb, traced_peak_mb
from .params import PipelineParams
from .preprocessing import resize_to
from .timing import StageTimer, measure
from .video import process_video

DEFAULT_SIZES = [(320, 240), (640, 480), (1280, 720), (1920, 1080)]
STAGE_ORDER = ["convert_to_float", "grayscale", "gaussian", "sobel", "thicken", "overlay", "convert_to_uint8"]
BASELINE = "numpy-cpu"


def collect_system_info():
    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count_logical": __import__("os").cpu_count(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "gpu_report": gpu_info.gpu_report(),
    }


def run_image_benchmark(base_image, backends, sizes=None, repeats=7, warmup=2, params=None):
    """Time process() for every backend at every resolution. Returns a list of result rows."""
    params = params or PipelineParams()
    rows = []
    for (w, h) in (sizes or DEFAULT_SIZES):
        img = np.ascontiguousarray(resize_to(base_image, w, h))
        for backend in backends:
            stats = measure(lambda b=backend: b.process(img, params), repeats=repeats, warmup=warmup)
            _, peak_mb = traced_peak_mb(lambda b=backend: b.process(img, params))
            megapixels = w * h / 1e6
            rows.append({
                "backend": backend.name, "kind": backend.kind, "width": w, "height": h,
                "megapixels": megapixels, "repeats": repeats,
                "median_ms": stats["median_ms"], "mean_ms": stats["mean_ms"], "min_ms": stats["min_ms"],
                "max_ms": stats["max_ms"], "std_ms": stats["std_ms"],
                "mpix_per_s": megapixels / (stats["median_ms"] / 1000.0),
                "traced_peak_mb": peak_mb,
            })
    return rows


def run_stage_profile(base_image, backends, size=(1280, 720), repeats=5, warmup=1, params=None):
    """Median time of each pipeline stage per backend."""
    params = params or PipelineParams()
    w, h = size
    img = np.ascontiguousarray(resize_to(base_image, w, h))
    rows = []
    for backend in backends:
        for _ in range(warmup):
            backend.process(img, params)
        runs = []
        for _ in range(repeats):
            timer = StageTimer()
            backend.process(img, params, timer=timer)
            runs.append(dict(timer.laps))
        for stage in STAGE_ORDER:
            vals = sorted(r[stage] for r in runs if stage in r)
            if vals:
                rows.append({"backend": backend.name, "kind": backend.kind, "width": w, "height": h,
                             "stage": stage, "median_ms": vals[len(vals) // 2]})
    return rows


def run_video_benchmark(video_path, backends, out_dir, params=None, max_frames=None):
    """Process a whole video with each backend and record per-frame timings."""
    params = params or PipelineParams()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for backend in backends:
        process_video(video_path, out_dir / "warmup.avi", backend, params, max_frames=3, write_output=False)
        rows.append(process_video(video_path, out_dir / f"video_{backend.name}.avi", backend, params,
                                  max_frames=max_frames))
    return rows


def skipped_backends():
    return [{"name": r["name"], "kind": r["kind"], "reason": r["reason"]}
            for r in list_backends() if not r["available"]]


def speedups(rows, baseline=BASELINE):
    """Speed-up of each backend relative to the baseline at each resolution."""
    base = {(r["width"], r["height"]): r["median_ms"] for r in rows if r["backend"] == baseline}
    out = []
    for r in rows:
        key = (r["width"], r["height"])
        if key in base and r["backend"] != baseline:
            out.append({"backend": r["backend"], "kind": r["kind"], "width": r["width"], "height": r["height"],
                        "speedup": base[key] / r["median_ms"]})
    return out


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_results(results, out_dir):
    """Write JSON + CSV files for all measurements."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    _write_csv(out_dir / "benchmark_image.csv", results.get("image", []))
    _write_csv(out_dir / "benchmark_stages.csv", results.get("stages", []))
    _write_csv(out_dir / "benchmark_video.csv", results.get("video", []))


def run_full_benchmark(base_image, backends, video_path, out_dir, repeats=7, warmup=2, sizes=None,
                       video_frames=None):
    results = {
        "system": collect_system_info(),
        "settings": {"repeats": repeats, "warmup": warmup, "sizes": sizes or DEFAULT_SIZES,
                     "video_max_frames": video_frames},
        "skipped_backends": skipped_backends(),
        "image": run_image_benchmark(base_image, backends, sizes, repeats, warmup),
        "stages": run_stage_profile(base_image, backends),
        "video": run_video_benchmark(video_path, backends, Path(out_dir) / "videos", max_frames=video_frames),
    }
    results["speedups_vs_numpy"] = speedups(results["image"])
    results["process_peak_mb_at_end"] = process_peak_mb()
    return results


# ---------------------------------------------------------------- markdown tables
def _fmt(x, digits=2):
    return "n/a" if x is None else f"{x:.{digits}f}"


def image_table_md(rows):
    lines = ["| Resolution | Backend | Type | Median (ms) | Mean (ms) | Min (ms) | Std (ms) | Mpixel/s | Peak traced memory (MB) |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: (r["width"] * r["height"], r["backend"])):
        lines.append(f"| {r['width']}x{r['height']} | {r['backend']} | {r['kind'].upper()} | {_fmt(r['median_ms'])} | "
                     f"{_fmt(r['mean_ms'])} | {_fmt(r['min_ms'])} | {_fmt(r['std_ms'])} | {_fmt(r['mpix_per_s'], 1)} | "
                     f"{_fmt(r['traced_peak_mb'], 1)} |")
    return "\n".join(lines)


def speedup_table_md(rows, baseline=BASELINE):
    sp = speedups(rows, baseline)
    if not sp:
        return f"_No speed-up table: baseline backend '{baseline}' or a second backend was not measured._"
    lines = [f"| Resolution | Backend | Type | Speed-up vs {baseline} |", "|---|---|---|---:|"]
    for r in sorted(sp, key=lambda r: (r["width"] * r["height"], r["backend"])):
        lines.append(f"| {r['width']}x{r['height']} | {r['backend']} | {r['kind'].upper()} | {r['speedup']:.2f}x |")
    return "\n".join(lines)


def stage_table_md(rows):
    if not rows:
        return "_No stage profile available._"
    backends = sorted({r["backend"] for r in rows})
    lookup = {(r["backend"], r["stage"]): r["median_ms"] for r in rows}
    header = "| Stage | " + " | ".join(f"{b} (ms)" for b in backends) + " |"
    lines = [header, "|---|" + "---:|" * len(backends)]
    for stage in STAGE_ORDER:
        lines.append(f"| {stage} | " + " | ".join(_fmt(lookup.get((b, stage))) for b in backends) + " |")
    return "\n".join(lines)


def video_table_md(rows):
    if not rows:
        return "_No video benchmark available._"
    lines = ["| Backend | Type | Frames | Size | Read (ms/frame) | Compute (ms/frame) | Write (ms/frame) | Total incl. I/O (ms/frame) | FPS incl. I/O | FPS compute only |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['backend']} | {r['kind'].upper()} | {r['frames']} | {r['width']}x{r['height']} | "
                     f"{_fmt(r['read_ms_per_frame'])} | {_fmt(r['compute_ms_per_frame'])} | {_fmt(r['write_ms_per_frame'])} | "
                     f"{_fmt(r['incl_io_ms_per_frame'])} | {_fmt(r['fps_incl_io'], 1)} | {_fmt(r['fps_compute_only'], 1)} |")
    return "\n".join(lines)


def skipped_table_md(skipped):
    if not skipped:
        return "_All backends were available and measured._"
    lines = ["| Backend | Type | Why it was NOT measured |", "|---|---|---|"]
    for s in skipped:
        lines.append(f"| {s['name']} | {s['kind'].upper()} | {s['reason']} |")
    return "\n".join(lines)
