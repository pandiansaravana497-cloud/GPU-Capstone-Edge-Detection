"""Generates every result file: images, comparisons, benchmarks, graphs.

Only real measurements are written. Backends that cannot run here are skipped
and recorded as skipped (with the reason), never simulated.
"""

import json
from pathlib import Path

import numpy as np

from . import gpu_info
from .backends import available_backends, list_backends
from .benchmark import DEFAULT_SIZES, run_full_benchmark, save_results
from .compare import compare_images, difference_heatmap, side_by_side
from .graphs import make_all_graphs
from .image_io import load_image, save_image
from .params import PipelineParams
from .preprocessing import to_uint8
from .sample_data import make_sample_image, make_sample_video


def ensure_sample_data(root):
    """Create data/sample_image.png and data/sample_video.avi if they do not exist."""
    data = Path(root) / "data"
    data.mkdir(parents=True, exist_ok=True)
    image_path, video_path = data / "sample_image.png", data / "sample_video.avi"
    if not image_path.is_file():
        save_image(image_path, make_sample_image())
    if not video_path.is_file():
        make_sample_video(video_path)
    return image_path, video_path


def _stage_montage(original, result):
    gray = to_uint8(result.stages["gray"])
    sobel = to_uint8(np.clip(result.stages["sobel"], 0.0, 1.0))
    return side_by_side([("1 original", original), ("2 grayscale", gray), ("3 sobel magnitude", sobel),
                         ("4 thick edges", result.edges_u8), ("5 overlay (output)", result.overlay_u8)])


def generate_all(root, repeats=7, warmup=2, quick=False, log=print):
    """Run everything and write into <root>/results. Returns the benchmark results dict."""
    root = Path(root)
    results_dir = root / "results"
    img_dir = results_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    image_path, video_path = ensure_sample_data(root)
    original = load_image(image_path)
    params = PipelineParams()
    backends = available_backends()
    log("Backends that will be measured: " + ", ".join(f"{b.name} [{b.kind.upper()}]" for b in backends))
    for row in list_backends():
        if not row["available"]:
            log(f"Skipped {row['name']} [{row['kind'].upper()}]: {row['reason']}")

    with open(results_dir / "gpu_report.json", "w", encoding="utf-8") as f:
        json.dump(gpu_info.gpu_report(), f, indent=2)

    log("Running every backend on the sample image ...")
    outputs = {}
    for backend in backends:
        res = backend.process(original, params, keep_stages=True)
        outputs[backend.name] = res
        save_image(img_dir / f"{backend.name}_edges.png", res.edges_u8)
        save_image(img_dir / f"{backend.name}_overlay.png", res.overlay_u8)
        save_image(img_dir / f"comparison_{backend.name}.png",
                   side_by_side([("input", original), ("edges", res.edges_u8), ("output overlay", res.overlay_u8)]))
    reference_name = backends[0].name
    save_image(img_dir / "pipeline_montage.png", _stage_montage(original, outputs[reference_name]))

    log("Comparing backend outputs ...")
    agreement = []
    for name, res in outputs.items():
        if name == reference_name:
            continue
        agreement.append({
            "reference": reference_name, "backend": name,
            "overlay": compare_images(outputs[reference_name].overlay_u8, res.overlay_u8),
            "edges": compare_images(outputs[reference_name].edges_u8, res.edges_u8),
        })
        save_image(img_dir / f"difference_{reference_name}_vs_{name}.png",
                   difference_heatmap(outputs[reference_name].overlay_u8, res.overlay_u8))
    with open(results_dir / "backend_agreement.json", "w", encoding="utf-8") as f:
        json.dump(agreement, f, indent=2)

    sizes = DEFAULT_SIZES[:3] if quick else DEFAULT_SIZES
    if quick:
        repeats, warmup = min(repeats, 3), 1
    log(f"Benchmarking ({repeats} timed runs per case, {warmup} warm-up) ...")
    results = run_full_benchmark(original, backends, video_path, results_dir, repeats=repeats, warmup=warmup,
                                 sizes=sizes, video_frames=None)
    results["quick_mode"] = bool(quick)
    save_results(results, results_dir)

    log("Drawing graphs ...")
    graphs = make_all_graphs(results, results_dir / "graphs")
    for g in graphs:
        log("  wrote " + str(Path(g).relative_to(root)))
    return results
