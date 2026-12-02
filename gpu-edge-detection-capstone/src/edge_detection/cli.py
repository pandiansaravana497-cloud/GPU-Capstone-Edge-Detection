"""Command line interface:  python -m edge_detection <command> ...

All console output is plain ASCII so it works in any Windows console.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, gpu_info
from .backend_base import BackendUnavailable
from .backends import ALL_BACKEND_NAMES, get_backend, list_backends
from .image_io import image_info, load_image, save_image
from .params import PipelineParams
from .preprocessing import preprocess
from .results_runner import ensure_sample_data, generate_all
from .video import process_video

ROOT = Path(__file__).resolve().parents[2]


def _params_from_args(args):
    return PipelineParams(gaussian_ksize=args.ksize, gaussian_sigma=args.sigma, edge_gain=args.gain,
                          thickness=args.thickness).validate()


def _add_param_args(p):
    p.add_argument("--ksize", type=int, default=5, help="Gaussian kernel size (odd, >= 3). Default 5")
    p.add_argument("--sigma", type=float, default=1.0, help="Gaussian sigma. Default 1.0")
    p.add_argument("--gain", type=float, default=1.0, help="Edge strength multiplier. Default 1.0")
    p.add_argument("--thickness", type=int, default=2, help="Edge thickening rounds. Default 2")


def cmd_info(args):
    report = gpu_info.gpu_report()
    if args.json:
        print(json.dumps({"gpu_report": report, "backends": list_backends()}, indent=2))
        return 0
    print(f"Edge detection capstone v{__version__}")
    print("\n=== GPU / acceleration report ===")
    gpus = report["system_gpus"]
    print("Video controllers reported by the OS: " + (", ".join(gpus) if gpus else "(none listed / not Windows)"))
    cuda = report["cuda"]
    print(f"NVIDIA CUDA : {'AVAILABLE' if cuda['cuda_available'] else 'NOT available'} - {cuda['reason']}")
    ocl = report["opencl"]
    print(f"OpenCL (OpenCV): device={ocl['device_name']} type={ocl['device_type']} GPU={ocl['is_gpu']} - {ocl['reason']}")
    print("\n=== Backends ===")
    for row in list_backends():
        state = "available" if row["available"] else "NOT AVAILABLE: " + row["reason"]
        print(f"  {row['name']:<14} [{row['kind'].upper()}]  {state}")
    print("\nA GPU backend is never simulated: if it says NOT AVAILABLE, it will not run.")
    return 0


def cmd_make_data(args):
    image_path, video_path = ensure_sample_data(ROOT)
    print(f"Sample image: {image_path}")
    print(f"Sample video: {video_path}")
    return 0


def cmd_image(args):
    backend = get_backend(args.backend)
    img = preprocess(load_image(args.input), max_side=args.max_side)
    info = image_info(img)
    print(f"Input : {args.input} ({info['width']}x{info['height']})")
    print(f"Backend: {backend.label()}")
    t0 = time.perf_counter()
    result = backend.process(img, _params_from_args(args))
    ms = (time.perf_counter() - t0) * 1000.0
    out = Path(args.output)
    save_image(out, result.overlay_u8)
    edges_path = out.with_name(out.stem + "_edges" + (out.suffix or ".png"))
    save_image(edges_path, result.edges_u8)
    print(f"Time   : {ms:.2f} ms (single run, includes first-call overhead)")
    print(f"Wrote  : {out}")
    print(f"Wrote  : {edges_path}")
    return 0


def cmd_video(args):
    backend = get_backend(args.backend)
    print(f"Backend: {backend.label()}")
    stats = process_video(args.input, args.output, backend, _params_from_args(args), max_frames=args.max_frames)
    print(f"Frames : {stats['frames']} ({stats['width']}x{stats['height']})")
    print(f"Time   : {stats['incl_io_ms_per_frame']:.2f} ms/frame incl. I/O, "
          f"{stats['compute_ms_per_frame']:.2f} ms/frame compute ({stats['fps_incl_io']:.1f} fps incl. I/O)")
    print(f"Wrote  : {stats['output']}")
    return 0


def cmd_results(args):
    generate_all(ROOT, repeats=args.repeats, warmup=args.warmup, quick=args.quick)
    print("Done. See the results/ folder.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="edge_detection", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="Show hardware / GPU detection and backend availability")
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("make-data", help="Create the synthetic sample image and video in data/")
    p.set_defaults(func=cmd_make_data)

    p = sub.add_parser("image", help="Run edge detection on one image")
    p.add_argument("--input", default=str(ROOT / "data" / "sample_image.png"))
    p.add_argument("--output", default=str(ROOT / "results" / "images" / "output_overlay.png"))
    p.add_argument("--backend", default="opencv-cpu", help=f"One of {', '.join(ALL_BACKEND_NAMES)} (aliases: cpu, gpu)")
    p.add_argument("--max-side", type=int, default=None, help="Shrink so the longest side is at most this many pixels")
    _add_param_args(p)
    p.set_defaults(func=cmd_image)

    p = sub.add_parser("video", help="Run edge detection on every frame of a video")
    p.add_argument("--input", default=str(ROOT / "data" / "sample_video.avi"))
    p.add_argument("--output", default=str(ROOT / "results" / "videos" / "output_video.avi"))
    p.add_argument("--backend", default="opencv-cpu")
    p.add_argument("--max-frames", type=int, default=None)
    _add_param_args(p)
    p.set_defaults(func=cmd_video)

    p = sub.add_parser("results", help="Run all backends, compare outputs, benchmark and draw graphs")
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--quick", action="store_true", help="Fewer repeats and smaller sizes (faster)")
    p.set_defaults(func=cmd_results)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except BackendUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("The program will NOT fall back to the CPU and pretend it used the GPU. "
              "Use --backend opencv-cpu or --backend numpy-cpu instead.", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
