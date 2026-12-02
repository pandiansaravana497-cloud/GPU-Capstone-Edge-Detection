"""OpenCV implementation. The same code runs on the CPU or through OpenCL.

* Plain NumPy arrays  -> OpenCV's optimised CPU code ("opencv-cpu").
* cv2.UMat objects    -> OpenCV's "Transparent API": OpenCL kernels run on the OpenCL
                         device if one is available ("opencv-opencl").

Honesty rules enforced here:
  - "opencv-opencl" is only available when OpenCV's default OpenCL device is a real GPU.
  - It never silently falls back to the CPU; if it cannot run it raises BackendUnavailable.
  - OpenCV does not report which device executed an individual call, so GPU use is
    "requested and the device is a GPU", not proven per operation.
"""

import cv2
import numpy as np

from . import gpu_info
from .backend_base import Backend, PipelineResult


def _get(x):
    return x.get() if isinstance(x, cv2.UMat) else x


def _scale(src, factor, offset=0.0):
    """dst = src * factor + offset (float32), works for ndarray and UMat."""
    return cv2.addWeighted(src, float(factor), src, 0.0, float(offset))


def _clamp_to_one(src):
    """Clamp values above 1.0 down to 1.0."""
    return cv2.threshold(src, 1.0, 1.0, cv2.THRESH_TRUNC)[1]


def run_opencv_pipeline(img_u8, params, use_umat, keep_stages, timer):
    """Run the pipeline using OpenCV calls only. Returns (edges_u8, overlay_u8, stages)."""
    sync = cv2.ocl.finish if use_umat else None
    src = cv2.UMat(img_u8) if use_umat else img_u8
    timer.start()

    img_f = cv2.addWeighted(src, 1.0 / 255.0, src, 0.0, 0.0, dtype=cv2.CV_32F)
    if sync:
        sync()
    timer.lap("convert_to_float")

    gray = cv2.cvtColor(img_f, cv2.COLOR_BGR2GRAY)
    if sync:
        sync()
    timer.lap("grayscale")

    k = params.gaussian_ksize
    blurred = cv2.GaussianBlur(gray, (k, k), sigmaX=params.gaussian_sigma,
                               sigmaY=params.gaussian_sigma, borderType=cv2.BORDER_REPLICATE)
    if sync:
        sync()
    timer.lap("gaussian")

    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    mag = cv2.magnitude(gx, gy)
    edges = _clamp_to_one(_scale(mag, params.edge_gain))
    if sync:
        sync()
    timer.lap("sobel")

    for _ in range(params.thickness):
        smooth = cv2.blur(edges, (3, 3), borderType=cv2.BORDER_REPLICATE)
        edges = _clamp_to_one(_scale(smooth, params.boost))
    if sync:
        sync()
    timer.lap("thicken")

    inverse = _scale(edges, -1.0, 1.0)                                   # 1 - e
    base = cv2.multiply(img_f, cv2.merge([inverse, inverse, inverse]))   # image * (1 - e)
    tint = cv2.merge([_scale(edges, c / 255.0) for c in params.overlay_color_bgr])  # colour * e
    out = cv2.add(base, tint)
    if sync:
        sync()
    timer.lap("overlay")

    overlay_u8 = _get(cv2.convertScaleAbs(out, alpha=255.0))
    edges_u8 = _get(cv2.convertScaleAbs(edges, alpha=255.0))
    timer.lap("convert_to_uint8")  # includes the GPU -> CPU download for UMat

    stages = None
    if keep_stages:
        stages = {"gray": _get(gray), "blurred": _get(blurred), "sobel": _get(mag), "edges": _get(edges)}
    return edges_u8, overlay_u8, stages


class OpenCvCpuBackend(Backend):
    name = "opencv-cpu"
    kind = "cpu"
    description = "OpenCV functions on NumPy arrays (optimised CPU code)."

    def _process(self, img_u8, params, keep_stages, timer):
        edges_u8, overlay_u8, stages = run_opencv_pipeline(img_u8, params, False, keep_stages, timer)
        return PipelineResult(self.name, self.kind, edges_u8, overlay_u8, stages,
                              list(getattr(timer, "laps", [])))


class OpenCvOpenClBackend(Backend):
    """EXPERIMENTAL GPU backend (OpenCL through OpenCV's UMat).

    require_gpu=True (default, used by the registry): refuses to run unless the OpenCL device is a GPU.
    require_gpu=False is only for unit tests that check the UMat code path; on a machine without OpenCL
    that path executes on the CPU and the result is labelled kind="cpu".
    """

    name = "opencv-opencl"
    description = "EXPERIMENTAL: OpenCV UMat/OpenCL on the default OpenCL GPU (e.g. Intel graphics)."

    def __init__(self, require_gpu=True):
        self.require_gpu = require_gpu
        self.kind = "gpu" if require_gpu else "cpu"
        if not require_gpu:
            self.name = "opencv-umat-cpu-test"
            self.description = "UMat code path without GPU requirement (tests only)."

    def availability(self):
        if not self.require_gpu:
            return True, "UMat code path (CPU fallback allowed, tests only)"
        status = gpu_info.opencl_status()
        if status["is_gpu"]:
            return True, f"OpenCL GPU: {status['device_name']}"
        return False, status["reason"]

    def label(self):
        if self.require_gpu:
            status = gpu_info.opencl_status()
            if not status["is_gpu"]:
                return f"{self.name} [GPU: not available on this machine]"
            return f"{self.name} [GPU: {status.get('device_name')}] (experimental)"
        return f"{self.name} [CPU, test path]"

    def _process(self, img_u8, params, keep_stages, timer):
        edges_u8, overlay_u8, stages = run_opencv_pipeline(img_u8, params, True, keep_stages, timer)
        return PipelineResult(self.name, self.kind, edges_u8, overlay_u8, stages,
                              list(getattr(timer, "laps", [])))
