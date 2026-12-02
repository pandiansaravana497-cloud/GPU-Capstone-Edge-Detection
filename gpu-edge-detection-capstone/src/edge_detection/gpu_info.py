"""Honest hardware detection.

Nothing here assumes a GPU exists. Every function returns plain dictionaries
that explain what was found (or why nothing was found).
"""

import shutil
import subprocess
import sys

OPENCL_TYPE_CPU = 2   # CL_DEVICE_TYPE_CPU
OPENCL_TYPE_GPU = 4   # CL_DEVICE_TYPE_GPU


def _run(cmd, timeout=15):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return res.returncode, (res.stdout or "").strip()
    except Exception:
        return None, ""


def system_gpus():
    """Names of video controllers reported by the OS (Windows only; [] elsewhere)."""
    if not sys.platform.startswith("win"):
        return []
    code, out = _run(["powershell", "-NoProfile", "-Command",
                      "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"])
    if code != 0 or not out:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def cuda_status():
    """Is an NVIDIA GPU / CUDA toolchain visible on this machine?"""
    info = {"nvidia_smi_found": False, "nvidia_gpus": [], "nvcc_found": False,
            "opencv_cuda_devices": 0, "cuda_available": False, "reason": ""}
    smi = shutil.which("nvidia-smi")
    if smi:
        info["nvidia_smi_found"] = True
        code, out = _run([smi, "--query-gpu=name,driver_version", "--format=csv,noheader"])
        if code == 0 and out:
            info["nvidia_gpus"] = [line.strip() for line in out.splitlines() if line.strip()]
    info["nvcc_found"] = shutil.which("nvcc") is not None
    try:
        import cv2
        info["opencv_cuda_devices"] = int(cv2.cuda.getCudaEnabledDeviceCount())
    except Exception:
        info["opencv_cuda_devices"] = 0
    info["cuda_available"] = bool(info["nvidia_gpus"]) and info["nvcc_found"]
    if not info["nvidia_gpus"]:
        info["reason"] = "No NVIDIA GPU detected (nvidia-smi not found or reported no device)."
    elif not info["nvcc_found"]:
        info["reason"] = "NVIDIA GPU found but the CUDA Toolkit compiler (nvcc) is not on PATH."
    else:
        info["reason"] = "NVIDIA GPU and nvcc found: the CUDA reference code in src/cuda_reference can be built."
    return info


def opencl_status():
    """Which OpenCL device would OpenCV use, and is it a real GPU?

    is_gpu is True only if OpenCV was built with OpenCL, OpenCL is enabled, and the
    default OpenCL device reports type GPU. A CPU OpenCL device is never called a GPU.
    """
    info = {"opencv_version": None, "opencv_has_opencl": False, "opencl_enabled": False,
            "device_name": None, "vendor": None, "device_type": None, "driver_version": None,
            "is_gpu": False, "reason": ""}
    try:
        import cv2
        info["opencv_version"] = cv2.__version__
        if not cv2.ocl.haveOpenCL():
            info["reason"] = ("OpenCV reports no usable OpenCL runtime (no OpenCL driver found, or this "
                              "OpenCV build has no OpenCL support).")
            return info
        info["opencv_has_opencl"] = True
        cv2.ocl.setUseOpenCL(True)
        info["opencl_enabled"] = bool(cv2.ocl.useOpenCL())
        dev = cv2.ocl.Device.getDefault()
        info["device_name"] = dev.name()
        for key, method in (("vendor", "vendorName"), ("driver_version", "driverVersion")):
            try:
                info[key] = getattr(dev, method)()
            except Exception:
                pass
        dev_type = int(dev.type())
        if dev_type & OPENCL_TYPE_GPU:
            info["device_type"] = "GPU"
        elif dev_type & OPENCL_TYPE_CPU:
            info["device_type"] = "CPU"
        else:
            info["device_type"] = "OTHER"
        info["is_gpu"] = info["opencl_enabled"] and info["device_type"] == "GPU"
        if info["is_gpu"]:
            info["reason"] = "OpenCL GPU device selected by OpenCV."
        elif not info["opencl_enabled"]:
            info["reason"] = "OpenCL is present but disabled in OpenCV."
        else:
            info["reason"] = (f"Default OpenCL device '{info['device_name']}' is of type "
                              f"{info['device_type']}, not a GPU.")
    except Exception as exc:  # pragma: no cover - depends on the machine
        info["reason"] = f"OpenCL query failed: {exc}"
        info["is_gpu"] = False
    return info


def gpu_report():
    """Everything we know about GPU acceleration on this machine."""
    cuda = cuda_status()
    opencl = opencl_status()
    return {
        "system_gpus": system_gpus(),
        "cuda": cuda,
        "opencl": opencl,
        "gpu_backend_available": bool(opencl["is_gpu"]),
        "cuda_reference_buildable": bool(cuda["cuda_available"]),
    }
