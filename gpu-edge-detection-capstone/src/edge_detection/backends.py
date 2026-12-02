"""Registry of backends. Names are stable: they appear in CSV files, graphs and the report."""

from .backend_base import Backend, BackendUnavailable
from .backend_numpy import NumpyCpuBackend
from .backend_opencv import OpenCvCpuBackend, OpenCvOpenClBackend

_ALIASES = {"cpu": "opencv-cpu", "gpu": "opencv-opencl", "numpy": "numpy-cpu", "opencv": "opencv-cpu",
            "opencl": "opencv-opencl"}

ALL_BACKEND_NAMES = ("numpy-cpu", "opencv-cpu", "opencv-opencl")


def get_backend(name: str) -> Backend:
    """Create a backend by name or alias. Raises ValueError for unknown names."""
    key = _ALIASES.get(name.lower(), name.lower())
    if key == "numpy-cpu":
        return NumpyCpuBackend()
    if key == "opencv-cpu":
        return OpenCvCpuBackend()
    if key == "opencv-opencl":
        return OpenCvOpenClBackend(require_gpu=True)
    raise ValueError(f"Unknown backend '{name}'. Choose from: {', '.join(ALL_BACKEND_NAMES)}")


def list_backends():
    """Describe every backend, including those that cannot run here and why."""
    rows = []
    for name in ALL_BACKEND_NAMES:
        backend = get_backend(name)
        ok, reason = backend.availability()
        rows.append({"name": name, "kind": backend.kind, "available": ok, "reason": reason,
                     "description": backend.description})
    return rows


def available_backends(kind=None):
    """Instances of all backends that can run now (optionally only 'cpu' or 'gpu')."""
    out = []
    for name in ALL_BACKEND_NAMES:
        backend = get_backend(name)
        if backend.availability()[0] and (kind is None or backend.kind == kind):
            out.append(backend)
    return out


__all__ = ["get_backend", "list_backends", "available_backends", "BackendUnavailable", "ALL_BACKEND_NAMES"]
