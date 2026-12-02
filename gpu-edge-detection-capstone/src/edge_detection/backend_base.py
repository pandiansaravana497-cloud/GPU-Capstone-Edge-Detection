"""Common types for all processing backends."""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .params import PipelineParams
from .preprocessing import validate_bgr_uint8
from .timing import NullTimer


class BackendUnavailable(RuntimeError):
    """Raised when a backend is requested but cannot run on this machine."""


@dataclass
class PipelineResult:
    backend: str
    kind: str                       # "cpu" or "gpu"
    edges_u8: np.ndarray            # (H, W) uint8 thickened edge map
    overlay_u8: np.ndarray          # (H, W, 3) uint8 edges painted onto the input
    stages: Optional[dict] = None   # float32 intermediates (only if keep_stages=True)
    stage_timings_ms: list = field(default_factory=list)  # [(stage_name, ms)] when a StageTimer is given


class Backend:
    """Interface every backend implements."""

    name = "base"
    kind = "cpu"
    description = ""

    def availability(self):
        """Return (is_available, reason)."""
        return True, "available"

    def label(self):
        """Human readable label that always states whether this is CPU or GPU work."""
        return f"{self.name} [{self.kind.upper()}]"

    def process(self, img_u8, params=None, keep_stages=False, timer=None) -> PipelineResult:
        ok, reason = self.availability()
        if not ok:
            raise BackendUnavailable(f"Backend '{self.name}' is not available: {reason}")
        validate_bgr_uint8(img_u8)
        params = (params or PipelineParams()).validate()
        timer = timer or NullTimer()
        return self._process(np.ascontiguousarray(img_u8), params, keep_stages, timer)

    def _process(self, img_u8, params, keep_stages, timer) -> PipelineResult:  # pragma: no cover
        raise NotImplementedError
