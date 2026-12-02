"""Parameters shared by all backends so that results are comparable."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineParams:
    """Tunable settings of the edge-detection pipeline.

    gaussian_ksize : odd kernel size (>= 3) of the Gaussian pre-filter.
    gaussian_sigma : standard deviation of the Gaussian pre-filter (> 0).
    edge_gain      : multiplier applied to the Sobel magnitude before clipping to [0, 1].
    thickness      : number of "smooth + boost + clamp" rounds that thicken the edges.
    boost          : brightness multiplier used inside every thickening round (> 0).
    overlay_color_bgr : colour (B, G, R, 0-255) used to paint the edges on the image.
    """

    gaussian_ksize: int = 5
    gaussian_sigma: float = 1.0
    edge_gain: float = 1.0
    thickness: int = 2
    boost: float = 2.0
    overlay_color_bgr: tuple = (0, 255, 255)

    def validate(self) -> "PipelineParams":
        if not isinstance(self.gaussian_ksize, int) or self.gaussian_ksize < 3 or self.gaussian_ksize % 2 == 0:
            raise ValueError("gaussian_ksize must be an odd integer >= 3")
        if self.gaussian_sigma <= 0:
            raise ValueError("gaussian_sigma must be > 0")
        if self.edge_gain <= 0:
            raise ValueError("edge_gain must be > 0")
        if not isinstance(self.thickness, int) or self.thickness < 0:
            raise ValueError("thickness must be an integer >= 0")
        if self.boost <= 0:
            raise ValueError("boost must be > 0")
        color = tuple(self.overlay_color_bgr)
        if len(color) != 3 or any((c < 0 or c > 255) for c in color):
            raise ValueError("overlay_color_bgr must be three values between 0 and 255")
        return self
