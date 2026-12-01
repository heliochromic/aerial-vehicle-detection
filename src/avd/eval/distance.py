"""Box size + camera FOV -> distance in metres -> distance bin."""

import math

BINS_M = [(0, 200), (200, 400)]


def estimate(box_px: float, image_size: tuple[int, int], length_m: float, dfov_deg: float) -> float:
    """Pinhole model. `box_px` is the long side of the box; a diagonal FOV also fits portrait frames."""
    focal_px = math.hypot(*image_size) / 2 / math.tan(math.radians(dfov_deg / 2))
    return focal_px * length_m / box_px


def bin_of(distance_m: float) -> tuple[int, int] | None:
    return next((b for b in BINS_M if b[0] <= distance_m < b[1]), None)
