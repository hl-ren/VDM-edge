from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def normalize01(values: np.ndarray, *, percentile: float | None = 99.0) -> np.ndarray:
    arr = np.maximum(np.nan_to_num(np.asarray(values, dtype=float)), 0.0)
    if percentile is None:
        scale = np.max(arr)
    else:
        positive = arr[arr > 0]
        scale = np.percentile(positive, percentile) if positive.size else 0.0
    if scale <= 0:
        return np.zeros_like(arr)
    return np.clip(arr / scale, 0.0, 1.0)


def nonmax_suppression(response: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Thin a response map by suppressing pixels away from the local gradient ridge."""
    mag = np.asarray(response, dtype=float)
    angle = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
    out = np.zeros_like(mag)
    h, w = mag.shape

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            a = angle[y, x]
            value = mag[y, x]
            if (0.0 <= a < 22.5) or (157.5 <= a < 180.0):
                before, after = mag[y, x - 1], mag[y, x + 1]
            elif 22.5 <= a < 67.5:
                before, after = mag[y - 1, x + 1], mag[y + 1, x - 1]
            elif 67.5 <= a < 112.5:
                before, after = mag[y - 1, x], mag[y + 1, x]
            else:
                before, after = mag[y - 1, x - 1], mag[y + 1, x + 1]
            if value >= before and value >= after:
                out[y, x] = value
    return out


def centerline_suppression(
    response: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    tie_break: bool = True,
) -> np.ndarray:
    """Vectorized ridge thinning along the local gradient normal.

    This is a Canny-style non-maximum suppression variant. When a very sharp
    step creates a two-pixel response plateau, `tie_break` keeps only one side
    of the plateau so the displayed edge does not become two parallel lines.
    """
    mag = np.asarray(response, dtype=float)
    gx_arr = np.asarray(gx, dtype=float)
    gy_arr = np.asarray(gy, dtype=float)
    if mag.ndim != 2:
        raise ValueError("response must be a 2D array")
    if gx_arr.shape != mag.shape or gy_arr.shape != mag.shape:
        raise ValueError("gx and gy must match response shape")

    norm = np.hypot(gx_arr, gy_arr)
    valid = norm > 1e-12
    nx = np.zeros_like(mag)
    ny = np.zeros_like(mag)
    nx[valid] = gx_arr[valid] / norm[valid]
    ny[valid] = gy_arr[valid] / norm[valid]

    yy, xx = np.indices(mag.shape, dtype=float)
    forward = ndi.map_coordinates(
        mag,
        [yy + ny, xx + nx],
        order=1,
        mode="nearest",
    )
    backward = ndi.map_coordinates(
        mag,
        [yy - ny, xx - nx],
        order=1,
        mode="nearest",
    )
    if tie_break:
        keep = valid & (mag > forward) & (mag >= backward)
    else:
        keep = valid & (mag >= forward) & (mag >= backward)

    out = np.zeros_like(mag)
    out[keep] = mag[keep]
    return out


def hysteresis_threshold(response: np.ndarray, *, low: float = 0.25, high: float = 0.5) -> np.ndarray:
    """Keep weak pixels connected to strong pixels in an 8-neighborhood."""
    arr = np.asarray(response, dtype=float)
    strong = arr >= high
    weak = arr >= low
    structure = ndi.generate_binary_structure(2, 2)
    return ndi.binary_propagation(strong, structure=structure, mask=weak)
