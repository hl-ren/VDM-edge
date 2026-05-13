from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .segmentation import AdaptiveSegmentConfig, adaptive_vdm_segment


@dataclass(frozen=True)
class ColorBlockConfig:
    """Configuration for VDM color-block stylization."""

    segment: AdaptiveSegmentConfig = AdaptiveSegmentConfig(
        sigmas=(3.2, 1.6, 0.75),
        barriers=(0.56, 0.49, 0.42),
        alphas=(0.65, 0.42, 0.25),
        min_size=45,
    )
    color_stat: str = "mean"
    palette_levels: int | None = None
    boundary: bool = True
    boundary_color: tuple[float, float, float] = (0.05, 0.05, 0.05)
    boundary_alpha: float = 0.55


def as_rgb_float(image: np.ndarray) -> np.ndarray:
    """Return an RGB float image in [0, 1]."""
    arr = np.asarray(image, dtype=float)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[..., :3]
    else:
        raise ValueError("image must be grayscale or RGB-like")

    arr = np.nan_to_num(arr, copy=False)
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def labels_to_color_blocks(
    image: np.ndarray,
    labels: np.ndarray,
    *,
    color_stat: str = "mean",
    palette_levels: int | None = None,
    boundary: bool = True,
    boundary_color: tuple[float, float, float] = (0.05, 0.05, 0.05),
    boundary_alpha: float = 0.55,
) -> np.ndarray:
    """Fill each labeled region with a representative color."""
    rgb = as_rgb_float(image)
    lab = np.asarray(labels)
    if lab.shape != rgb.shape[:2]:
        raise ValueError("labels shape must match image height and width")

    out = np.zeros_like(rgb)
    stat = color_stat.lower()
    for label in np.unique(lab):
        mask = lab == label
        if not mask.any():
            continue
        pixels = rgb[mask]
        if stat == "median":
            color = np.median(pixels, axis=0)
        elif stat == "mean":
            color = np.mean(pixels, axis=0)
        else:
            raise ValueError("color_stat must be 'mean' or 'median'")
        out[mask] = color

    if palette_levels is not None and palette_levels > 1:
        levels = int(palette_levels)
        out = np.round(out * (levels - 1)) / (levels - 1)

    if boundary:
        edge = label_boundaries(lab)
        color = np.asarray(boundary_color, dtype=float)
        alpha = float(np.clip(boundary_alpha, 0.0, 1.0))
        out[edge] = (1.0 - alpha) * out[edge] + alpha * color

    return np.clip(out, 0.0, 1.0)


def label_boundaries(labels: np.ndarray) -> np.ndarray:
    """Return pixels whose 4-neighbors cross a label boundary."""
    lab = np.asarray(labels)
    edge = np.zeros(lab.shape, dtype=bool)
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    edge[:-1, :] |= lab[1:, :] != lab[:-1, :]
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[:, :-1] |= lab[:, 1:] != lab[:, :-1]
    return ndi.binary_dilation(edge, iterations=1)


def vdm_color_blocks(
    image: np.ndarray,
    *,
    config: ColorBlockConfig | None = None,
    return_labels: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Create a VDM-segmented color-block / mosaic rendering."""
    cfg = config or ColorBlockConfig()
    rgb = as_rgb_float(image)
    labels = adaptive_vdm_segment(rgb, config=cfg.segment, return_levels=False)
    blocks = labels_to_color_blocks(
        rgb,
        labels,
        color_stat=cfg.color_stat,
        palette_levels=cfg.palette_levels,
        boundary=cfg.boundary,
        boundary_color=cfg.boundary_color,
        boundary_alpha=cfg.boundary_alpha,
    )
    if return_labels:
        return blocks, labels
    return blocks
