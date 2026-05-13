from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .drivers import as_float_image, driving_energy
from .transform import vdm_transform


def barrier_segments(edge_confidence: np.ndarray, *, barrier: float = 0.45, min_size: int = 12) -> np.ndarray:
    """Label low-boundary-confidence connected basins separated by edge barriers."""
    edge = np.nan_to_num(np.asarray(edge_confidence, dtype=float), copy=False)
    if edge.ndim != 2:
        raise ValueError("edge_confidence must be a 2D array")
    if edge.size == 0:
        return np.zeros(edge.shape, dtype=np.int32)
    basins = edge < float(barrier)
    labels, count = ndi.label(basins)
    if count == 0 or min_size <= 1:
        return labels

    sizes = np.bincount(labels.ravel())
    remove = sizes < int(min_size)
    remove[0] = False
    labels[remove[labels]] = 0
    labels, _ = ndi.label(labels > 0)
    return labels


@dataclass(frozen=True)
class AdaptiveSegmentConfig:
    """Configuration for recursive VDM barrier segmentation."""

    sigmas: tuple[float, ...] = (3.0, 1.5, 0.7)
    barriers: tuple[float, ...] = (0.58, 0.50, 0.43)
    alphas: tuple[float, ...] = (0.65, 0.45, 0.30)
    driver: str = "scharr"
    min_size: int = 80
    min_split_gain: int = 2
    pad: int = 3


@dataclass(frozen=True)
class MultiscaleEdgeConfig:
    """Configuration for scale-aware VDM edge fusion."""

    sigmas: tuple[float, ...] = (3.0, 1.5, 0.7)
    alphas: tuple[float, ...] = (0.65, 0.45, 0.30)
    driver: str = "scharr"
    fusion: str = "gated_sum"
    gate: float = 0.22
    weights: tuple[float, ...] = (0.55, 0.30, 0.15)


def _value_at(values: tuple[float, ...], index: int) -> float:
    if not values:
        raise ValueError("configuration tuple must not be empty")
    return values[min(index, len(values) - 1)]


def _tuple_value(values: tuple[float, ...], index: int, default: float) -> float:
    if not values:
        return default
    return values[min(index, len(values) - 1)]


def multiscale_vdm_edges(
    image: np.ndarray,
    *,
    config: MultiscaleEdgeConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute `(fused_edge, scale_map, edge_levels)` for scale-aware VDM."""
    cfg = config or MultiscaleEdgeConfig()
    if not cfg.sigmas:
        img = as_float_image(image, normalize=True)
        zero = np.zeros_like(img)
        return zero, np.zeros_like(img, dtype=np.int32), []
    img = as_float_image(image, normalize=True)
    levels: list[np.ndarray] = []
    for idx, sigma in enumerate(cfg.sigmas):
        energy = driving_energy(img, driver=cfg.driver, sigma=max(0.0, float(sigma)), normalize=True)
        edge = vdm_transform(energy, tau="p95", alpha=max(1e-6, _tuple_value(cfg.alphas, idx, 0.4)))
        levels.append(edge)
    if not levels:
        zero = np.zeros_like(img)
        return zero, np.zeros_like(img, dtype=np.int32), []

    stack = np.stack(levels, axis=0)
    scale_map = np.argmax(stack, axis=0).astype(np.int32)
    mode = cfg.fusion.lower()
    if mode == "max":
        fused = np.max(stack, axis=0)
    elif mode == "weighted_sum":
        weights = np.array([
            _tuple_value(cfg.weights, idx, 1.0 / len(levels))
            for idx in range(len(levels))
        ], dtype=float)
        weights = weights / max(float(np.sum(weights)), 1e-12)
        fused = np.tensordot(weights, stack, axes=(0, 0))
    elif mode == "gated_sum":
        coarse_support = levels[0] > float(cfg.gate)
        fused = levels[0].copy()
        for idx in range(1, len(levels)):
            weight = max(0.0, _tuple_value(cfg.weights, idx, 1.0 / len(levels)))
            supported = ndi.binary_dilation(coarse_support, iterations=idx + 1)
            fused = np.maximum(fused, np.where(supported, weight * levels[idx], 0.0))
            coarse_support |= levels[idx] > cfg.gate
    else:
        raise ValueError(f"unknown multiscale fusion mode: {cfg.fusion!r}")

    return np.clip(fused, 0.0, 1.0), scale_map, levels


def _bbox(mask: np.ndarray) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("cannot compute bounding box of an empty mask")
    return slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1)


def _padded_slices(
    ys: slice,
    xs: slice,
    shape: tuple[int, int],
    pad: int,
) -> tuple[slice, slice, tuple[slice, slice]]:
    y0 = max(0, ys.start - pad)
    y1 = min(shape[0], ys.stop + pad)
    x0 = max(0, xs.start - pad)
    x1 = min(shape[1], xs.stop + pad)
    inner = (
        slice(ys.start - y0, ys.stop - y0),
        slice(xs.start - x0, xs.stop - x0),
    )
    return slice(y0, y1), slice(x0, x1), inner


def _renumber(labels: np.ndarray) -> np.ndarray:
    out = np.zeros(labels.shape, dtype=np.int32)
    next_id = 1
    for label in np.unique(labels):
        if label == 0:
            continue
        out[labels == label] = next_id
        next_id += 1
    return out


def _split_region(
    image: np.ndarray,
    region_mask: np.ndarray,
    level: int,
    config: AdaptiveSegmentConfig,
) -> list[np.ndarray]:
    area = int(np.count_nonzero(region_mask))
    if level >= len(config.sigmas) or area < config.min_size * 2:
        return [region_mask]
    if area == 0:
        return []

    ys, xs = _bbox(region_mask)
    py, px, inner = _padded_slices(ys, xs, image.shape, config.pad)
    crop = image[py, px]
    crop_mask = np.zeros(crop.shape, dtype=bool)
    crop_mask[inner] = region_mask[ys, xs]

    sigma = _value_at(config.sigmas, level)
    alpha = _value_at(config.alphas, level)
    barrier = _value_at(config.barriers, level)

    energy = driving_energy(crop, driver=config.driver, sigma=sigma, normalize=True)
    confidence = vdm_transform(energy, tau="p95", alpha=alpha)
    basins = (confidence < barrier) & crop_mask
    child_labels, count = ndi.label(basins)
    if count < config.min_split_gain:
        return [region_mask]

    children: list[np.ndarray] = []
    sizes = np.bincount(child_labels.ravel())
    for child_id in range(1, count + 1):
        if sizes[child_id] < config.min_size:
            continue
        child_crop = child_labels == child_id
        child = np.zeros_like(region_mask, dtype=bool)
        child[py, px] = child_crop
        child &= region_mask
        if np.count_nonzero(child) >= config.min_size:
            children.extend(_split_region(image, child, level + 1, config))

    covered = np.zeros_like(region_mask, dtype=bool)
    for child in children:
        covered |= child
    residual = region_mask & ~covered
    if np.count_nonzero(residual) >= config.min_size:
        children.append(residual)

    return children if len(children) >= config.min_split_gain else [region_mask]


def adaptive_vdm_segment(
    image: np.ndarray,
    *,
    config: AdaptiveSegmentConfig | None = None,
    return_levels: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
    """Recursively split an image with per-region VDM scales.

    The algorithm first separates coarse regions with a large smoothing scale,
    then re-estimates the VDM confidence transform inside each surviving region
    using progressively smaller scales and thresholds.
    """
    cfg = config or AdaptiveSegmentConfig()
    img = as_float_image(image, normalize=True)
    if img.size == 0:
        return np.zeros(img.shape, dtype=np.int32)
    root = np.ones(img.shape, dtype=bool)
    regions = _split_region(img, root, 0, cfg)

    labels = np.zeros(img.shape, dtype=np.int32)
    for idx, region in enumerate(regions, start=1):
        labels[region] = idx
    labels = _renumber(labels)

    if not return_levels:
        return labels

    level_maps: list[np.ndarray] = []
    for depth in range(1, len(cfg.sigmas) + 1):
        partial_cfg = AdaptiveSegmentConfig(
            sigmas=cfg.sigmas[:depth],
            barriers=cfg.barriers[:depth],
            alphas=cfg.alphas[:depth],
            driver=cfg.driver,
            min_size=cfg.min_size,
            min_split_gain=cfg.min_split_gain,
            pad=cfg.pad,
        )
        partial = adaptive_vdm_segment(img, config=partial_cfg, return_levels=False)
        level_maps.append(partial)
    return labels, level_maps


def multiscale_vdm_segment(
    image: np.ndarray,
    *,
    edge_config: MultiscaleEdgeConfig | None = None,
    barrier: float = 0.36,
    min_size: int = 80,
    return_edges: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Segment with a fused multiscale VDM barrier field.

    This non-recursive path uses coarse edges as stable barriers and gates finer
    edges so local texture is less likely to fragment the whole image.
    """
    fused, scale_map, levels = multiscale_vdm_edges(image, config=edge_config)
    labels = barrier_segments(fused, barrier=barrier, min_size=min_size)
    if return_edges:
        return labels, fused, scale_map, levels
    return labels
