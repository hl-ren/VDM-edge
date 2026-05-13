from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import ndimage as ndi

from .drivers import as_float_image


@dataclass(frozen=True)
class ContourQuality:
    """Quality summary for one connected contour component."""

    label: int
    size: int
    bbox: tuple[int, int, int, int]
    mean_confidence: float
    mean_persistence: float
    endpoint_count: int
    closedness: float
    score: float


@dataclass
class TemporalContourStabilizer:
    """Exponential response smoothing plus short edge aging for video overlays."""

    response_decay: float = 0.72
    edge_decay: float = 0.82
    low: float = 0.35
    high: float = 0.55
    min_age: float = 0.25

    def __post_init__(self) -> None:
        self._response: np.ndarray | None = None
        self._age: np.ndarray | None = None

    def reset(self) -> None:
        self._response = None
        self._age = None

    def update(
        self,
        response: np.ndarray,
        contour: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update temporal state and return `(smoothed_response, stable_contour)`."""
        arr = np.clip(np.nan_to_num(np.asarray(response, dtype=float)), 0.0, 1.0)
        if arr.ndim != 2:
            raise ValueError("response must be a 2D array")
        if self._response is None or self._response.shape != arr.shape:
            self._response = arr.copy()
            self._age = np.zeros(arr.shape, dtype=float)
        else:
            d = float(np.clip(self.response_decay, 0.0, 0.999))
            self._response = d * self._response + (1.0 - d) * arr

        if contour is None:
            current = self._response >= float(self.high)
        else:
            current = np.asarray(contour, dtype=bool)
            if current.shape != arr.shape:
                raise ValueError("contour shape must match response")

        edge_d = float(np.clip(self.edge_decay, 0.0, 0.999))
        assert self._age is not None
        self._age = np.where(current, 1.0, edge_d * self._age)
        stable = (self._response >= float(self.low)) & (self._age >= float(self.min_age))
        return self._response.copy(), stable


def roi_bounds(
    mask: np.ndarray,
    *,
    padding: int = 0,
    shape: tuple[int, int] | None = None,
) -> tuple[slice, slice] | None:
    """Return padded bounding slices for a nonempty ROI mask."""
    roi = np.asarray(mask, dtype=bool)
    if roi.ndim != 2:
        raise ValueError("mask must be a 2D array")
    ys, xs = np.nonzero(roi)
    if ys.size == 0:
        return None
    h, w = shape or roi.shape
    pad = max(0, int(padding))
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    return slice(y0, y1), slice(x0, x1)


def adaptive_roi_mask(
    shape: tuple[int, int],
    *,
    previous_contour: np.ndarray | None = None,
    motion_mask: np.ndarray | None = None,
    padding: int = 12,
    min_area: int = 64,
    full_on_empty: bool = True,
) -> np.ndarray:
    """Build a processing ROI from previous contours and/or motion pixels."""
    if len(shape) != 2:
        raise ValueError("shape must be (height, width)")
    h, w = int(shape[0]), int(shape[1])
    roi = np.zeros((h, w), dtype=bool)
    if previous_contour is not None:
        prev = np.asarray(previous_contour, dtype=bool)
        if prev.shape != roi.shape:
            raise ValueError("previous_contour shape must match shape")
        roi |= prev
    if motion_mask is not None:
        motion = np.asarray(motion_mask, dtype=bool)
        if motion.shape != roi.shape:
            raise ValueError("motion_mask shape must match shape")
        roi |= motion
    if np.count_nonzero(roi) < int(min_area):
        return np.ones((h, w), dtype=bool) if full_on_empty else roi
    if padding > 0:
        roi = ndi.binary_dilation(roi, iterations=int(padding))
    return roi


def filter_edge_components(
    edge_mask: np.ndarray,
    *,
    min_size: int = 8,
    max_size: int | None = None,
    connectivity: int = 2,
) -> np.ndarray:
    """Remove edge connected components outside a pixel-count range."""
    edge = np.asarray(edge_mask, dtype=bool)
    if edge.ndim != 2:
        raise ValueError("edge_mask must be a 2D array")
    if min_size <= 1 and max_size is None:
        return edge.copy()
    if not edge.any():
        return edge.copy()
    structure = ndi.generate_binary_structure(2, 2 if connectivity == 2 else 1)
    labels, count = ndi.label(edge, structure=structure)
    if count == 0:
        return edge.copy()
    sizes = np.bincount(labels.ravel())
    keep = sizes >= int(max(1, min_size))
    if max_size is not None:
        keep &= sizes <= int(max_size)
    keep[0] = False
    return keep[labels]


def edge_persistence_map(
    edge_levels: Sequence[np.ndarray],
    *,
    thresholds: float | Sequence[float] = 0.45,
    weights: Sequence[float] | None = None,
    tolerance: int = 1,
) -> np.ndarray:
    """Return normalized cross-scale support for edge levels."""
    if not edge_levels:
        raise ValueError("edge_levels must contain at least one level")
    levels = [np.asarray(level, dtype=float) for level in edge_levels]
    shape = levels[0].shape
    if any(level.shape != shape for level in levels):
        raise ValueError("all edge levels must have the same shape")
    if isinstance(thresholds, (int, float)):
        thresh = [float(thresholds)] * len(levels)
    else:
        thresh = [float(v) for v in thresholds]
        if not thresh:
            thresh = [0.45]
        while len(thresh) < len(levels):
            thresh.append(thresh[-1])
    if weights is None:
        w = np.ones(len(levels), dtype=float)
    else:
        w = np.asarray(list(weights), dtype=float)
        if w.size == 0:
            w = np.ones(len(levels), dtype=float)
        if w.size < len(levels):
            w = np.pad(w, (0, len(levels) - w.size), constant_values=float(w[-1]))
        w = w[: len(levels)]
    w = np.maximum(w, 0.0)
    total = float(np.sum(w))
    if total <= 0.0:
        return np.zeros(shape, dtype=float)

    out = np.zeros(shape, dtype=float)
    for idx, level in enumerate(levels):
        support = level >= thresh[idx]
        if tolerance > 0:
            support = ndi.binary_dilation(support, iterations=int(tolerance))
        out += w[idx] * support.astype(float)
    return np.clip(out / total, 0.0, 1.0)


def _endpoint_count(component: np.ndarray) -> int:
    kernel = np.ones((3, 3), dtype=int)
    kernel[1, 1] = 0
    neighbors = ndi.convolve(component.astype(int), kernel, mode="constant", cval=0)
    return int(np.count_nonzero(component & (neighbors == 1)))


def contour_quality_scores(
    edge_mask: np.ndarray,
    confidence: np.ndarray | None = None,
    persistence: np.ndarray | None = None,
    *,
    min_size: int = 1,
) -> list[ContourQuality]:
    """Score connected contour components for downstream filtering/ranking."""
    edge = np.asarray(edge_mask, dtype=bool)
    if edge.ndim != 2:
        raise ValueError("edge_mask must be a 2D array")
    conf = np.ones(edge.shape, dtype=float) if confidence is None else np.asarray(confidence, dtype=float)
    if conf.shape != edge.shape:
        raise ValueError("confidence shape must match edge_mask")
    pers = np.ones(edge.shape, dtype=float) if persistence is None else np.asarray(persistence, dtype=float)
    if pers.shape != edge.shape:
        raise ValueError("persistence shape must match edge_mask")

    labels, count = ndi.label(edge, structure=ndi.generate_binary_structure(2, 2))
    out: list[ContourQuality] = []
    objects = ndi.find_objects(labels)
    for label, slices in enumerate(objects, start=1):
        if slices is None:
            continue
        local_labels = labels[slices]
        comp = local_labels == label
        size = int(np.count_nonzero(comp))
        if size < min_size:
            continue
        ys, xs = np.nonzero(comp)
        y_offset = slices[0].start or 0
        x_offset = slices[1].start or 0
        conf_crop = conf[slices]
        pers_crop = pers[slices]
        endpoint_count = _endpoint_count(comp)
        closedness = 1.0 / (1.0 + 0.5 * endpoint_count)
        mean_conf = float(np.mean(np.clip(conf_crop[comp], 0.0, 1.0)))
        mean_pers = float(np.mean(np.clip(pers_crop[comp], 0.0, 1.0)))
        length_score = min(1.0, np.sqrt(size / 80.0))
        score = (0.55 * mean_conf + 0.25 * mean_pers + 0.20 * closedness) * length_score
        out.append(
            ContourQuality(
                label=label,
                size=size,
                bbox=(
                    int(ys.min()) + y_offset,
                    int(xs.min()) + x_offset,
                    int(ys.max()) + y_offset + 1,
                    int(xs.max()) + x_offset + 1,
                ),
                mean_confidence=mean_conf,
                mean_persistence=mean_pers,
                endpoint_count=endpoint_count,
                closedness=closedness,
                score=float(score),
            )
        )
    out.sort(key=lambda item: item.score, reverse=True)
    return out


def confidence_colored_overlay(
    image: np.ndarray,
    contour: np.ndarray,
    confidence: np.ndarray | None = None,
    *,
    persistence: np.ndarray | None = None,
    bridge_mask: np.ndarray | None = None,
    alpha: float = 0.90,
) -> np.ndarray:
    """Overlay contours colored by confidence/persistence instead of one flat color."""
    line = np.asarray(contour, dtype=bool)
    conf = np.ones(line.shape, dtype=float) if confidence is None else np.asarray(confidence, dtype=float)
    if conf.shape != line.shape:
        raise ValueError("confidence shape must match contour")
    if persistence is not None and np.asarray(persistence).shape != line.shape:
        raise ValueError("persistence shape must match contour")

    img = np.asarray(image, dtype=float)
    if img.ndim == 2:
        base = np.repeat(as_float_image(img, normalize=True)[..., None], 3, axis=2)
    elif img.ndim == 3 and img.shape[2] >= 3:
        base = img[..., :3].astype(float)
        if base.max(initial=0.0) > 1.0:
            base = base / 255.0
        base = np.clip(base, 0.0, 1.0)
    else:
        raise ValueError("image must be grayscale or RGB-like")
    if base.shape[:2] != line.shape:
        raise ValueError("image shape must match contour")
    out = base.copy()
    if not line.any():
        return out

    c = np.clip(conf[line], 0.0, 1.0)
    colors = np.empty((c.size, 3), dtype=float)
    colors[:, 0] = np.clip(1.35 - 1.55 * c, 0.0, 1.0)
    colors[:, 1] = np.clip(0.25 + 1.25 * c, 0.0, 1.0)
    colors[:, 2] = np.clip(0.10 + 0.20 * c, 0.0, 1.0)
    if persistence is not None:
        p = np.clip(np.asarray(persistence, dtype=float)[line], 0.0, 1.0)
        stable = np.column_stack([np.zeros_like(p), 0.85 * p, p])
        colors = (1.0 - 0.35 * p[:, None]) * colors + 0.35 * p[:, None] * stable
    if bridge_mask is not None:
        bridge = np.asarray(bridge_mask, dtype=bool)
        if bridge.shape != line.shape:
            raise ValueError("bridge_mask shape must match contour")
        bridge_line = bridge[line]
        colors[bridge_line] = (1.0, 0.1, 0.1)

    out[line] = (1.0 - alpha) * out[line] + alpha * colors
    return np.clip(out, 0.0, 1.0)
