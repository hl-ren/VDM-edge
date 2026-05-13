from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .drivers import driving_energy
from .geometry import (
    PathPrimitive,
    PrimitiveFitConfig,
    fit_primitives_for_polylines,
    primitives_to_svg_path,
)
from .threshold import hysteresis_threshold
from .transform import vdm_transform


@dataclass(frozen=True)
class VectorizeConfig:
    """Configuration for VDM contour vectorization."""

    sigma: float = 1.0
    alpha: float = 0.40
    low: float = 0.45
    high: float = 0.70
    min_component_size: int = 12
    simplify_tolerance: float = 1.8
    max_paths: int = 256
    stroke_width: float = 1.6
    driver: str = "scharr"


def vdm_edge_mask(image: np.ndarray, *, config: VectorizeConfig | None = None) -> np.ndarray:
    """Compute a binary VDM edge mask suitable for vectorization."""
    cfg = config or VectorizeConfig()
    energy = driving_energy(image, driver=cfg.driver, sigma=cfg.sigma, normalize=True)
    confidence = vdm_transform(energy, tau="p95", alpha=cfg.alpha)
    return hysteresis_threshold(confidence, low=cfg.low, high=cfg.high)


def _perpendicular_distance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    line = end - start
    denom = np.linalg.norm(line)
    if denom <= 1e-12:
        return np.linalg.norm(points - start, axis=1)
    rel = points - start
    cross = line[0] * rel[:, 1] - line[1] * rel[:, 0]
    return np.abs(cross / denom)


def simplify_polyline(points: np.ndarray, tolerance: float = 1.8) -> np.ndarray:
    """Simplify a polyline with the Ramer-Douglas-Peucker algorithm."""
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] <= 2:
        return pts

    distances = _perpendicular_distance(pts[1:-1], pts[0], pts[-1])
    if distances.size == 0:
        return pts[[0, -1]]
    idx = int(np.argmax(distances))
    max_dist = float(distances[idx])
    if max_dist <= tolerance:
        return pts[[0, -1]]

    split = idx + 1
    left = simplify_polyline(pts[: split + 1], tolerance)
    right = simplify_polyline(pts[split:], tolerance)
    return np.vstack([left[:-1], right])


def edge_mask_to_polylines(
    edge_mask: np.ndarray,
    *,
    min_component_size: int = 12,
    simplify_tolerance: float = 1.8,
    max_paths: int = 256,
) -> list[np.ndarray]:
    """Convert connected edge components to simplified polylines."""
    mask = np.asarray(edge_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("edge_mask must be 2D")
    if not mask.any():
        return []

    # Fill the thick edge strokes and contour their outer boundaries. This is
    # much more stable for closed loops than trying to greedily walk edge pixels.
    labels, count = ndi.label(mask, structure=ndi.generate_binary_structure(2, 2))
    filled = np.zeros(mask.shape, dtype=bool)
    sizes = np.bincount(labels.ravel()) if count else np.array([0])
    for idx in range(1, count + 1):
        if sizes[idx] >= min_component_size:
            filled |= ndi.binary_fill_holes(labels == idx)
    if not filled.any():
        return []

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig = plt.figure()
    try:
        contour_set = plt.contour(filled.astype(float), levels=[0.5])
        raw_paths: list[np.ndarray] = []
        for level_segments in contour_set.allsegs:
            for vertices in level_segments:
                vertices = np.asarray(vertices, dtype=float)
                if vertices.shape[0] >= min_component_size:
                    raw_paths.append(vertices)
    finally:
        plt.close(fig)

    raw_paths.sort(key=lambda pts: pts.shape[0], reverse=True)
    polylines: list[np.ndarray] = []
    for polyline in raw_paths[:max_paths]:
        simplified = simplify_polyline(polyline, tolerance=simplify_tolerance)
        if simplified.shape[0] >= 2:
            polylines.append(simplified)
    return polylines


def polylines_to_svg(
    polylines: list[np.ndarray],
    *,
    width: int,
    height: int,
    stroke: str = "#111111",
    stroke_width: float = 1.6,
    background: str | None = "#ffffff",
) -> str:
    """Serialize polylines to a minimal SVG document."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    ]
    if background is not None:
        parts.append(f'<rect width="100%" height="100%" fill="{background}"/>')
    for points in polylines:
        if points.shape[0] < 2:
            continue
        commands = [f"M {points[0, 0]:.2f} {points[0, 1]:.2f}"]
        commands.extend(f"L {x:.2f} {y:.2f}" for x, y in points[1:])
        path = " ".join(commands)
        parts.append(
            f'<path d="{path}" fill="none" stroke="{stroke}" '
            f'stroke-width="{stroke_width:.2f}" stroke-linecap="round" stroke-linejoin="round"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def primitives_to_svg(
    primitive_paths: list[list[PathPrimitive]],
    *,
    width: int,
    height: int,
    stroke: str = "#111111",
    stroke_width: float = 1.6,
    background: str | None = "#ffffff",
) -> str:
    """Serialize fitted primitives to SVG paths."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
    ]
    if background is not None:
        parts.append(f'<rect width="100%" height="100%" fill="{background}"/>')
    for primitives in primitive_paths:
        path = primitives_to_svg_path(primitives)
        if not path:
            continue
        parts.append(
            f'<path d="{path}" fill="none" stroke="{stroke}" '
            f'stroke-width="{stroke_width:.2f}" stroke-linecap="round" stroke-linejoin="round"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def vdm_vectorize(
    image: np.ndarray,
    *,
    config: VectorizeConfig | None = None,
) -> tuple[str, list[np.ndarray], np.ndarray]:
    """Vectorize VDM edges into SVG polylines."""
    cfg = config or VectorizeConfig()
    mask = vdm_edge_mask(image, config=cfg)
    polylines = edge_mask_to_polylines(
        mask,
        min_component_size=cfg.min_component_size,
        simplify_tolerance=cfg.simplify_tolerance,
        max_paths=cfg.max_paths,
    )
    h, w = mask.shape
    svg = polylines_to_svg(
        polylines,
        width=w,
        height=h,
        stroke_width=cfg.stroke_width,
    )
    return svg, polylines, mask


def vdm_vectorize_primitives(
    image: np.ndarray,
    *,
    config: VectorizeConfig | None = None,
    fit_config: PrimitiveFitConfig | None = None,
) -> tuple[str, list[list[PathPrimitive]], list[np.ndarray], np.ndarray]:
    """Vectorize VDM edges into line/arc/quadratic SVG primitives."""
    cfg = config or VectorizeConfig()
    mask = vdm_edge_mask(image, config=cfg)
    polylines = edge_mask_to_polylines(
        mask,
        min_component_size=cfg.min_component_size,
        simplify_tolerance=cfg.simplify_tolerance,
        max_paths=cfg.max_paths,
    )
    primitive_paths = fit_primitives_for_polylines(polylines, config=fit_config)
    h, w = mask.shape
    svg = primitives_to_svg(
        primitive_paths,
        width=w,
        height=h,
        stroke_width=cfg.stroke_width,
    )
    return svg, primitive_paths, polylines, mask
