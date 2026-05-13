from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PathPrimitive:
    """A fitted vector primitive in SVG `(x, y)` coordinates."""

    kind: str
    points: tuple[tuple[float, float], ...]
    error: float


@dataclass(frozen=True)
class PrimitiveFitConfig:
    """Configuration for polyline-to-primitive fitting."""

    line_error: float = 1.5
    arc_error: float = 1.7
    bezier_error: float = 1.8
    cubic_error: float = 1.5
    min_points: int = 5
    min_arc_angle: float = 18.0
    split_error: float = 2.8
    max_depth: int = 12
    complexity_penalty: float = 0.12
    corner_angle_deg: float = 28.0
    circle_error: float = 1.6
    ellipse_error: float = 2.0
    polygon_error: float = 2.2
    closed_tolerance: float = 3.0
    simplify_polygon_tolerance: float = 5.0
    min_primitive_length: float = 5.0
    merge_collinear_angle_deg: float = 10.0
    arc_split_error: float = 2.2
    arc_split_min_turn_deg: float = 35.0
    prune_short_features: bool = True


@dataclass(frozen=True)
class ShapeFit:
    """A fitted closed shape primitive."""

    kind: str
    points: tuple[tuple[float, float], ...]
    error: float


def _line_error(points: np.ndarray) -> tuple[float, tuple[tuple[float, float], ...]]:
    start = points[0]
    end = points[-1]
    line = end - start
    denom = float(np.linalg.norm(line))
    if denom <= 1e-12:
        distances = np.linalg.norm(points - start, axis=1)
    else:
        rel = points - start
        cross = line[0] * rel[:, 1] - line[1] * rel[:, 0]
        distances = np.abs(cross / denom)
    return float(np.sqrt(np.mean(distances * distances))), (tuple(start), tuple(end))


def _fit_circle(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    x = points[:, 0]
    y = points[:, 1]
    a = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        cx, cy, c = np.linalg.lstsq(a, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None
    r2 = cx * cx + cy * cy + c
    if r2 <= 1e-12:
        return None
    center = np.array([cx, cy], dtype=float)
    return center, float(np.sqrt(r2))


def _circle_shape_error(points: np.ndarray) -> ShapeFit | None:
    fit = _fit_circle(points)
    if fit is None:
        return None
    center, radius = fit
    radii = np.linalg.norm(points - center, axis=1)
    error = float(np.sqrt(np.mean((radii - radius) ** 2)))
    return ShapeFit(
        "circle",
        (tuple(center), (float(radius), float(radius))),
        error,
    )


def _ellipse_shape_error(points: np.ndarray) -> ShapeFit | None:
    pts = np.asarray(points, dtype=float)
    center = np.mean(pts, axis=0)
    centered = pts - center
    if len(pts) < 6:
        return None
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    axes = centered @ vh.T
    rx = float(np.percentile(np.abs(axes[:, 0]), 95))
    ry = float(np.percentile(np.abs(axes[:, 1]), 95))
    if rx <= 1e-6 or ry <= 1e-6:
        return None
    normalized = np.sqrt((axes[:, 0] / rx) ** 2 + (axes[:, 1] / ry) ** 2)
    error = float(np.sqrt(np.mean((normalized - 1.0) ** 2)) * max(rx, ry))
    angle = float(np.rad2deg(np.arctan2(vh[0, 1], vh[0, 0])))
    return ShapeFit(
        "ellipse",
        (tuple(center), (rx, ry), (angle, 0.0)),
        error,
    )


def _arc_error(
    points: np.ndarray,
    *,
    min_arc_angle: float,
) -> tuple[float, tuple[tuple[float, float], ...]] | None:
    fit = _fit_circle(points)
    if fit is None:
        return None
    center, radius = fit
    rel = points - center
    radii = np.linalg.norm(rel, axis=1)
    radial_error = float(np.sqrt(np.mean((radii - radius) ** 2)))
    angles = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
    sweep = float(np.rad2deg(angles[-1] - angles[0]))
    if abs(sweep) < min_arc_angle or abs(sweep) > 340.0:
        return None
    start = points[0]
    end = points[-1]
    mid_angle = 0.5 * (angles[0] + angles[-1])
    mid = center + radius * np.array([np.cos(mid_angle), np.sin(mid_angle)])
    # Include sweep sign through a midpoint; SVG serialization can recover a
    # stable arc flag from start/mid/end.
    return radial_error, (tuple(start), tuple(mid), tuple(end), tuple(center), (radius, sweep))


def _quadratic_bezier(points: np.ndarray) -> tuple[float, tuple[tuple[float, float], ...]]:
    p0 = points[0]
    p2 = points[-1]
    n = len(points)
    t = np.linspace(0.0, 1.0, n)
    basis = 2.0 * (1.0 - t) * t
    rhs = points - ((1.0 - t) ** 2)[:, None] * p0 - (t**2)[:, None] * p2
    denom = float(np.sum(basis * basis))
    if denom <= 1e-12:
        p1 = 0.5 * (p0 + p2)
    else:
        p1 = np.sum(rhs * basis[:, None], axis=0) / denom
    fitted = ((1.0 - t) ** 2)[:, None] * p0 + basis[:, None] * p1 + (t**2)[:, None] * p2
    distances = np.linalg.norm(points - fitted, axis=1)
    return float(np.sqrt(np.mean(distances * distances))), (tuple(p0), tuple(p1), tuple(p2))


def _cubic_bezier(points: np.ndarray) -> tuple[float, tuple[tuple[float, float], ...]]:
    p0 = points[0]
    p3 = points[-1]
    n = len(points)
    t = np.linspace(0.0, 1.0, n)
    b0 = (1.0 - t) ** 3
    b1 = 3.0 * (1.0 - t) ** 2 * t
    b2 = 3.0 * (1.0 - t) * t**2
    b3 = t**3
    rhs = points - b0[:, None] * p0 - b3[:, None] * p3
    a = np.column_stack([b1, b2])
    try:
        controls_x = np.linalg.lstsq(a, rhs[:, 0], rcond=None)[0]
        controls_y = np.linalg.lstsq(a, rhs[:, 1], rcond=None)[0]
        p1 = np.array([controls_x[0], controls_y[0]], dtype=float)
        p2 = np.array([controls_x[1], controls_y[1]], dtype=float)
    except np.linalg.LinAlgError:
        chord = p3 - p0
        p1 = p0 + chord / 3.0
        p2 = p0 + 2.0 * chord / 3.0
    fitted = (
        b0[:, None] * p0
        + b1[:, None] * p1
        + b2[:, None] * p2
        + b3[:, None] * p3
    )
    distances = np.linalg.norm(points - fitted, axis=1)
    return float(np.sqrt(np.mean(distances * distances))), (tuple(p0), tuple(p1), tuple(p2), tuple(p3))


def curvature_values(points: np.ndarray) -> np.ndarray:
    """Return a simple discrete curvature score per point."""
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] < 3:
        return np.zeros(pts.shape[0], dtype=float)
    prev = pts[:-2]
    cur = pts[1:-1]
    nxt = pts[2:]
    v1 = cur - prev
    v2 = nxt - cur
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 1e-9) & (n2 > 1e-9)
    cosang = np.ones(len(cur), dtype=float)
    cosang[valid] = np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid])
    angles = np.zeros(len(cur), dtype=float)
    angles[valid] = np.arccos(np.clip(cosang[valid], -1.0, 1.0))
    out = np.zeros(pts.shape[0], dtype=float)
    out[1:-1] = angles
    return out


def signed_turn_angles(points: np.ndarray) -> np.ndarray:
    """Return signed local turn angles in radians."""
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] < 3:
        return np.zeros(pts.shape[0], dtype=float)
    v1 = pts[1:-1] - pts[:-2]
    v2 = pts[2:] - pts[1:-1]
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 1e-9) & (n2 > 1e-9)
    cross = np.zeros(len(v1), dtype=float)
    dot = np.ones(len(v1), dtype=float)
    cross[valid] = v1[valid, 0] * v2[valid, 1] - v1[valid, 1] * v2[valid, 0]
    dot[valid] = np.sum(v1[valid] * v2[valid], axis=1)
    turns = np.zeros(pts.shape[0], dtype=float)
    turns[1:-1] = np.arctan2(cross, dot)
    return turns


def _primitive_length(primitive: PathPrimitive) -> float:
    if primitive.kind == "line":
        a, b = np.asarray(primitive.points[0]), np.asarray(primitive.points[-1])
        return float(np.linalg.norm(b - a))
    if primitive.kind == "arc":
        *_, radius_sweep = primitive.points
        radius, sweep = radius_sweep
        return float(abs(np.deg2rad(float(sweep))) * float(radius))
    if primitive.kind == "quadratic":
        p0, p1, p2 = [np.asarray(p, dtype=float) for p in primitive.points]
        t = np.linspace(0, 1, 16)
        curve = ((1 - t) ** 2)[:, None] * p0 + (2 * (1 - t) * t)[:, None] * p1 + (t**2)[:, None] * p2
        return float(np.sum(np.linalg.norm(np.diff(curve, axis=0), axis=1)))
    if primitive.kind == "cubic":
        p0, p1, p2, p3 = [np.asarray(p, dtype=float) for p in primitive.points]
        t = np.linspace(0, 1, 24)
        curve = (
            ((1 - t) ** 3)[:, None] * p0
            + (3 * (1 - t) ** 2 * t)[:, None] * p1
            + (3 * (1 - t) * t**2)[:, None] * p2
            + (t**3)[:, None] * p3
        )
        return float(np.sum(np.linalg.norm(np.diff(curve, axis=0), axis=1)))
    if primitive.kind == "circle":
        _, radii = primitive.points[:2]
        return float(2.0 * np.pi * float(radii[0]))
    if primitive.kind == "ellipse":
        _, radii, _ = primitive.points[:3]
        rx, ry = float(radii[0]), float(radii[1])
        return float(np.pi * (3 * (rx + ry) - np.sqrt((3 * rx + ry) * (rx + 3 * ry))))
    return 0.0


def _line_direction(primitive: PathPrimitive) -> np.ndarray | None:
    if primitive.kind != "line":
        return None
    a = np.asarray(primitive.points[0], dtype=float)
    b = np.asarray(primitive.points[-1], dtype=float)
    v = b - a
    norm = float(np.linalg.norm(v))
    if norm <= 1e-9:
        return None
    return v / norm


def _line_angle_between(a: PathPrimitive, b: PathPrimitive) -> float:
    da = _line_direction(a)
    db = _line_direction(b)
    if da is None or db is None:
        return 180.0
    dot = abs(float(np.dot(da, db)))
    return float(np.rad2deg(np.arccos(np.clip(dot, -1.0, 1.0))))


def _closed_points(points: np.ndarray, tolerance: float) -> bool:
    pts = np.asarray(points, dtype=float)
    return pts.shape[0] >= 5 and float(np.linalg.norm(pts[0] - pts[-1])) <= float(tolerance)


def _rdp_indices(points: np.ndarray, tolerance: float) -> list[int]:
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] <= 2:
        return [0, pts.shape[0] - 1]
    start = pts[0]
    end = pts[-1]
    line = end - start
    denom = float(np.linalg.norm(line))
    if denom <= 1e-12:
        distances = np.linalg.norm(pts[1:-1] - start, axis=1)
    else:
        rel = pts[1:-1] - start
        cross = line[0] * rel[:, 1] - line[1] * rel[:, 0]
        distances = np.abs(cross / denom)
    if distances.size == 0:
        return [0, pts.shape[0] - 1]
    idx = int(np.argmax(distances)) + 1
    if float(distances[idx - 1]) <= tolerance:
        return [0, pts.shape[0] - 1]
    left = _rdp_indices(pts[: idx + 1], tolerance)
    right = _rdp_indices(pts[idx:], tolerance)
    return left[:-1] + [i + idx for i in right]


def _polygon_error(points: np.ndarray, vertices: np.ndarray) -> float:
    if len(vertices) < 3:
        return float("inf")
    closed = np.vstack([vertices, vertices[0]])
    dists = []
    for p in points:
        best = float("inf")
        for a, b in zip(closed[:-1], closed[1:]):
            ab = b - a
            denom = float(np.dot(ab, ab))
            if denom <= 1e-12:
                dist = float(np.linalg.norm(p - a))
            else:
                t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
                dist = float(np.linalg.norm(p - (a + t * ab)))
            best = min(best, dist)
        dists.append(best)
    return float(np.sqrt(np.mean(np.square(dists))))


def _classify_quadrilateral(vertices: np.ndarray) -> str:
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= 1e-6):
        return "quadrilateral"
    dirs = edges / lengths[:, None]
    cross02 = dirs[0, 0] * dirs[2, 1] - dirs[0, 1] * dirs[2, 0]
    cross13 = dirs[1, 0] * dirs[3, 1] - dirs[1, 1] * dirs[3, 0]
    parallel_02 = abs(float(cross02)) < 0.12
    parallel_13 = abs(float(cross13)) < 0.12
    right_angles = [
        abs(float(np.dot(dirs[i], dirs[(i + 1) % 4]))) < 0.16
        for i in range(4)
    ]
    equal_sides = float(np.max(lengths) / max(np.min(lengths), 1e-6)) < 1.18
    if parallel_02 and parallel_13 and all(right_angles):
        return "square" if equal_sides else "rectangle"
    if parallel_02 or parallel_13:
        return "trapezoid"
    return "quadrilateral"


def _polygon_shape(points: np.ndarray, config: PrimitiveFitConfig) -> ShapeFit | None:
    pts = np.asarray(points, dtype=float)
    if _closed_points(pts, config.closed_tolerance):
        pts = pts[:-1]
    if pts.shape[0] < 4:
        return None
    cyclic = np.vstack([pts, pts[0]])
    indices = _rdp_indices(cyclic, config.simplify_polygon_tolerance)
    vertices = cyclic[indices[:-1] if indices[-1] == len(cyclic) - 1 else indices]
    # Remove near-duplicate vertices after simplification.
    dedup = []
    for vertex in vertices:
        if not dedup or np.linalg.norm(vertex - dedup[-1]) > 1.5:
            dedup.append(vertex)
    vertices = np.asarray(dedup, dtype=float)
    if len(vertices) < 3:
        return None
    if len(vertices) > 8:
        return None
    error = _polygon_error(pts, vertices)
    if len(vertices) == 4:
        kind = _classify_quadrilateral(vertices)
    elif len(vertices) == 3:
        kind = "triangle"
    else:
        kind = "polygon"
    return ShapeFit(kind, tuple(tuple(v) for v in vertices), error)


def fit_closed_shape(
    points: np.ndarray,
    *,
    config: PrimitiveFitConfig | None = None,
) -> ShapeFit | None:
    """Fit circle/ellipse/polygon primitives to a closed contour."""
    cfg = config or PrimitiveFitConfig()
    pts = np.asarray(points, dtype=float)
    if not _closed_points(pts, cfg.closed_tolerance):
        return None
    pts = pts[:-1]
    candidates: list[tuple[float, ShapeFit]] = []
    polygon = _polygon_shape(pts, cfg)
    if polygon is not None and polygon.error <= cfg.polygon_error:
        # Hard corners are strong evidence for engineering-style polygonal
        # shapes, so prefer them over smooth conics when the fit is excellent.
        polygon_cost = polygon.error + cfg.complexity_penalty * len(polygon.points)
        if polygon.kind in {"triangle", "square", "rectangle", "trapezoid", "quadrilateral"} and polygon.error < 0.25:
            polygon_cost -= cfg.complexity_penalty * 4
        candidates.append((polygon_cost, polygon))
    circle = _circle_shape_error(pts)
    if circle is not None and circle.error <= cfg.circle_error:
        candidates.append((circle.error + cfg.complexity_penalty * 3, circle))
    ellipse = _ellipse_shape_error(pts)
    if ellipse is not None and ellipse.error <= cfg.ellipse_error:
        candidates.append((ellipse.error + cfg.complexity_penalty * 5, ellipse))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def _best_primitive(points: np.ndarray, config: PrimitiveFitConfig) -> PathPrimitive | None:
    line_error, line_points = _line_error(points)
    if line_error <= config.line_error:
        return PathPrimitive("line", line_points, line_error)
    candidates: list[tuple[float, PathPrimitive]] = [
        (
            line_error + config.complexity_penalty * 2,
            PathPrimitive("line", line_points, line_error),
        )
    ]
    if len(points) >= config.min_points:
        arc = _arc_error(points, min_arc_angle=config.min_arc_angle)
        if arc is not None:
            arc_error, arc_points = arc
            candidates.append(
                (
                    arc_error + config.complexity_penalty * 4,
                    PathPrimitive("arc", arc_points, arc_error),
                )
            )
        bezier_error, bezier_points = _quadratic_bezier(points)
        candidates.append(
            (
                bezier_error + config.complexity_penalty * 3,
                PathPrimitive("quadratic", bezier_points, bezier_error),
            )
        )
        cubic_error, cubic_points = _cubic_bezier(points)
        candidates.append(
            (
                cubic_error + config.complexity_penalty * 4,
                PathPrimitive("cubic", cubic_points, cubic_error),
            )
        )
    _, primitive = min(candidates, key=lambda item: item[0])
    if primitive.kind == "line" and primitive.error <= config.line_error:
        return primitive
    if primitive.kind == "arc" and primitive.error <= config.arc_error:
        return primitive
    if primitive.kind == "quadratic" and primitive.error <= config.bezier_error:
        return primitive
    if primitive.kind == "cubic" and primitive.error <= config.cubic_error:
        return primitive
    return None


def _arc_residual_split(points: np.ndarray, config: PrimitiveFitConfig) -> int | None:
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] < max(9, config.min_points * 2):
        return None
    turns = signed_turn_angles(pts)
    total_turn = float(np.rad2deg(np.sum(turns)))
    if abs(total_turn) < config.arc_split_min_turn_deg:
        return None
    fit = _fit_circle(pts)
    if fit is None:
        return None
    center, radius = fit
    radii = np.linalg.norm(pts - center, axis=1)
    residuals = np.abs(radii - radius)
    rms = float(np.sqrt(np.mean(residuals * residuals)))
    if rms <= config.arc_split_error:
        return None
    lo = max(3, pts.shape[0] // 8)
    hi = min(pts.shape[0] - 3, pts.shape[0] - pts.shape[0] // 8)
    if hi <= lo:
        return None
    split = int(np.argmax(residuals[lo:hi]) + lo)
    return split


def cleanup_primitives(
    primitives: list[PathPrimitive],
    *,
    config: PrimitiveFitConfig | None = None,
) -> list[PathPrimitive]:
    """Apply human-drawing priors: remove tiny pieces and merge long lines."""
    cfg = config or PrimitiveFitConfig()
    if not primitives:
        return []
    out: list[PathPrimitive] = []
    for primitive in primitives:
        length = _primitive_length(primitive)
        if (
            cfg.prune_short_features
            and length < cfg.min_primitive_length
            and primitive.kind in {"line", "quadratic", "arc"}
        ):
            if len(out) >= 1 and primitive.kind == "line":
                # Defer short line handling; it may be a small notch between two
                # larger collinear lines.
                out.append(primitive)
            continue
        out.append(primitive)

    changed = True
    while changed and len(out) >= 2:
        changed = False
        merged: list[PathPrimitive] = []
        idx = 0
        while idx < len(out):
            if idx + 1 < len(out) and out[idx].kind == "line" and out[idx + 1].kind == "line":
                angle = _line_angle_between(out[idx], out[idx + 1])
                gap = float(
                    np.linalg.norm(
                        np.asarray(out[idx].points[-1], dtype=float)
                        - np.asarray(out[idx + 1].points[0], dtype=float)
                    )
                )
                if angle <= cfg.merge_collinear_angle_deg and gap <= max(2.0, cfg.min_primitive_length):
                    start = out[idx].points[0]
                    end = out[idx + 1].points[-1]
                    merged.append(PathPrimitive("line", (start, end), max(out[idx].error, out[idx + 1].error)))
                    idx += 2
                    changed = True
                    continue
            if (
                idx + 2 < len(out)
                and out[idx].kind == "line"
                and out[idx + 1].kind == "line"
                and out[idx + 2].kind == "line"
                and _primitive_length(out[idx + 1]) < cfg.min_primitive_length
                and _line_angle_between(out[idx], out[idx + 2]) <= cfg.merge_collinear_angle_deg
            ):
                merged.append(
                    PathPrimitive(
                        "line",
                        (out[idx].points[0], out[idx + 2].points[-1]),
                        max(out[idx].error, out[idx + 2].error),
                    )
                )
                idx += 3
                changed = True
                continue
            merged.append(out[idx])
            idx += 1
        out = merged
    return out


def fit_polyline_primitives(
    points: np.ndarray,
    *,
    config: PrimitiveFitConfig | None = None,
    _depth: int = 0,
) -> list[PathPrimitive]:
    """Recursively approximate a polyline with line/arc/quadratic primitives."""
    cfg = config or PrimitiveFitConfig()
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] < 2:
        return []
    shape = fit_closed_shape(pts, config=cfg)
    if shape is not None:
        if shape.kind in {"circle", "ellipse"}:
            return [PathPrimitive(shape.kind, shape.points, shape.error)]
        vertices = np.asarray(shape.points, dtype=float)
        closed_vertices = np.vstack([vertices, vertices[0]])
        return [
            PathPrimitive("line", (tuple(a), tuple(b)), shape.error)
            for a, b in zip(closed_vertices[:-1], closed_vertices[1:])
        ]

    curvature = curvature_values(pts)
    if pts.shape[0] > 8:
        corner_idx = int(np.argmax(curvature))
        corner_angle = float(np.rad2deg(curvature[corner_idx]))
        if (
            corner_angle >= cfg.corner_angle_deg
            and 2 <= corner_idx <= pts.shape[0] - 3
            and _depth < cfg.max_depth
        ):
            left = fit_polyline_primitives(pts[: corner_idx + 1], config=cfg, _depth=_depth + 1)
            right = fit_polyline_primitives(pts[corner_idx:], config=cfg, _depth=_depth + 1)
            return cleanup_primitives(left + right, config=cfg) if _depth == 0 else left + right
    arc_split = _arc_residual_split(pts, cfg)
    if arc_split is not None and _depth < cfg.max_depth:
        left = fit_polyline_primitives(pts[: arc_split + 1], config=cfg, _depth=_depth + 1)
        right = fit_polyline_primitives(pts[arc_split:], config=cfg, _depth=_depth + 1)
        return cleanup_primitives(left + right, config=cfg) if _depth == 0 else left + right
    primitive = _best_primitive(pts, cfg)
    if primitive is not None or _depth >= cfg.max_depth or pts.shape[0] <= 3:
        if primitive is not None:
            primitives = [primitive]
            return cleanup_primitives(primitives, config=cfg) if _depth == 0 else primitives
        line_error, line_points = _line_error(pts)
        primitives = [PathPrimitive("line", line_points, line_error)]
        return cleanup_primitives(primitives, config=cfg) if _depth == 0 else primitives

    start = pts[0]
    end = pts[-1]
    line = end - start
    denom = float(np.linalg.norm(line))
    if denom <= 1e-12:
        distances = np.linalg.norm(pts - start, axis=1)
    else:
        rel = pts - start
        cross = line[0] * rel[:, 1] - line[1] * rel[:, 0]
        distances = np.abs(cross / denom)
    split = int(np.argmax(distances))
    if split <= 1 or split >= pts.shape[0] - 2 or float(distances[split]) < cfg.split_error:
        split = pts.shape[0] // 2
    left = fit_polyline_primitives(pts[: split + 1], config=cfg, _depth=_depth + 1)
    right = fit_polyline_primitives(pts[split:], config=cfg, _depth=_depth + 1)
    primitives = left + right
    return cleanup_primitives(primitives, config=cfg) if _depth == 0 else primitives


def primitives_to_svg_path(primitives: list[PathPrimitive]) -> str:
    """Serialize connected primitives as one SVG path command string."""
    if not primitives:
        return ""
    first = primitives[0].points[0]
    commands = [f"M {first[0]:.2f} {first[1]:.2f}"]
    current = np.asarray(first, dtype=float)
    for primitive in primitives:
        if primitive.kind == "line":
            end = primitive.points[-1]
            commands.append(f"L {end[0]:.2f} {end[1]:.2f}")
            current = np.asarray(end, dtype=float)
        elif primitive.kind == "quadratic":
            _, control, end = primitive.points
            commands.append(f"Q {control[0]:.2f} {control[1]:.2f} {end[0]:.2f} {end[1]:.2f}")
            current = np.asarray(end, dtype=float)
        elif primitive.kind == "cubic":
            _, c1, c2, end = primitive.points
            commands.append(
                f"C {c1[0]:.2f} {c1[1]:.2f} {c2[0]:.2f} {c2[1]:.2f} "
                f"{end[0]:.2f} {end[1]:.2f}"
            )
            current = np.asarray(end, dtype=float)
        elif primitive.kind == "arc":
            start, mid, end, center, radius_sweep = primitive.points
            radius, sweep = radius_sweep
            large_arc = 1 if abs(float(sweep)) > 180.0 else 0
            sweep_flag = 1 if float(sweep) >= 0.0 else 0
            if np.linalg.norm(current - np.asarray(start, dtype=float)) > 2.0:
                commands.append(f"L {start[0]:.2f} {start[1]:.2f}")
            commands.append(
                f"A {float(radius):.2f} {float(radius):.2f} 0 {large_arc} {sweep_flag} "
                f"{end[0]:.2f} {end[1]:.2f}"
            )
            current = np.asarray(end, dtype=float)
        elif primitive.kind == "circle":
            center, radii = primitive.points[:2]
            radius = float(radii[0])
            cx, cy = center
            commands.append(
                f"M {cx + radius:.2f} {cy:.2f} "
                f"A {radius:.2f} {radius:.2f} 0 1 0 {cx - radius:.2f} {cy:.2f} "
                f"A {radius:.2f} {radius:.2f} 0 1 0 {cx + radius:.2f} {cy:.2f}"
            )
            current = np.asarray((cx + radius, cy), dtype=float)
        elif primitive.kind == "ellipse":
            center, radii, angle_pair = primitive.points[:3]
            cx, cy = center
            rx, ry = radii
            angle = float(angle_pair[0])
            commands.append(
                f"M {cx + rx:.2f} {cy:.2f} "
                f"A {rx:.2f} {ry:.2f} {angle:.2f} 1 0 {cx - rx:.2f} {cy:.2f} "
                f"A {rx:.2f} {ry:.2f} {angle:.2f} 1 0 {cx + rx:.2f} {cy:.2f}"
            )
            current = np.asarray((cx + rx, cy), dtype=float)
        else:
            end = primitive.points[-1]
            commands.append(f"L {end[0]:.2f} {end[1]:.2f}")
            current = np.asarray(end, dtype=float)
    return " ".join(commands)


def fit_primitives_for_polylines(
    polylines: list[np.ndarray],
    *,
    config: PrimitiveFitConfig | None = None,
) -> list[list[PathPrimitive]]:
    """Fit primitives for multiple polylines."""
    cfg = config or PrimitiveFitConfig()
    return [fit_polyline_primitives(polyline, config=cfg) for polyline in polylines]
