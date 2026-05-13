from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class EdgeGapLink:
    """A proposed short bridge between two edge endpoints."""

    start: tuple[int, int]
    end: tuple[int, int]
    distance: float
    alignment: float
    support: float
    score: float


def _bresenham_line(start: tuple[int, int], end: tuple[int, int]) -> np.ndarray:
    y0, x0 = start
    y1, x1 = end
    dy = abs(y1 - y0)
    dx = abs(x1 - x0)
    sy = 1 if y0 < y1 else -1
    sx = 1 if x0 < x1 else -1
    err = dx - dy
    y, x = y0, x0
    points: list[tuple[int, int]] = []
    while True:
        points.append((y, x))
        if y == y1 and x == x1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return np.asarray(points, dtype=int)


def _curve_bridge(
    start: tuple[int, int],
    end: tuple[int, int],
    start_tangent: np.ndarray,
    end_tangent: np.ndarray,
    *,
    samples: int,
    shape: tuple[int, int],
) -> np.ndarray:
    p0 = np.asarray(start, dtype=float)
    p1 = np.asarray(end, dtype=float)
    distance = float(np.linalg.norm(p1 - p0))
    m0 = np.asarray(start_tangent, dtype=float) * distance * 0.5
    m1 = -np.asarray(end_tangent, dtype=float) * distance * 0.5
    ts = np.linspace(0.0, 1.0, max(2, int(samples)))
    points: list[tuple[int, int]] = []
    h, w = shape
    for t in ts:
        h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
        h10 = t**3 - 2.0 * t**2 + t
        h01 = -2.0 * t**3 + 3.0 * t**2
        h11 = t**3 - t**2
        p = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
        y = int(np.clip(round(float(p[0])), 0, h - 1))
        x = int(np.clip(round(float(p[1])), 0, w - 1))
        if not points or points[-1] != (y, x):
            points.append((y, x))

    dense: list[tuple[int, int]] = []
    for a, b in zip(points, points[1:]):
        segment = _bresenham_line(a, b)
        for y, x in segment:
            item = (int(y), int(x))
            if not dense or dense[-1] != item:
                dense.append(item)
    if not dense:
        dense = points
    return np.asarray(dense, dtype=int)


def edge_endpoints(edge_mask: np.ndarray, *, tangent_radius: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return endpoint coordinates and outward tangent vectors.

    Coordinates and tangent vectors are both in `(row, col)` order.
    """
    edge = np.asarray(edge_mask, dtype=bool)
    if edge.ndim != 2:
        raise ValueError("edge_mask must be a 2D array")
    kernel = np.ones((3, 3), dtype=int)
    kernel[1, 1] = 0
    neighbor_count = ndi.convolve(edge.astype(int), kernel, mode="constant", cval=0)
    endpoints = np.argwhere(edge & (neighbor_count == 1))
    tangents = np.zeros((len(endpoints), 2), dtype=float)
    h, w = edge.shape
    radius = max(1, int(tangent_radius))
    for idx, (y, x) in enumerate(endpoints):
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        x0 = max(0, x - radius)
        x1 = min(w, x + radius + 1)
        patch = edge[y0:y1, x0:x1]
        local = np.argwhere(patch)
        local = local + np.array([y0, x0])
        local = local[(local[:, 0] != y) | (local[:, 1] != x)]
        if len(local) == 0:
            continue
        direction = np.array([y, x], dtype=float) - np.mean(local.astype(float), axis=0)
        norm = float(np.linalg.norm(direction))
        if norm > 0.0:
            tangents[idx] = direction / norm
    return endpoints, tangents


def link_edge_gaps(
    edge_mask: np.ndarray,
    confidence: np.ndarray | None = None,
    *,
    max_gap: int = 8,
    angle_tolerance_deg: float = 30.0,
    min_support: float = 0.0,
    support_weight: float = 0.35,
    tangent_radius: int = 3,
    bridge: str = "line",
    max_candidates: int = 4096,
    max_links: int | None = None,
    return_links: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[EdgeGapLink]]:
    """Bridge short edge gaps whose endpoints have compatible tangents.

    This is a local topology repair step for thinned contours. It links only
    disconnected components, and it rejects bridges that cross existing edge
    pixels between the two endpoints.
    """
    edge = np.asarray(edge_mask, dtype=bool)
    if edge.ndim != 2:
        raise ValueError("edge_mask must be a 2D array")
    if max_gap <= 1 or not edge.any():
        linked = edge.copy()
        return (linked, []) if return_links else linked

    conf = None if confidence is None else np.asarray(confidence, dtype=float)
    if conf is not None and conf.shape != edge.shape:
        raise ValueError("confidence shape must match edge_mask")

    endpoints, tangents = edge_endpoints(edge, tangent_radius=tangent_radius)
    if len(endpoints) < 2:
        linked = edge.copy()
        return (linked, []) if return_links else linked

    labels, _ = ndi.label(edge, structure=ndi.generate_binary_structure(2, 2))
    endpoint_labels = labels[endpoints[:, 0], endpoints[:, 1]]
    cos_tol = float(np.cos(np.deg2rad(angle_tolerance_deg)))
    max_gap_f = float(max_gap)
    candidates: list[tuple[float, int, int, EdgeGapLink, np.ndarray]] = []
    tree = cKDTree(endpoints.astype(float))
    pairs = sorted(
        tree.query_pairs(r=max_gap_f),
        key=lambda pair: float(np.sum((endpoints[pair[0]] - endpoints[pair[1]]) ** 2)),
    )
    if max_candidates is not None and max_candidates > 0:
        pairs = pairs[: int(max_candidates)]

    for i, j in pairs:
        pi = endpoints[i]
        ti = tangents[i]
        if np.linalg.norm(ti) <= 0.0:
            continue
        if endpoint_labels[i] == endpoint_labels[j]:
            continue
        pj = endpoints[j]
        tj = tangents[j]
        if np.linalg.norm(tj) <= 0.0:
            continue
        delta = pj - pi
        distance = float(np.linalg.norm(delta))
        if distance <= 1.0:
            continue
        direction = delta / distance
        align_i = float(np.dot(direction, ti))
        align_j = float(np.dot(-direction, tj))
        alignment = min(align_i, align_j)
        if alignment < cos_tol:
            continue
        if bridge.lower() in {"curve", "curved", "hermite"}:
            line = _curve_bridge(
                tuple(pi),
                tuple(pj),
                ti,
                tj,
                samples=max(8, int(np.ceil(distance * 2.0))),
                shape=edge.shape,
            )
        elif bridge.lower() == "line":
            line = _bresenham_line(tuple(pi), tuple(pj))
        else:
            raise ValueError("bridge must be 'line' or 'curve'")
        inner = line[1:-1]
        if len(inner) and edge[inner[:, 0], inner[:, 1]].any():
            continue
        if conf is None or len(inner) == 0:
            support = 1.0
        else:
            support = float(np.mean(np.clip(conf[inner[:, 0], inner[:, 1]], 0.0, 1.0)))
            if support < min_support:
                continue
        score = distance / max_gap_f + (1.0 - alignment) - support_weight * support
        link = EdgeGapLink(
            start=tuple(int(v) for v in pi),
            end=tuple(int(v) for v in pj),
            distance=distance,
            alignment=alignment,
            support=support,
            score=score,
        )
        candidates.append((score, i, j, link, line))

    linked = edge.copy()
    chosen: list[EdgeGapLink] = []
    used: set[int] = set()
    for _, i, j, link, line in sorted(candidates, key=lambda item: item[0]):
        if i in used or j in used:
            continue
        linked[line[:, 0], line[:, 1]] = True
        chosen.append(link)
        used.add(i)
        used.add(j)
        if max_links is not None and len(chosen) >= int(max_links):
            break

    return (linked, chosen) if return_links else linked
