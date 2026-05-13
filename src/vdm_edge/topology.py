from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegionStats:
    label: int
    area: int
    centroid_y: float
    centroid_x: float
    mean_intensity: float


@dataclass(frozen=True)
class RegionEdge:
    a: int
    b: int
    length: int
    mean_boundary: float
    min_boundary: float


@dataclass(frozen=True)
class ScaleTopology:
    level: int
    labels: np.ndarray
    edges: tuple[RegionEdge, ...]
    stats: tuple[RegionStats, ...]


@dataclass(frozen=True)
class MultiscaleTopology:
    levels: tuple[ScaleTopology, ...]
    hierarchy: dict[tuple[int, int], int]
    supported_edges: dict[tuple[int, int, int], bool]


class _UnionFind:
    def __init__(self, labels: np.ndarray):
        unique = [int(x) for x in np.unique(labels) if x != 0]
        self.parent = {x: x for x in unique}

    def find(self, x: int) -> int:
        parent = self.parent.setdefault(x, x)
        if parent != x:
            self.parent[x] = self.find(parent)
        return self.parent[x]

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def region_stats(image: np.ndarray, labels: np.ndarray) -> list[RegionStats]:
    """Compute simple per-region statistics."""
    img = np.asarray(image, dtype=float)
    lab = np.asarray(labels)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    if lab.ndim != 2:
        raise ValueError("labels must be 2D")
    if img.shape != lab.shape:
        raise ValueError("image and labels must have matching spatial shape")

    stats: list[RegionStats] = []
    for label in np.unique(lab):
        if label == 0:
            continue
        mask = lab == label
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            continue
        stats.append(
            RegionStats(
                label=int(label),
                area=int(ys.size),
                centroid_y=float(np.mean(ys)),
                centroid_x=float(np.mean(xs)),
                mean_intensity=float(np.mean(img[mask])),
            )
        )
    return stats


def _add_edge(
    records: dict[tuple[int, int], list[float]],
    a: np.ndarray,
    b: np.ndarray,
    boundary: np.ndarray,
) -> None:
    mask = (a != b) & (a != 0) & (b != 0)
    if not mask.any():
        return
    pairs = np.column_stack([a[mask], b[mask]]).astype(int)
    values = boundary[mask]
    for (la, lb), value in zip(pairs, values):
        key = tuple(sorted((int(la), int(lb))))
        records.setdefault(key, []).append(float(value))


def region_adjacency(labels: np.ndarray, edge_confidence: np.ndarray | None = None) -> list[RegionEdge]:
    """Build a 4-neighbor region adjacency list with boundary strengths."""
    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError("labels must be 2D")
    if lab.size == 0:
        return []
    if edge_confidence is None:
        edge = np.zeros(lab.shape, dtype=float)
    else:
        edge = np.asarray(edge_confidence, dtype=float)
        if edge.shape != lab.shape:
            raise ValueError("edge_confidence shape must match labels")

    records: dict[tuple[int, int], list[float]] = {}
    vertical_boundary = 0.5 * (edge[1:, :] + edge[:-1, :])
    horizontal_boundary = 0.5 * (edge[:, 1:] + edge[:, :-1])
    _add_edge(records, lab[1:, :], lab[:-1, :], vertical_boundary)
    _add_edge(records, lab[:, 1:], lab[:, :-1], horizontal_boundary)

    edges = [
        RegionEdge(
            a=a,
            b=b,
            length=len(values),
            mean_boundary=float(np.mean(values)),
            min_boundary=float(np.min(values)),
        )
        for (a, b), values in records.items()
    ]
    edges.sort(key=lambda item: (item.mean_boundary, item.a, item.b))
    return edges


def renumber_labels(labels: np.ndarray) -> np.ndarray:
    """Renumber labels into compact positive IDs, preserving 0 as background."""
    lab = np.asarray(labels)
    out = np.zeros(lab.shape, dtype=np.int32)
    next_id = 1
    for label in np.unique(lab):
        if label == 0:
            continue
        out[lab == label] = next_id
        next_id += 1
    return out


def fill_unlabeled_nearest(labels: np.ndarray) -> np.ndarray:
    """Assign zero-valued pixels to the nearest nonzero region."""
    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError("labels must be 2D")
    if lab.size == 0:
        return lab.astype(np.int32, copy=True)
    if not np.any(lab == 0) or not np.any(lab != 0):
        return lab.astype(np.int32, copy=True)
    _, indices = ndi_distance_to_nonzero(lab)
    filled = lab.copy()
    zero = lab == 0
    filled[zero] = lab[indices[0][zero], indices[1][zero]]
    return filled.astype(np.int32, copy=False)


def ndi_distance_to_nonzero(labels: np.ndarray):
    from scipy import ndimage as ndi

    zero = np.asarray(labels) == 0
    return ndi.distance_transform_edt(zero, return_indices=True)


def merge_weak_boundaries(
    labels: np.ndarray,
    edge_confidence: np.ndarray,
    *,
    threshold: float = 0.32,
    min_boundary_length: int = 4,
) -> np.ndarray:
    """Merge adjacent regions whose shared boundary is weak."""
    lab = fill_unlabeled_nearest(labels)
    edge_confidence = np.asarray(edge_confidence, dtype=float)
    if edge_confidence.shape != lab.shape:
        raise ValueError("edge_confidence shape must match labels")
    uf = _UnionFind(lab)
    for edge in region_adjacency(lab, edge_confidence):
        if edge.length >= min_boundary_length and edge.mean_boundary <= threshold:
            uf.union(edge.a, edge.b)

    merged = np.zeros(lab.shape, dtype=np.int32)
    for label in np.unique(lab):
        if label == 0:
            continue
        merged[lab == label] = uf.find(int(label))
    return renumber_labels(merged)


def hierarchy_from_levels(levels: list[np.ndarray]) -> dict[tuple[int, int], int]:
    """Map `(level_index, child_label)` to parent label from the previous level."""
    hierarchy: dict[tuple[int, int], int] = {}
    for level_idx in range(1, len(levels)):
        parent = np.asarray(levels[level_idx - 1])
        child = np.asarray(levels[level_idx])
        if parent.shape != child.shape:
            raise ValueError("all hierarchy levels must have matching shapes")
        for label in np.unique(child):
            if label == 0:
                continue
            parent_values = parent[child == label]
            parent_values = parent_values[parent_values != 0]
            if parent_values.size == 0:
                hierarchy[(level_idx, int(label))] = 0
            else:
                values, counts = np.unique(parent_values, return_counts=True)
                hierarchy[(level_idx, int(label))] = int(values[np.argmax(counts)])
    return hierarchy


def labels_from_edge_levels(
    edge_levels: list[np.ndarray],
    *,
    barriers: tuple[float, ...] = (0.42, 0.38, 0.34),
    min_size: int = 40,
) -> list[np.ndarray]:
    """Convert edge levels into filled labels for each scale."""
    from .segmentation import barrier_segments

    labels: list[np.ndarray] = []
    if not edge_levels:
        return labels
    for idx, edge in enumerate(edge_levels):
        barrier = barriers[min(idx, len(barriers) - 1)]
        lab = barrier_segments(edge, barrier=barrier, min_size=min_size)
        labels.append(fill_unlabeled_nearest(lab))
    return labels


def multiscale_topology(
    image: np.ndarray,
    edge_levels: list[np.ndarray],
    *,
    barriers: tuple[float, ...] = (0.42, 0.38, 0.34),
    min_size: int = 40,
    support_threshold: float = 0.30,
) -> MultiscaleTopology:
    """Build topology graphs for each VDM scale and parent-child support."""
    if not edge_levels:
        return MultiscaleTopology(levels=(), hierarchy={}, supported_edges={})
    labels = labels_from_edge_levels(edge_levels, barriers=barriers, min_size=min_size)
    hierarchy = hierarchy_from_levels(labels)
    topologies: list[ScaleTopology] = []
    for idx, lab in enumerate(labels):
        edge = edge_levels[min(idx, len(edge_levels) - 1)]
        topologies.append(
            ScaleTopology(
                level=idx,
                labels=lab,
                edges=tuple(region_adjacency(lab, edge)),
                stats=tuple(region_stats(image, lab)),
            )
        )

    supported: dict[tuple[int, int, int], bool] = {}
    for level_idx in range(1, len(topologies)):
        parent_edges = {
            tuple(sorted((edge.a, edge.b)))
            for edge in topologies[level_idx - 1].edges
            if edge.mean_boundary >= support_threshold
        }
        for edge in topologies[level_idx].edges:
            pa = hierarchy.get((level_idx, edge.a), 0)
            pb = hierarchy.get((level_idx, edge.b), 0)
            parent_pair = tuple(sorted((pa, pb)))
            supported[(level_idx, edge.a, edge.b)] = (
                pa != 0 and pb != 0 and pa != pb and parent_pair in parent_edges
            )
    return MultiscaleTopology(
        levels=tuple(topologies),
        hierarchy=hierarchy,
        supported_edges=supported,
    )


def merge_with_multiscale_support(
    fine_labels: np.ndarray,
    fine_edge: np.ndarray,
    topology: MultiscaleTopology,
    *,
    level: int,
    weak_threshold: float = 0.32,
    min_boundary_length: int = 4,
) -> np.ndarray:
    """Merge weak fine-scale edges unless they are supported by coarser topology."""
    lab = fill_unlabeled_nearest(fine_labels)
    fine_edge = np.asarray(fine_edge, dtype=float)
    if fine_edge.shape != lab.shape:
        raise ValueError("fine_edge shape must match fine_labels")
    uf = _UnionFind(lab)
    for edge in region_adjacency(lab, fine_edge):
        key = (level, edge.a, edge.b)
        reverse_key = (level, edge.b, edge.a)
        supported = topology.supported_edges.get(key, topology.supported_edges.get(reverse_key, False))
        if (
            not supported
            and edge.length >= min_boundary_length
            and edge.mean_boundary <= weak_threshold
        ):
            uf.union(edge.a, edge.b)

    merged = np.zeros(lab.shape, dtype=np.int32)
    for label in np.unique(lab):
        if label == 0:
            continue
        merged[lab == label] = uf.find(int(label))
    return renumber_labels(merged)
