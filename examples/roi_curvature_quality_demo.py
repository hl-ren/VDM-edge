from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from vdm_edge import (
    TemporalContourStabilizer,
    adaptive_roi_mask,
    confidence_colored_overlay,
    contour_quality_scores,
    link_edge_gaps,
    roi_bounds,
    vdm_contour_overlay_roi,
)


def synthetic_frame() -> tuple[np.ndarray, np.ndarray]:
    frame = np.zeros((120, 180), dtype=float)
    yy, xx = np.indices(frame.shape)
    frame += 0.10 + 0.12 * xx / xx.max()
    tracked = ((xx - 92) / 30.0) ** 2 + ((yy - 58) / 22.0) ** 2 < 1.0
    frame[tracked] = 0.78
    frame[22:38, 22:42] = 0.86
    previous = ndi.binary_dilation(tracked, iterations=1) ^ ndi.binary_erosion(tracked, iterations=1)
    return frame, previous


def broken_curve(shape: tuple[int, int]) -> np.ndarray:
    edge = np.zeros(shape, dtype=bool)
    edge[82, 32:56] = True
    edge[74, 67:92] = True
    edge[86:103, 126] = True
    edge[16, 140:144] = True
    return edge


def main() -> None:
    frame, previous = synthetic_frame()
    roi = adaptive_roi_mask(frame.shape, previous_contour=previous, padding=12)
    overlay_roi, confidence_roi, contour_roi = vdm_contour_overlay_roi(
        frame,
        roi,
        padding=3,
        sigma=0.7,
        alpha=0.35,
        low=0.38,
        high=0.58,
        contour_width=0,
        thin=True,
        min_component_size=8,
        color_by_confidence=True,
    )

    edge = broken_curve(frame.shape)
    linked, links = link_edge_gaps(
        edge,
        confidence_roi,
        max_gap=16,
        angle_tolerance_deg=42,
        bridge="curve",
        return_links=True,
    )
    bridge = linked & ~edge

    stabilizer = TemporalContourStabilizer(response_decay=0.70, edge_decay=0.78, low=0.20, high=0.45)
    stabilizer.update(confidence_roi, contour_roi | linked)
    dropout = (contour_roi | linked).copy()
    dropout[70:88, 55:74] = False
    smoothed, aged = stabilizer.update(confidence_roi * 0.55, dropout)

    qualities = contour_quality_scores(aged, smoothed, min_size=8)
    labels, _ = ndi.label(aged)
    quality_mask = np.zeros_like(aged)
    for item in qualities[:4]:
        quality_mask |= labels == item.label
    colored = confidence_colored_overlay(frame, quality_mask, smoothed, bridge_mask=bridge)

    roi_box = np.zeros_like(frame, dtype=bool)
    bounds = roi_bounds(roi)
    if bounds is not None:
        ys, xs = bounds
        roi_box[ys.start : ys.stop, xs.start] = True
        roi_box[ys.start : ys.stop, xs.stop - 1] = True
        roi_box[ys.start, xs.start : xs.stop] = True
        roi_box[ys.stop - 1, xs.start : xs.stop] = True
    roi_view = confidence_colored_overlay(frame, roi_box | contour_roi, confidence_roi)

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    panels = [
        ("adaptive ROI overlay", roi_view),
        ("ROI-only VDM output", overlay_roi),
        (f"curved bridge ({len(links)} link)", confidence_colored_overlay(frame, linked, confidence_roi, bridge_mask=bridge)),
        ("edge aging after dropout", aged.astype(float)),
        (f"quality-ranked contours ({len(qualities)})", colored),
        ("smoothed confidence", smoothed),
    ]
    for ax, (title, data) in zip(axes.ravel(), panels):
        ax.imshow(data, cmap=None if data.ndim == 3 else "magma", vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_axis_off()

    out = Path("assets/roi_curvature_quality_demo.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}; links={len(links)}; quality_components={len(qualities)}")


if __name__ == "__main__":
    main()
