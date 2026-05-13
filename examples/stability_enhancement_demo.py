from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vdm_edge import (
    TemporalContourStabilizer,
    confidence_colored_overlay,
    contour_quality_scores,
    edge_persistence_map,
    filter_edge_components,
    link_edge_gaps,
    multiscale_vdm_edges,
)


def synthetic_scene() -> np.ndarray:
    yy, xx = np.indices((110, 160))
    image = 0.10 + 0.18 * xx / xx.max() + 0.08 * np.sin(xx / 7.0)
    body = ((xx - 72) / 38.0) ** 2 + ((yy - 54) / 28.0) ** 2 < 1.0
    head = (xx - 112) ** 2 + (yy - 38) ** 2 < 16**2
    arm = np.abs((yy - 72) - 0.32 * (xx - 40)) < 4
    image[body] = 0.68
    image[head] = 0.82
    image[arm & (xx > 28) & (xx < 120)] = 0.58
    image += 0.05 * np.sin((xx + yy) / 3.0)
    return np.clip(image, 0.0, 1.0)


def main() -> None:
    image = synthetic_scene()
    fused, _, levels = multiscale_vdm_edges(image)
    persistence = edge_persistence_map(levels, thresholds=(0.55, 0.48, 0.42), tolerance=1)

    raw = fused > 0.34
    noisy = raw.copy()
    noisy[8, 12:15] = True
    noisy[95, 128:130] = True
    noisy[54:58, 111:116] = False

    filtered = filter_edge_components(noisy, min_size=16)
    linked, links = link_edge_gaps(
        filtered,
        fused,
        max_gap=8,
        angle_tolerance_deg=35,
        return_links=True,
    )

    stabilizer = TemporalContourStabilizer(response_decay=0.70, edge_decay=0.80, low=0.24, high=0.42)
    _, stable1 = stabilizer.update(fused, filtered)
    drop = filtered.copy()
    drop[40:68, 105:120] = False
    _, stable2 = stabilizer.update(fused * 0.55, drop)

    quality = contour_quality_scores(linked, fused, persistence, min_size=16)
    quality_mask = np.zeros_like(linked)
    labels = np.zeros_like(linked, dtype=int)
    from scipy import ndimage as ndi

    labels, _ = ndi.label(linked)
    for item in quality[:6]:
        quality_mask |= labels == item.label

    colored = confidence_colored_overlay(image, quality_mask, fused, persistence=persistence)

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    panels = [
        ("raw contour + specks", noisy.astype(float), "gray"),
        (f"filtered + linked ({len(links)} bridge)", linked.astype(float), "gray"),
        ("scale persistence", persistence, "viridis"),
        ("temporal stable after dropout", stable2.astype(float), "gray"),
        (f"top quality contours ({len(quality)})", colored, None),
        ("VDM fused confidence", fused, "magma"),
    ]
    for ax, (title, data, cmap) in zip(axes.ravel(), panels):
        ax.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_axis_off()

    out = Path("assets/stability_enhancement_demo.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}; quality_components={len(quality)}")


if __name__ == "__main__":
    main()
