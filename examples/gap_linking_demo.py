from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vdm_edge import link_edge_gaps, overlay_contour


def make_broken_edges() -> tuple[np.ndarray, np.ndarray]:
    image = np.zeros((96, 150), dtype=float)
    edge = np.zeros_like(image, dtype=bool)

    x1 = np.arange(18, 66)
    y1 = np.round(34 + 0.16 * (x1 - 18)).astype(int)
    edge[y1, x1] = True

    x2 = np.arange(75, 128)
    y2 = np.round(34 + 0.16 * (x2 - 18)).astype(int)
    edge[y2, x2] = True

    x3 = np.arange(18, 58)
    y3 = np.round(70 - 0.08 * (x3 - 18)).astype(int)
    edge[y3, x3] = True

    x4 = np.arange(83, 128)
    y4 = np.round(46 + 0.32 * (x4 - 83)).astype(int)
    edge[y4, x4] = True

    image += 0.08
    image[edge] = 0.95
    confidence = np.zeros_like(image)
    confidence[edge] = 1.0
    confidence[38:45, 66:76] = 0.18
    return image, confidence


def main() -> None:
    image, confidence = make_broken_edges()
    edge = confidence > 0.5
    linked, links = link_edge_gaps(
        edge,
        confidence,
        max_gap=12,
        angle_tolerance_deg=28,
        min_support=0.0,
        return_links=True,
    )

    bridge = linked & ~edge
    overlay_before = overlay_contour(image, edge, color=(1.0, 0.72, 0.05), alpha=0.9)
    overlay_after = overlay_contour(image, linked, color=(0.0, 1.0, 0.35), alpha=0.9)
    overlay_bridge = overlay_contour(overlay_after, bridge, color=(1.0, 0.1, 0.1), alpha=0.95)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)
    panels = [
        ("broken local edges", overlay_before),
        (f"gap linking ({len(links)} bridge)", overlay_bridge),
        ("linked mask", linked.astype(float)),
    ]
    for ax, (title, data) in zip(axes, panels):
        ax.imshow(data, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_axis_off()

    out = Path("assets/gap_linking_demo.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}; links={len(links)}")


if __name__ == "__main__":
    main()
