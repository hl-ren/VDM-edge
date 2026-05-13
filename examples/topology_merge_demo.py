from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from vdm_edge import (
    MultiscaleEdgeConfig,
    driving_energy,
    merge_weak_boundaries,
    multiscale_vdm_edges,
    region_adjacency,
    region_stats,
    vdm_transform,
)


OUT_DIR = ROOT / "outputs"


def make_oversegmented_scene(seed=31, size=220):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size))
    image = 0.32 + 0.03 * np.sin(xx / 18.0) + 0.03 * np.cos(yy / 20.0)
    obj = ((xx - 108) / 68) ** 2 + ((yy - 112) / 74) ** 2 < 1
    hole = ((xx - 112) / 24) ** 2 + ((yy - 98) / 26) ** 2 < 1
    texture = 0.07 * np.sin((xx + yy) / 3.0) + 0.04 * np.cos(xx / 2.6)
    image[obj] = 0.62 + texture[obj]
    image[hole] = 0.86
    image += rng.normal(0.0, 0.025, image.shape)
    return np.clip(ndi.gaussian_filter(image, 0.45), 0.0, 1.0)


def render_demo():
    OUT_DIR.mkdir(exist_ok=True)
    image = make_oversegmented_scene()

    small = vdm_transform(
        driving_energy(image, driver="scharr", sigma=0.45),
        tau="p95",
        alpha=0.25,
    )
    initial, _ = ndi.label(small < 0.35)

    edge_config = MultiscaleEdgeConfig(
        sigmas=(3.0, 1.4, 0.45),
        alphas=(0.70, 0.45, 0.25),
        fusion="gated_sum",
        gate=0.20,
        weights=(0.60, 0.32, 0.18),
    )
    fused, scale_map, _ = multiscale_vdm_edges(image, config=edge_config)
    merged = merge_weak_boundaries(initial, fused, threshold=0.35, min_boundary_length=3)
    edges = region_adjacency(merged, fused)
    stats = region_stats(image, merged)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), constrained_layout=True)
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Input")
    axes[0, 1].imshow(small, cmap="magma", vmin=0, vmax=1)
    axes[0, 1].set_title("Small-scale VDM")
    axes[0, 2].imshow(initial, cmap="tab20")
    axes[0, 2].set_title(f"Initial labels: {int(initial.max())}")
    axes[1, 0].imshow(fused, cmap="magma", vmin=0, vmax=1)
    axes[1, 0].set_title("Topology boundary field")
    axes[1, 1].imshow(scale_map, cmap="viridis")
    axes[1, 1].set_title("Dominant scale map")
    axes[1, 2].imshow(merged, cmap="tab20")
    axes[1, 2].set_title(f"Merged labels: {int(merged.max())}")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    out = OUT_DIR / "topology_merge_demo.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out, int(initial.max()), int(merged.max()), len(edges), len(stats)


def main():
    out, initial_count, merged_count, edge_count, stat_count = render_demo()
    print(out)
    print(f"initial labels: {initial_count}")
    print(f"merged labels: {merged_count}")
    print(f"adjacency edges: {edge_count}")
    print(f"region stats: {stat_count}")


if __name__ == "__main__":
    main()
