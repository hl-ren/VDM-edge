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
    merge_with_multiscale_support,
    multiscale_topology,
    multiscale_vdm_edges,
)


OUT_DIR = ROOT / "outputs"


def make_scene(seed=42, size=220):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size))
    image = 0.30 + 0.04 * np.sin(xx / 23.0)
    body = ((xx - 106) / 66) ** 2 + ((yy - 112) / 72) ** 2 < 1
    lobe = ((xx - 154) / 38) ** 2 + ((yy - 122) / 48) ** 2 < 1
    hole = ((xx - 112) / 22) ** 2 + ((yy - 98) / 25) ** 2 < 1
    texture = 0.07 * np.sin((xx + yy) / 3.1) + 0.04 * np.cos(xx / 2.7)
    image[body] = 0.60 + texture[body]
    image[lobe] = 0.48 + 0.04 * np.cos(yy[lobe] / 3.0)
    image[hole] = 0.86
    image += rng.normal(0.0, 0.025, image.shape)
    return np.clip(ndi.gaussian_filter(image, 0.45), 0.0, 1.0)


def render_demo():
    OUT_DIR.mkdir(exist_ok=True)
    image = make_scene()
    edge_config = MultiscaleEdgeConfig(
        sigmas=(3.0, 1.4, 0.45),
        alphas=(0.70, 0.45, 0.25),
        fusion="gated_sum",
        gate=0.20,
        weights=(0.60, 0.32, 0.18),
    )
    fused, scale_map, levels = multiscale_vdm_edges(image, config=edge_config)
    topo = multiscale_topology(
        image,
        levels,
        barriers=(0.42, 0.36, 0.32),
        min_size=20,
        support_threshold=0.26,
    )
    fine = topo.levels[-1].labels
    merged = merge_with_multiscale_support(
        fine,
        levels[-1],
        topo,
        level=len(topo.levels) - 1,
        weak_threshold=0.40,
        min_boundary_length=3,
    )

    supported_count = sum(topo.supported_edges.values())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), constrained_layout=True)
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Input")
    axes[0, 1].imshow(levels[0], cmap="magma", vmin=0, vmax=1)
    axes[0, 1].set_title("Coarse edge")
    axes[0, 2].imshow(topo.levels[0].labels, cmap="tab20")
    axes[0, 2].set_title(f"Coarse regions: {int(topo.levels[0].labels.max())}")
    axes[1, 0].imshow(fine, cmap="tab20")
    axes[1, 0].set_title(f"Fine regions: {int(fine.max())}")
    axes[1, 1].imshow(scale_map, cmap="viridis")
    axes[1, 1].set_title(f"Supported edges: {supported_count}")
    axes[1, 2].imshow(merged, cmap="tab20")
    axes[1, 2].set_title(f"Support-aware merged: {int(merged.max())}")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    out = OUT_DIR / "multiscale_topology_demo.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out, int(fine.max()), int(merged.max()), supported_count, len(topo.hierarchy)


def main():
    out, fine_count, merged_count, supported_count, hierarchy_count = render_demo()
    print(out)
    print(f"fine regions: {fine_count}")
    print(f"merged regions: {merged_count}")
    print(f"supported edges: {supported_count}")
    print(f"hierarchy links: {hierarchy_count}")


if __name__ == "__main__":
    main()
