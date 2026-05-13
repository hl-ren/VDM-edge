from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from vdm_edge import AdaptiveSegmentConfig, adaptive_vdm_segment, driving_energy, vdm_transform


OUT_DIR = ROOT / "outputs"


def make_nested_scene(seed=21, size=220):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size))
    image = 0.28 + 0.05 * np.sin(xx / 17.0) + 0.04 * np.cos(yy / 21.0)

    big = ((xx - 78) / 48) ** 2 + ((yy - 105) / 72) ** 2 < 1
    second = ((xx - 154) / 42) ** 2 + ((yy - 112) / 58) ** 2 < 1
    island_a = ((xx - 70) / 19) ** 2 + ((yy - 83) / 24) ** 2 < 1
    island_b = ((xx - 91) / 16) ** 2 + ((yy - 132) / 20) ** 2 < 1
    inclusion = ((xx - 156) / 15) ** 2 + ((yy - 125) / 18) ** 2 < 1

    image[big] = 0.55 + 0.04 * np.sin(yy[big] / 8.0)
    image[second] = 0.68 + 0.04 * np.cos(xx[second] / 9.0)
    image[island_a] = 0.82
    image[island_b] = 0.36
    image[inclusion] = 0.38

    image += rng.normal(0.0, 0.025, image.shape)
    return np.clip(ndi.gaussian_filter(image, 0.6), 0.0, 1.0)


def render_demo():
    OUT_DIR.mkdir(exist_ok=True)
    image = make_nested_scene()
    config = AdaptiveSegmentConfig(
        sigmas=(3.0, 1.4, 0.55),
        barriers=(0.55, 0.48, 0.40),
        alphas=(0.70, 0.45, 0.28),
        min_size=50,
    )
    labels, levels = adaptive_vdm_segment(image, config=config, return_levels=True)

    coarse_energy = driving_energy(image, driver="scharr", sigma=3.0)
    coarse_vdm = vdm_transform(coarse_energy, tau="p95", alpha=0.70)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), constrained_layout=True)
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Synthetic nested scene")
    axes[0, 1].imshow(coarse_vdm, cmap="magma", vmin=0, vmax=1)
    axes[0, 1].set_title("Coarse VDM barrier")
    axes[0, 2].imshow(levels[0], cmap="tab20")
    axes[0, 2].set_title(f"Level 1: {int(levels[0].max())} regions")
    axes[1, 0].imshow(levels[1], cmap="tab20")
    axes[1, 0].set_title(f"Level 2: {int(levels[1].max())} regions")
    axes[1, 1].imshow(levels[2], cmap="tab20")
    axes[1, 1].set_title(f"Level 3: {int(levels[2].max())} regions")
    axes[1, 2].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[1, 2].imshow(labels, cmap="tab20", alpha=0.38)
    axes[1, 2].set_title(f"Adaptive final: {int(labels.max())} regions")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    out = OUT_DIR / "adaptive_segmentation_demo.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out, int(labels.max())


def main():
    out, count = render_demo()
    print(out)
    print(f"final regions: {count}")


if __name__ == "__main__":
    main()
