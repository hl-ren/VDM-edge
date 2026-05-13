from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from vdm_edge import MultiscaleEdgeConfig, driving_energy, multiscale_vdm_segment, vdm_transform


OUT_DIR = ROOT / "outputs"


def make_texture_scene(seed=19, size=220):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size))
    image = 0.34 + 0.04 * np.sin(xx / 21.0) + 0.03 * np.cos(yy / 17.0)
    big = ((xx - 98) / 62) ** 2 + ((yy - 112) / 72) ** 2 < 1
    inner = ((xx - 108) / 24) ** 2 + ((yy - 101) / 30) ** 2 < 1
    right = ((xx - 158) / 34) ** 2 + ((yy - 128) / 45) ** 2 < 1
    texture = 0.08 * np.sin((xx + yy) / 3.2) + 0.05 * np.cos(xx / 2.8)
    image[big] = 0.58 + texture[big]
    image[inner] = 0.82
    image[right] = 0.22 + 0.04 * np.sin(yy[right] / 3.0)
    image += rng.normal(0.0, 0.025, image.shape)
    return np.clip(ndi.gaussian_filter(image, 0.45), 0.0, 1.0)


def render_demo():
    OUT_DIR.mkdir(exist_ok=True)
    image = make_texture_scene()

    small_energy = driving_energy(image, driver="scharr", sigma=0.45)
    small_edge = vdm_transform(small_energy, tau="p95", alpha=0.25)

    config = MultiscaleEdgeConfig(
        sigmas=(3.0, 1.4, 0.45),
        alphas=(0.70, 0.45, 0.25),
        fusion="gated_sum",
        gate=0.20,
        weights=(0.60, 0.32, 0.18),
    )
    labels, fused, scale_map, levels = multiscale_vdm_segment(
        image,
        edge_config=config,
        barrier=0.32,
        min_size=70,
        return_edges=True,
    )
    small_labels = small_edge < 0.35
    small_labels, _ = ndi.label(small_labels)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), constrained_layout=True)
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Texture-rich image")
    axes[0, 1].imshow(small_edge, cmap="magma", vmin=0, vmax=1)
    axes[0, 1].set_title("Small-scale VDM")
    axes[0, 2].imshow(small_labels, cmap="tab20")
    axes[0, 2].set_title(f"Small-scale labels: {int(small_labels.max())}")
    axes[1, 0].imshow(levels[0], cmap="magma", vmin=0, vmax=1)
    axes[1, 0].set_title("Coarse VDM support")
    axes[1, 1].imshow(fused, cmap="magma", vmin=0, vmax=1)
    axes[1, 1].set_title("Gated multiscale VDM")
    axes[1, 2].imshow(labels, cmap="tab20")
    axes[1, 2].set_title(f"Scale-aware labels: {int(labels.max())}")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    out = OUT_DIR / "multiscale_segmentation_demo.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out, int(small_labels.max()), int(labels.max())


def main():
    out, small_count, multi_count = render_demo()
    print(out)
    print(f"small-scale labels: {small_count}")
    print(f"scale-aware labels: {multi_count}")


if __name__ == "__main__":
    main()
