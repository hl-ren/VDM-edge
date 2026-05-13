from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from vdm_edge import AdaptiveSegmentConfig, ColorBlockConfig, vdm_color_blocks


OUT_DIR = ROOT / "outputs"


def make_art_scene(seed=9, size=260):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size))
    rgb = np.zeros((size, size, 3), dtype=float)
    rgb[..., 0] = 0.18 + 0.12 * xx / size
    rgb[..., 1] = 0.22 + 0.18 * yy / size
    rgb[..., 2] = 0.32 + 0.12 * np.sin((xx + yy) / 35.0)

    sun = (xx - 190) ** 2 + (yy - 62) ** 2 < 34 ** 2
    hill_a = yy > 155 + 18 * np.sin(xx / 28.0)
    hill_b = yy > 190 - 22 * np.sin((xx + 40) / 35.0)
    lake = ((xx - 112) / 78) ** 2 + ((yy - 198) / 28) ** 2 < 1
    tree = ((xx - 72) / 16) ** 2 + ((yy - 133) / 42) ** 2 < 1
    trunk = (np.abs(xx - 72) < 5) & (yy > 138) & (yy < 196)

    rgb[sun] = (0.95, 0.72, 0.25)
    rgb[hill_a] = (0.25, 0.48, 0.34)
    rgb[hill_b] = (0.15, 0.34, 0.42)
    rgb[lake] = (0.20, 0.46, 0.72)
    rgb[tree] = (0.10, 0.42, 0.22)
    rgb[trunk] = (0.35, 0.20, 0.12)

    rgb += rng.normal(0.0, 0.025, rgb.shape)
    rgb = ndi.gaussian_filter(rgb, sigma=(0.65, 0.65, 0.0))
    return np.clip(rgb, 0.0, 1.0)


def load_image(path: str | None):
    if path is None:
        return make_art_scene()
    return np.asarray(Image.open(path).convert("RGB"), dtype=float) / 255.0


def render_demo(input_path: str | None = None):
    OUT_DIR.mkdir(exist_ok=True)
    image = load_image(input_path)
    config = ColorBlockConfig(
        segment=AdaptiveSegmentConfig(
            sigmas=(3.6, 1.8, 0.8, 0.35),
            barriers=(0.58, 0.51, 0.45, 0.39),
            alphas=(0.70, 0.48, 0.30, 0.20),
            min_size=38,
        ),
        color_stat="mean",
        palette_levels=10,
        boundary=True,
        boundary_alpha=0.45,
    )
    blocks, labels = vdm_color_blocks(image, config=config, return_labels=True)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    axes[0].imshow(image)
    axes[0].set_title("Input image")
    axes[1].imshow(labels, cmap="tab20")
    axes[1].set_title(f"VDM regions: {int(labels.max())}")
    axes[2].imshow(blocks)
    axes[2].set_title("Color-block mosaic")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    suffix = "custom" if input_path else "synthetic"
    out = OUT_DIR / f"color_blocks_{suffix}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)

    single = OUT_DIR / f"color_blocks_{suffix}_render.png"
    Image.fromarray(np.clip(blocks * 255, 0, 255).astype(np.uint8)).save(single)
    return out, single, int(labels.max())


def main():
    input_path = sys.argv[1] if len(sys.argv) > 1 else None
    out, single, count = render_demo(input_path)
    print(out)
    print(single)
    print(f"regions: {count}")


if __name__ == "__main__":
    main()
