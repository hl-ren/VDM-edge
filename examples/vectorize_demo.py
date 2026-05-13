from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from vdm_edge import PrimitiveFitConfig, VectorizeConfig, vdm_vectorize, vdm_vectorize_primitives


OUT_DIR = ROOT / "outputs"


def make_vector_scene(size=220):
    yy, xx = np.indices((size, size))
    image = np.zeros((size, size), dtype=float)
    circle = (xx - 70) ** 2 + (yy - 82) ** 2 < 42 ** 2
    ring = ((xx - 150) ** 2 + (yy - 85) ** 2 < 45 ** 2) & (
        (xx - 150) ** 2 + (yy - 85) ** 2 > 25 ** 2
    )
    bar = (np.abs(yy - (150 + 0.35 * (xx - 30))) < 9) & (xx > 38) & (xx < 184)
    image[circle] = 0.72
    image[ring] = 0.95
    image[bar] = 0.50
    image += 0.04 * np.sin(xx / 13.0) + 0.025 * np.cos(yy / 9.0)
    return np.clip(ndi.gaussian_filter(image, 0.75), 0.0, 1.0)


def load_image(path: str | None):
    if path is None:
        return make_vector_scene()
    return np.asarray(Image.open(path).convert("L"), dtype=float) / 255.0


def render_demo(input_path: str | None = None):
    OUT_DIR.mkdir(exist_ok=True)
    image = load_image(input_path)
    config = VectorizeConfig(
        sigma=0.9,
        alpha=0.35,
        low=0.42,
        high=0.66,
        min_component_size=18,
        simplify_tolerance=2.2,
        stroke_width=2.0,
    )
    svg, polylines, mask = vdm_vectorize(image, config=config)
    primitive_svg, primitive_paths, primitive_polylines, primitive_mask = vdm_vectorize_primitives(
        image,
        config=config,
        fit_config=PrimitiveFitConfig(
            line_error=1.3,
            arc_error=1.5,
            bezier_error=1.6,
            split_error=2.4,
            complexity_penalty=0.10,
        ),
    )

    suffix = "custom" if input_path else "synthetic"
    svg_path = OUT_DIR / f"vectorize_{suffix}.svg"
    svg_path.write_text(svg, encoding="utf-8")
    primitive_svg_path = OUT_DIR / f"vectorize_{suffix}_primitives.svg"
    primitive_svg_path.write_text(primitive_svg, encoding="utf-8")

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.2), constrained_layout=True)
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Input image")
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("VDM edge mask")
    axes[2].imshow(np.ones_like(image), cmap="gray", vmin=0, vmax=1)
    for polyline in polylines:
        axes[2].plot(polyline[:, 0], polyline[:, 1], color="#111111", linewidth=1.8)
    axes[2].invert_yaxis()
    axes[2].set_xlim(0, image.shape[1])
    axes[2].set_ylim(image.shape[0], 0)
    axes[2].set_title(f"SVG polylines: {len(polylines)}")
    axes[3].imshow(np.ones_like(image), cmap="gray", vmin=0, vmax=1)
    primitive_count = 0
    for primitives in primitive_paths:
        primitive_count += len(primitives)
        for primitive in primitives:
            pts = np.asarray(primitive.points[:3], dtype=float)
            if primitive.kind == "line":
                axes[3].plot(pts[:, 0], pts[:, 1], color="#111111", linewidth=1.8)
            elif primitive.kind == "arc":
                axes[3].plot(pts[:3, 0], pts[:3, 1], color="#0066cc", linewidth=1.8)
            elif primitive.kind == "quadratic":
                t = np.linspace(0, 1, 32)
                p0, p1, p2 = pts
                curve = ((1 - t) ** 2)[:, None] * p0 + (2 * (1 - t) * t)[:, None] * p1 + (t**2)[:, None] * p2
                axes[3].plot(curve[:, 0], curve[:, 1], color="#cc5500", linewidth=1.8)
    axes[3].invert_yaxis()
    axes[3].set_xlim(0, image.shape[1])
    axes[3].set_ylim(image.shape[0], 0)
    axes[3].set_title(f"Primitives: {primitive_count}")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    png_path = OUT_DIR / f"vectorize_{suffix}.png"
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    return png_path, svg_path, primitive_svg_path, len(polylines), primitive_count


def main():
    input_path = sys.argv[1] if len(sys.argv) > 1 else None
    png, svg, primitive_svg, count, primitive_count = render_demo(input_path)
    print(png)
    print(svg)
    print(primitive_svg)
    print(f"paths: {count}")
    print(f"primitives: {primitive_count}")


if __name__ == "__main__":
    main()
