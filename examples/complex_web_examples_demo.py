from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.error import URLError
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from vdm_edge import (
    MultiscaleEdgeConfig,
    cheap_gradient_overlay,
    confidence_colored_overlay,
    contour_quality_scores,
    edge_persistence_map,
    multiscale_vdm_edges,
    vdm_contour_mask,
)


@dataclass(frozen=True)
class WebExample:
    name: str
    url: str
    source_page: str
    license_note: str


EXAMPLES = (
    WebExample(
        name="workbench_tools",
        url="https://upload.wikimedia.org/wikipedia/commons/4/4b/Workbench_and_tools_%28Unsplash%29.jpg",
        source_page="https://commons.wikimedia.org/wiki/File:Workbench_and_tools_(Unsplash).jpg",
        license_note="Wikimedia Commons, CC0",
    ),
    WebExample(
        name="times_square_street",
        url="https://upload.wikimedia.org/wikipedia/commons/thumb/1/1e/%28Times_Square_street_scene%29_%28LOC%29.jpg/960px-%28Times_Square_street_scene%29_%28LOC%29.jpg",
        source_page="https://commons.wikimedia.org/wiki/File:(Times_Square_street_scene)_(LOC).jpg",
        license_note="Library of Congress, no known restrictions",
    ),
    WebExample(
        name="mars_rocks",
        url="https://assets.science.nasa.gov/dynamicimage/assets/science/psd/photojournal/pia/pia04/pia04997/PIA04997.jpg?crop=faces%2Cfocalpoint&fit=clip&h=480&w=640",
        source_page="https://science.nasa.gov/photojournal/wind-polished-rocks/",
        license_note="NASA/JPL/Cornell image",
    ),
    WebExample(
        name="hand_texture",
        url="https://upload.wikimedia.org/wikipedia/commons/thumb/8/88/Hand-351277.jpg/960px-Hand-351277.jpg",
        source_page="https://commons.wikimedia.org/wiki/File:Hand-351277.jpg",
        license_note="Wikimedia Commons, CC0",
    ),
)


def download_image(example: WebExample, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{example.name}.jpg"
    if path.exists() and path.stat().st_size > 0:
        return path
    request = Request(
        example.url,
        headers={
            "User-Agent": "vdm-edge-demo/0.1 (open-source image processing example)",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
        },
    )
    with urlopen(request, timeout=30) as response:
        data = response.read()
    path.write_bytes(data)
    return path


def fallback_image(name: str, *, width: int = 360, height: int = 240) -> np.ndarray:
    yy, xx = np.indices((height, width))
    image = np.zeros((height, width, 3), dtype=float)
    image[..., 0] = 0.12 + 0.35 * xx / max(1, width - 1)
    image[..., 1] = 0.14 + 0.26 * yy / max(1, height - 1)
    image[..., 2] = 0.18 + 0.10 * np.sin(xx / 11.0)
    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    if "tools" in name:
        image[30:150, 44:310] = (0.54, 0.34, 0.18)
        for x in (88, 150, 248):
            image[30:150, max(0, x - 2) : x + 2] = (0.25, 0.16, 0.09)
        image[78:88, 90:280] = (0.82, 0.82, 0.78)
        image[84:162, 175:187] = (0.75, 0.76, 0.70)
        image[142:152, 120:280] = (0.10, 0.10, 0.10)
    elif "street" in name:
        for x0, w0, value in [(10, 55, 0.42), (78, 74, 0.62), (165, 58, 0.48), (245, 90, 0.68)]:
            image[20:178, x0 : x0 + w0] = value
            image[35:160:26, x0 + 8 : x0 + w0 - 8] = 0.22
            image[45:165, x0 + 14 : x0 + w0 - 14 : 18] = 0.88
        image[168:205, 70:250] = (0.18, 0.19, 0.20)
        image[205:, :] = (0.28, 0.28, 0.27)
    elif "mars" in name:
        image[:] = (0.55, 0.28, 0.14)
        image += 0.05 * rng.normal(size=image.shape)
        for _ in range(46):
            cy = rng.integers(25, height - 20)
            cx = rng.integers(15, width - 15)
            ry = rng.integers(4, 18)
            rx = rng.integers(6, 26)
            rock = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1.0
            image[rock] *= rng.uniform(0.45, 0.78)
    else:
        image[:] = 0.48
        palm = ((xx - 220) / 54) ** 2 + ((yy - 120) / 38) ** 2 < 1.0
        image[palm] = 0.78
        for angle, length in [(-0.55, 105), (-0.22, 130), (0.05, 122), (0.34, 108), (0.72, 86)]:
            cx, cy = 168, 110
            for t in np.linspace(0, length, 160):
                x = int(cx - np.cos(angle) * t)
                y = int(cy + np.sin(angle) * t)
                if 2 <= y < height - 2 and 2 <= x < width - 2:
                    image[y - 2 : y + 3, x - 2 : x + 3] = 0.74
        image += 0.08 * np.sin((xx + 2 * yy) / 5.0)[..., None]
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def load_rgb(path: Path, *, width: int = 360) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    scale = width / image.width
    height = max(1, int(round(image.height * scale)))
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def process_image(image: np.ndarray) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    config = MultiscaleEdgeConfig(
        sigmas=(2.4, 1.1, 0.45),
        alphas=(0.62, 0.42, 0.26),
        fusion="gated_sum",
    )
    start = perf_counter()
    fused, _, levels = multiscale_vdm_edges(image, config=config)
    persistence = edge_persistence_map(levels, thresholds=(0.48, 0.42, 0.36), tolerance=1)
    response, contour = vdm_contour_mask(
        image,
        sigma=0.85,
        alpha=0.48,
        low=0.38,
        high=0.58,
        contour_width=0,
        thin=True,
        link_gaps=True,
        max_gap=7,
        link_angle_tolerance=32,
        min_component_size=10,
    )
    strong = contour & (persistence >= 0.34)
    overlay = confidence_colored_overlay(image, strong, np.maximum(response, fused), persistence=persistence)
    elapsed = perf_counter() - start

    baseline, baseline_response, baseline_contour = cheap_gradient_overlay(
        image,
        sigma=0.85,
        threshold=0.30,
        contour_width=0,
    )
    quality = contour_quality_scores(strong, np.maximum(response, fused), persistence, min_size=10)
    stats = {
        "ms": 1000.0 * elapsed,
        "vdm_edge_density": float(np.mean(strong)),
        "baseline_edge_density": float(np.mean(baseline_contour)),
        "components": float(len(quality)),
        "top_quality": float(quality[0].score if quality else 0.0),
        "mean_persistence_on_edges": float(np.mean(persistence[strong])) if strong.any() else 0.0,
        "baseline_mean_response": float(np.mean(baseline_response[baseline_contour])) if baseline_contour.any() else 0.0,
    }
    return stats, overlay, baseline, persistence


def main() -> None:
    parser = argparse.ArgumentParser(description="Download complex public examples and run VDM Edge.")
    parser.add_argument("--cache-dir", default="data/web_examples")
    parser.add_argument("--output", default="assets/complex_web_examples_demo.png")
    parser.add_argument("--stats", default="assets/complex_web_examples_stats.json")
    parser.add_argument("--width", type=int, default=360)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    rows = []
    stats_out = {}
    for example in EXAMPLES:
        try:
            path = download_image(example, cache_dir)
            image = load_rgb(path, width=args.width)
            used_source = "downloaded"
        except (OSError, URLError) as exc:
            print(f"warning: using fallback for {example.name}: {exc}")
            image = fallback_image(example.name, width=args.width)
            used_source = "fallback"
        stats, overlay, baseline, persistence = process_image(image)
        rows.append((example, image, overlay, baseline, persistence))
        stats_out[example.name] = {
            **stats,
            "source_page": example.source_page,
            "license_note": example.license_note,
            "used_source": used_source,
        }

    fig, axes = plt.subplots(len(rows), 4, figsize=(12.8, 3.0 * len(rows)), constrained_layout=True)
    headers = ("source", "VDM enhanced", "gradient baseline", "scale persistence")
    for ax, header in zip(axes[0], headers):
        ax.set_title(header)
    for row_axes, (example, image, overlay, baseline, persistence) in zip(axes, rows):
        panels = (image, overlay, baseline, persistence)
        for ax, panel in zip(row_axes, panels):
            ax.imshow(panel, cmap=None if panel.ndim == 3 else "viridis", vmin=0.0, vmax=1.0)
            ax.set_axis_off()
        row_axes[0].text(
            0.01,
            0.98,
            example.name.replace("_", " "),
            transform=row_axes[0].transAxes,
            color="white",
            va="top",
            ha="left",
            bbox={"facecolor": "black", "alpha": 0.55, "pad": 3},
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    Path(args.stats).write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(f"wrote {output}")
    print(f"wrote {args.stats}")
    for name, stats in stats_out.items():
        print(
            f"{name}: {stats['ms']:.2f} ms, components={int(stats['components'])}, "
            f"edge_density={stats['vdm_edge_density']:.4f}, "
            f"persistence={stats['mean_persistence_on_edges']:.3f}"
        )


if __name__ == "__main__":
    main()
