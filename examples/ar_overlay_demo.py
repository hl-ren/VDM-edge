from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from vdm_edge.ar import cheap_gradient_overlay, vdm_contour_overlay


OUT_DIR = ROOT / "outputs"


def synthetic_ar_frame(seed=12, size=(360, 640)):
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.indices((h, w))

    background = 0.42 + 0.09 * np.sin(xx / 23.0) + 0.05 * np.cos((xx + yy) / 41.0)
    background += 0.04 * rng.normal(size=(h, w))

    head = ((xx - 0.50 * w) / (0.085 * w)) ** 2 + ((yy - 0.28 * h) / (0.13 * h)) ** 2 < 1
    torso = ((xx - 0.50 * w) / (0.16 * w)) ** 2 + ((yy - 0.58 * h) / (0.28 * h)) ** 2 < 1
    left_arm = ((xx - 0.36 * w) / (0.065 * w)) ** 2 + ((yy - 0.55 * h) / (0.22 * h)) ** 2 < 1
    right_arm = ((xx - 0.64 * w) / (0.065 * w)) ** 2 + ((yy - 0.55 * h) / (0.22 * h)) ** 2 < 1
    person = head | torso | left_arm | right_arm
    person = ndi.binary_closing(person, iterations=4)

    image = background.copy()
    image[person] = 0.66 + 0.05 * np.sin(yy[person] / 9.0)
    image += 0.025 * rng.normal(size=(h, w))
    image = ndi.gaussian_filter(image, 0.55)
    return np.clip(image, 0.0, 1.0), person


def render_demo():
    OUT_DIR.mkdir(exist_ok=True)
    image, person = synthetic_ar_frame()
    rough_person = ndi.binary_dilation(person, iterations=5)
    rough_person = ndi.binary_erosion(rough_person, iterations=2)
    roi_band = ndi.binary_dilation(rough_person, iterations=8) ^ ndi.binary_erosion(
        rough_person, iterations=8
    )
    vdm_overlay, vdm_confidence, vdm_contour = vdm_contour_overlay(
        image,
        roi_mask=roi_band,
        alpha=0.7,
        low=0.68,
        high=0.86,
        contour_width=1,
    )
    grad_overlay, grad_response, grad_contour = cheap_gradient_overlay(
        image, threshold=0.24, contour_width=1
    )

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.0), constrained_layout=True)
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Camera-like frame")
    axes[0, 1].imshow(grad_response, cmap="magma", vmin=0, vmax=1)
    axes[0, 1].set_title("Max-normalized gradient")
    axes[0, 2].imshow(grad_overlay)
    axes[0, 2].set_title("Gradient overlay")
    axes[1, 0].imshow(roi_band, cmap="gray")
    axes[1, 0].set_title("Coarse AR ROI band")
    axes[1, 1].imshow(vdm_confidence, cmap="magma", vmin=0, vmax=1)
    axes[1, 1].set_title("VDM confidence")
    axes[1, 2].imshow(vdm_overlay)
    axes[1, 2].set_title("VDM AR contour overlay")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    out = OUT_DIR / "ar_contour_overlay_demo.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out, int(vdm_contour.sum()), int(grad_contour.sum())


def benchmark():
    sizes = [(240, 320), (360, 640), (480, 640), (720, 1280)]
    rows = []
    for size in sizes:
        image, person = synthetic_ar_frame(size=size)
        roi_band = ndi.binary_dilation(person, iterations=8) ^ ndi.binary_erosion(
            person, iterations=8
        )
        vdm_contour_overlay(image, roi_mask=roi_band)
        n = 8 if size[0] <= 480 else 3
        t0 = time.perf_counter()
        for _ in range(n):
            vdm_contour_overlay(image, roi_mask=roi_band)
        ms = (time.perf_counter() - t0) / n * 1000.0
        rows.append((size, ms))
    return rows


def main():
    out, vdm_pixels, grad_pixels = render_demo()
    print(out)
    print(f"VDM contour pixels: {vdm_pixels}")
    print(f"Gradient contour pixels: {grad_pixels}")
    for (h, w), ms in benchmark():
        fps = 1000.0 / ms
        print(f"{h}x{w}: {ms:.2f} ms/frame, {fps:.1f} FPS equivalent")


if __name__ == "__main__":
    main()
