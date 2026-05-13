from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from vdm_edge import driving_energy, hysteresis_threshold, nonmax_suppression, vdm_transform
from vdm_edge.drivers import as_float_image
from vdm_edge.threshold import normalize01


OUT_DIR = ROOT / "outputs"


def make_polyline_mask(shape, points, radius):
    yy, xx = np.indices(shape)
    dist = np.full(shape, np.inf)
    pts = np.asarray(points, dtype=float)
    for a, b in zip(pts[:-1], pts[1:]):
        ax, ay = a
        bx, by = b
        vx, vy = bx - ax, by - ay
        denom = vx * vx + vy * vy
        t = ((xx - ax) * vx + (yy - ay) * vy) / max(denom, 1e-12)
        t = np.clip(t, 0.0, 1.0)
        px = ax + t * vx
        py = ay + t * vy
        dist = np.minimum(dist, np.hypot(xx - px, yy - py))
    return dist <= radius


def make_material_boundary_case(seed=4, size=192):
    rng = np.random.default_rng(seed)
    y, x = np.indices((size, size))
    interface = size * 0.48 + 16.0 * np.sin(y / 18.0) + 7.0 * np.sin(y / 7.0)
    right = x > interface
    truth = np.logical_xor(right, ndi.binary_erosion(right))
    truth |= np.logical_xor(right, ndi.binary_dilation(right))

    image = np.where(right, 0.68, 0.32)
    image += 0.08 * np.sin(x / 4.0) + 0.05 * np.cos((x + y) / 8.0)
    image += rng.normal(0.0, 0.08, image.shape)
    image = ndi.gaussian_filter(image, 0.8)

    # A small high-energy defect stresses max-normalized gradient methods.
    image[26:29, 155:158] = 2.2
    image = np.clip(image, 0.0, 2.2)
    return image, truth


def make_crack_case(seed=8, size=192):
    rng = np.random.default_rng(seed)
    y, x = np.indices((size, size))
    texture = 0.52 + 0.07 * np.sin(x / 5.5) + 0.05 * np.sin((x + 2 * y) / 19.0)
    texture += rng.normal(0.0, 0.06, (size, size))
    crack = make_polyline_mask(
        (size, size),
        [(23, 35), (52, 76), (88, 68), (126, 116), (166, 146)],
        radius=2.3,
    )
    image = texture.copy()
    image[crack] -= 0.38
    image = ndi.gaussian_filter(image, 0.75)
    image[145:148, 30:33] = 1.8
    truth = ndi.binary_dilation(crack, iterations=1)
    return np.clip(image, 0.0, 1.8), truth


def gradient_components(image, sigma=1.0):
    img = as_float_image(image, normalize=True)
    if sigma > 0:
        img = ndi.gaussian_filter(img, sigma=sigma, mode="reflect")
    gy, gx = np.gradient(img)
    return gx, gy


def precision_recall_f1(pred, truth, tolerance=2):
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    near_truth = ndi.binary_dilation(truth, iterations=tolerance)
    near_pred = ndi.binary_dilation(pred, iterations=tolerance)

    tp = np.count_nonzero(pred & near_truth)
    fp = np.count_nonzero(pred & ~near_truth)
    fn = np.count_nonzero(truth & ~near_pred)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return precision, recall, f1


def methods(image):
    scharr_y = driving_energy(image, driver="scharr", sigma=1.0)
    sobel_y = driving_energy(image, driver="sobel", sigma=1.0)
    gx, gy = gradient_components(image, sigma=1.0)

    scharr_max = normalize01(scharr_y, percentile=None)
    sobel_max = normalize01(sobel_y, percentile=None)

    canny_like_response = nonmax_suppression(scharr_max, gx, gy)
    canny_like = hysteresis_threshold(canny_like_response, low=0.04, high=0.08)

    vdm = vdm_transform(scharr_y, tau="p95", alpha=0.40)
    vdm_thin = nonmax_suppression(vdm, gx, gy)
    vdm_edges = hysteresis_threshold(vdm_thin, low=0.65, high=0.85)

    return {
        "Sobel max-norm": (sobel_max, sobel_max > 0.08),
        "Scharr max-norm": (scharr_max, scharr_max > 0.08),
        "Canny-like": (canny_like_response, canny_like),
        "VDM p95 + NMS": (vdm_thin, vdm_edges),
    }


def render_case(name, image, truth):
    OUT_DIR.mkdir(exist_ok=True)
    result = methods(image)
    rows = 2
    cols = 1 + len(result)
    fig, axes = plt.subplots(rows, cols, figsize=(15.5, 6.0), constrained_layout=True)

    axes[0, 0].imshow(image, cmap="gray")
    axes[0, 0].set_title("Synthetic image")
    axes[1, 0].imshow(truth, cmap="gray")
    axes[1, 0].set_title("Ground truth target")

    metrics = {}
    for col, (label, (response, binary)) in enumerate(result.items(), start=1):
        p, r, f1 = precision_recall_f1(binary, truth)
        metrics[label] = (p, r, f1)
        axes[0, col].imshow(response, cmap="magma", vmin=0, vmax=1)
        axes[0, col].set_title(label)
        axes[1, col].imshow(binary, cmap="gray")
        axes[1, col].set_title(f"P={p:.2f} R={r:.2f} F1={f1:.2f}")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    png = OUT_DIR / f"{name}_comparison.png"
    fig.savefig(png, dpi=160)
    plt.close(fig)
    return png, metrics


def render_segmentation_preview(name, image):
    from vdm_edge import barrier_segments

    energy = driving_energy(image, driver="scharr", sigma=1.0)
    vdm = vdm_transform(energy, tau="p95", alpha=0.40)
    labels = barrier_segments(vdm, barrier=0.42, min_size=80)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Image")
    axes[1].imshow(vdm, cmap="magma", vmin=0, vmax=1)
    axes[1].set_title("VDM barrier field")
    axes[2].imshow(labels, cmap="tab20")
    axes[2].set_title("Barrier segments")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    png = OUT_DIR / f"{name}_segmentation_preview.png"
    fig.savefig(png, dpi=160)
    plt.close(fig)
    return png


def main():
    cases = {
        "material_boundary": make_material_boundary_case(),
        "crack": make_crack_case(),
    }

    for name, (image, truth) in cases.items():
        png, metrics = render_case(name, image, truth)
        print(png)
        for label, (p, r, f1) in metrics.items():
            print(f"  {label:16s} precision={p:.3f} recall={r:.3f} f1={f1:.3f}")
        if name == "material_boundary":
            print(render_segmentation_preview(name, image))


if __name__ == "__main__":
    main()
