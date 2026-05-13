from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageSequence

from vdm_edge import RigidRegistrationConfig, register_rigid_vdm_result, warp_image_rigid


OUT_DIR = ROOT / "outputs"
DATA_DIR = ROOT / "data"
GIF_PAGE = "https://commons.wikimedia.org/wiki/File:Stick_figure_walking.gif"
GIF_URL = "https://commons.wikimedia.org/wiki/Special:Redirect/file/Stick_figure_walking.gif"


def download_gif() -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "stick_figure_walking_cc0.gif"
    if not path.exists():
        request = urllib.request.Request(
            GIF_URL,
            headers={"User-Agent": "vdm-edge-demo/0.1 (+https://github.com/)"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            path.write_bytes(response.read())
    return path


def read_gray_frames(path: Path, indexes=(25, 26)):
    with Image.open(path) as im:
        frames = []
        for idx, frame in enumerate(ImageSequence.Iterator(im)):
            if idx in indexes:
                gray = frame.convert("L")
                arr = np.asarray(gray, dtype=float) / 255.0
                # Invert the mostly white background so the figure is the high-energy object.
                frames.append(1.0 - arr)
        if len(frames) != len(indexes):
            raise ValueError("GIF did not contain the requested frame indexes")
        return frames


def render_demo():
    OUT_DIR.mkdir(exist_ok=True)
    gif_path = download_gif()
    fixed, moving = read_gray_frames(gif_path)

    config = RigidRegistrationConfig(
        angle_range=8.0,
        angle_step=1.0,
        max_shift=10,
        shift_step=1,
        threshold=0.48,
        sigma=0.7,
        alpha=0.35,
        max_points=2200,
        pyramid_levels=2,
        refine_steps=1,
        robust_quantile=0.85,
    )
    result = register_rigid_vdm_result(fixed, moving, config=config)
    transform = result.transform
    fixed_edge = result.fixed_confidence
    moving_edge = result.moving_confidence
    aligned = warp_image_rigid(moving, transform)
    aligned_edge = warp_image_rigid(moving_edge, transform, order=1)
    before_error = result.before_error
    after_error = result.after_error

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), constrained_layout=True)
    axes[0, 0].imshow(fixed, cmap="gray")
    axes[0, 0].set_title("Frame A")
    axes[0, 1].imshow(moving, cmap="gray")
    axes[0, 1].set_title("Frame B")
    axes[0, 2].imshow(aligned, cmap="gray")
    axes[0, 2].set_title("Frame B aligned")
    axes[1, 0].imshow(fixed_edge, cmap="magma", vmin=0, vmax=1)
    axes[1, 0].set_title("Frame A VDM")
    axes[1, 1].imshow(np.dstack([fixed_edge, moving_edge, np.zeros_like(fixed_edge)]))
    axes[1, 1].set_title(f"Before |err|={before_error:.3f}")
    axes[1, 2].imshow(np.dstack([fixed_edge, aligned_edge, np.zeros_like(fixed_edge)]))
    axes[1, 2].set_title(f"After |err|={after_error:.3f}")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "CC0 Wikimedia GIF rigid registration "
        f"angle={transform.angle_deg:.1f}, tx={transform.tx:.1f}, ty={transform.ty:.1f}"
    )
    out = OUT_DIR / "gif_registration_demo.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out, transform, before_error, after_error


def main():
    out, transform, before_error, after_error = render_demo()
    print(out)
    print(transform)
    print(f"mean edge error before={before_error:.4f} after={after_error:.4f}")
    print(f"source: {GIF_PAGE}")


if __name__ == "__main__":
    main()
