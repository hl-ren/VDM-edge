from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from vdm_edge import (
    RigidRegistrationConfig,
    register_rigid_vdm_result,
    warp_image_rigid,
)


OUT_DIR = ROOT / "outputs"


def make_registration_scene(size=144):
    image = np.zeros((size, size), dtype=float)
    image[30:96, 34:82] = 0.62
    image[42:61, 46:70] = 0.95
    image[76:103, 80:116] = 0.82
    image[89:99, 92:108] = 0.28
    yy, xx = np.indices(image.shape)
    image += 0.04 * np.sin(xx / 9.0) + 0.03 * np.cos(yy / 11.0)
    return np.clip(ndi.gaussian_filter(image, 0.55), 0.0, 1.0)


def render_demo():
    OUT_DIR.mkdir(exist_ok=True)
    fixed = make_registration_scene()

    moving = ndi.rotate(fixed, 4.0, reshape=False, order=1, mode="constant", cval=0.0)
    moving = ndi.shift(moving, shift=(-4, 6), order=1, mode="constant", cval=0.0)

    config = RigidRegistrationConfig(
        angle_range=7.0,
        angle_step=1.0,
        max_shift=10,
        shift_step=1,
        threshold=0.55,
        sigma=0.8,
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

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.1), constrained_layout=True)
    axes[0, 0].imshow(fixed, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Fixed image")
    axes[0, 1].imshow(moving, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Moving image")
    axes[0, 2].imshow(aligned, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].set_title("Aligned moving")

    axes[1, 0].imshow(fixed_edge, cmap="magma", vmin=0, vmax=1)
    axes[1, 0].set_title("Fixed VDM")
    axes[1, 1].imshow(np.dstack([fixed_edge, moving_edge, np.zeros_like(fixed_edge)]))
    axes[1, 1].set_title(f"Before |err|={before_error:.3f}")
    axes[1, 2].imshow(np.dstack([fixed_edge, aligned_edge, np.zeros_like(fixed_edge)]))
    axes[1, 2].set_title(f"After |err|={after_error:.3f}")

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Estimated transform: angle={transform.angle_deg:.1f} deg, "
        f"tx={transform.tx:.1f}, ty={transform.ty:.1f}, score={transform.score:.2f}"
    )
    out = OUT_DIR / "registration_demo.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out, transform, before_error, after_error


def main():
    out, transform, before_error, after_error = render_demo()
    print(out)
    print(transform)
    print(f"mean edge error before={before_error:.4f} after={after_error:.4f}")


if __name__ == "__main__":
    main()
