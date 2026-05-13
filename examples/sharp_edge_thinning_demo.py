from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vdm_edge import centerline_suppression, edge_gradients, vdm_edge


def main() -> None:
    image = np.zeros((72, 120), dtype=float)
    image[:, 60:] = 1.0
    image[22:50, 18:44] = 0.65
    image[18:54, 82:104] = 0.28

    response = vdm_edge(image, driver="scharr", sigma=0.0, alpha=0.2)
    gx, gy = edge_gradients(image, driver="scharr", sigma=0.0)
    thinned = centerline_suppression(response, gx, gy)

    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.0), constrained_layout=True)
    panels = [
        ("input sharp steps", image, "gray"),
        ("VDM response band", response, "magma"),
        ("centerline-thinned VDM", thinned, "magma"),
    ]
    for ax, (title, data, cmap) in zip(axes, panels):
        ax.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_axis_off()

    out = Path("assets/sharp_edge_thinning_demo.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
