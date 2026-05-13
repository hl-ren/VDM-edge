from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vdm_edge import PrimitiveFitConfig, fit_closed_shape, fit_polyline_primitives, primitives_to_svg_path


def sample_segment(a, b, n=28):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    return (1.0 - t)[:, None] * a + t[:, None] * b


def make_shapes():
    theta = np.linspace(0, 2 * np.pi, 140)
    circle = np.column_stack([55 + 28 * np.cos(theta), 55 + 28 * np.sin(theta)])
    ellipse = np.column_stack([150 + 38 * np.cos(theta), 58 + 18 * np.sin(theta)])
    square_vertices = np.array([[32, 125], [88, 125], [88, 181], [32, 181]], dtype=float)
    trapezoid_vertices = np.array([[132, 124], [204, 124], [188, 181], [146, 181]], dtype=float)
    square = np.vstack([sample_segment(a, b) for a, b in zip(square_vertices, np.roll(square_vertices, -1, axis=0))])
    square = np.vstack([square, square[0]])
    trapezoid = np.vstack([sample_segment(a, b) for a, b in zip(trapezoid_vertices, np.roll(trapezoid_vertices, -1, axis=0))])
    trapezoid = np.vstack([trapezoid, trapezoid[0]])
    return [
        ("circle", circle),
        ("ellipse", ellipse),
        ("square", square),
        ("trapezoid", trapezoid),
    ]


def main() -> None:
    config = PrimitiveFitConfig(circle_error=1.2, ellipse_error=1.8, polygon_error=1.4)
    shapes = make_shapes()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), constrained_layout=True)
    axes[0].set_title("sampled contour points")
    axes[1].set_title("recognized primitives")
    for ax in axes:
        ax.set_facecolor("white")
        ax.set_xlim(0, 230)
        ax.set_ylim(205, 15)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    for name, points in shapes:
        axes[0].plot(points[:, 0], points[:, 1], ".", markersize=2.2, label=name)
        shape = fit_closed_shape(points, config=config)
        primitives = fit_polyline_primitives(points, config=config)
        if shape is not None:
            axes[1].text(points[:, 0].mean(), points[:, 1].mean(), shape.kind, ha="center", va="center")
        for primitive in primitives:
            if primitive.kind == "line":
                pts = np.asarray(primitive.points, dtype=float)
                axes[1].plot(pts[:, 0], pts[:, 1], color="#111111", linewidth=2.0)
            elif primitive.kind in {"circle", "ellipse"}:
                axes[1].plot(points[:, 0], points[:, 1], color="#0066cc", linewidth=2.0)
            else:
                pts = np.asarray(primitive.points[:3], dtype=float)
                axes[1].plot(pts[:, 0], pts[:, 1], color="#cc5500", linewidth=2.0)

    axes[0].legend(loc="lower right", frameon=False)
    out = Path("assets/shape_vectorization_demo.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
