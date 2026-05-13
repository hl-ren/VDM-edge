from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vdm_edge import PrimitiveFitConfig, fit_closed_shape, fit_polyline_primitives


def sample_line(a, b, n=32):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    return (1.0 - t)[:, None] * a + t[:, None] * b


def line_with_tiny_notch():
    return np.array(
        [[15, 30], [70, 30], [74, 33], [78, 30], [145, 30]],
        dtype=float,
    )


def two_arc_splice():
    theta1 = np.linspace(np.deg2rad(205), np.deg2rad(318), 52)
    theta2 = np.linspace(np.deg2rad(238), np.deg2rad(112), 54)
    arc1 = np.column_stack([55 + 34 * np.cos(theta1), 70 + 34 * np.sin(theta1)])
    arc2 = np.column_stack([96 + 28 * np.cos(theta2), 76 + 28 * np.sin(theta2)])
    return np.vstack([arc1, arc2])


def free_curve():
    x = np.linspace(15, 150, 120)
    y = 74 + 18 * np.sin(x / 28.0) + 0.055 * (x - 80)
    return np.column_stack([x, y])


def noisy_ellipse():
    theta = np.linspace(0.0, 2.0 * np.pi, 160)
    rng = np.random.default_rng(12)
    r_noise = 0.6 * np.sin(7 * theta) + 0.25 * rng.normal(size=theta.shape)
    x = 82 + (46 + r_noise) * np.cos(theta)
    y = 72 + (22 + 0.5 * r_noise) * np.sin(theta)
    return np.column_stack([x, y])


def trapezoid_with_ticks():
    vertices = np.array([[25, 38], [142, 38], [122, 112], [44, 112]], dtype=float)
    contour = np.vstack([sample_line(a, b, 36) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))])
    # Tiny human-drawing ticks that should not dominate the main shape.
    ticks = np.array([[83, 38], [86, 34], [89, 38]], dtype=float)
    insert = len(contour) // 4
    contour = np.vstack([contour[:insert], ticks, contour[insert:], contour[0]])
    return contour


def rounded_rect():
    pts = []
    r = 18
    cx0, cx1 = 42, 134
    cy0, cy1 = 42, 112
    pts.append(sample_line((cx0, cy0 - r), (cx1, cy0 - r), 26))
    for cx, cy, a0, a1 in [
        (cx1, cy0, -90, 0),
        (cx1, cy1, 0, 90),
        (cx0, cy1, 90, 180),
        (cx0, cy0, 180, 270),
    ]:
        theta = np.linspace(np.deg2rad(a0), np.deg2rad(a1), 24, endpoint=False)
        pts.append(np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta)]))
        if a1 == 0:
            pts.append(sample_line((cx1 + r, cy0), (cx1 + r, cy1), 24))
        elif a1 == 90:
            pts.append(sample_line((cx1, cy1 + r), (cx0, cy1 + r), 26))
        elif a1 == 180:
            pts.append(sample_line((cx0 - r, cy1), (cx0 - r, cy0), 24))
    contour = np.vstack(pts)
    return np.vstack([contour, contour[0]])


CASES = [
    ("tiny notch on long line", line_with_tiny_notch()),
    ("two arc splice", two_arc_splice()),
    ("free curve", free_curve()),
    ("noisy ellipse", noisy_ellipse()),
    ("trapezoid with ticks", trapezoid_with_ticks()),
    ("rounded rectangle", rounded_rect()),
]


def draw_primitive(ax, primitive):
    if primitive.kind == "line":
        pts = np.asarray(primitive.points, dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], color="#111111", linewidth=2.0)
    elif primitive.kind == "arc":
        pts = np.asarray(primitive.points[:3], dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], color="#0066cc", linewidth=2.0)
    elif primitive.kind == "quadratic":
        p0, p1, p2 = [np.asarray(p, dtype=float) for p in primitive.points]
        t = np.linspace(0, 1, 48)
        curve = ((1 - t) ** 2)[:, None] * p0 + (2 * (1 - t) * t)[:, None] * p1 + (t**2)[:, None] * p2
        ax.plot(curve[:, 0], curve[:, 1], color="#cc5500", linewidth=2.0)
    elif primitive.kind == "cubic":
        p0, p1, p2, p3 = [np.asarray(p, dtype=float) for p in primitive.points]
        t = np.linspace(0, 1, 64)
        curve = (
            ((1 - t) ** 3)[:, None] * p0
            + (3 * (1 - t) ** 2 * t)[:, None] * p1
            + (3 * (1 - t) * t**2)[:, None] * p2
            + (t**3)[:, None] * p3
        )
        ax.plot(curve[:, 0], curve[:, 1], color="#8a2be2", linewidth=2.0)
    elif primitive.kind in {"circle", "ellipse"}:
        # The sampled contour is already shown; shape label carries the class.
        pass


def main() -> None:
    config = PrimitiveFitConfig(
        line_error=1.6,
        arc_error=1.6,
        bezier_error=1.7,
        cubic_error=1.45,
        min_primitive_length=6.0,
        arc_split_error=1.9,
        split_error=2.3,
        polygon_error=1.6,
        ellipse_error=2.1,
        simplify_polygon_tolerance=5.0,
    )
    fig, axes = plt.subplots(len(CASES), 2, figsize=(9.5, 2.25 * len(CASES)), constrained_layout=True)
    stats = {}
    for row, (name, points) in enumerate(CASES):
        primitives = fit_polyline_primitives(points, config=config)
        shape = fit_closed_shape(points, config=config)
        kinds = [p.kind for p in primitives]
        stats[name] = {
            "input_points": int(len(points)),
            "primitive_count": int(len(primitives)),
            "primitive_kinds": kinds,
            "shape": shape.kind if shape is not None else None,
        }
        axes[row, 0].plot(points[:, 0], points[:, 1], ".", markersize=2.0, color="#333333")
        axes[row, 0].set_title(name)
        axes[row, 1].plot(points[:, 0], points[:, 1], ".", markersize=1.0, color="#dddddd")
        for primitive in primitives:
            draw_primitive(axes[row, 1], primitive)
        label = ", ".join(kinds)
        if shape is not None:
            label = f"{shape.kind}; {label}"
        axes[row, 1].set_title(label)
        for ax in axes[row]:
            ax.set_aspect("equal", adjustable="box")
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.set_yticks([])

    out = Path("assets/vectorization_stress_demo.png")
    stats_path = Path("assets/vectorization_stress_stats.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(f"wrote {stats_path}")
    for name, item in stats.items():
        print(f"{name}: {item['primitive_count']} primitives, {item['primitive_kinds']}, shape={item['shape']}")


if __name__ == "__main__":
    main()
