from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np
from scipy import ndimage as ndi

from .drivers import driving_energy
from .transform import vdm_transform


@dataclass(frozen=True)
class RigidTransform2D:
    """2D transform that maps moving coordinates into fixed coordinates."""

    angle_deg: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    score: float = float("inf")
    points: int = 0


@dataclass(frozen=True)
class RigidRegistrationConfig:
    """Search configuration for lightweight contour registration."""

    angle_range: float = 6.0
    angle_step: float = 1.0
    max_shift: int = 12
    shift_step: int = 1
    threshold: float = 0.55
    sigma: float = 1.0
    alpha: float = 0.40
    max_points: int = 2500
    driver: str = "scharr"
    pyramid_levels: int = 1
    refine_steps: int = 1
    robust_quantile: float = 0.90
    min_valid_fraction: float = 0.15
    confidence_power: float = 0.5


@dataclass(frozen=True)
class RigidRegistrationResult:
    """Registration result with diagnostics."""

    transform: RigidTransform2D
    fixed_confidence: np.ndarray
    moving_confidence: np.ndarray
    levels: tuple[RigidTransform2D, ...] = ()
    before_error: float = float("nan")
    after_error: float = float("nan")


def vdm_confidence_map(
    image: np.ndarray,
    *,
    driver: str = "scharr",
    sigma: float = 1.0,
    alpha: float = 0.40,
) -> np.ndarray:
    """Compute a VDM edge confidence map for registration."""
    energy = driving_energy(image, driver=driver, sigma=sigma, normalize=True)
    return vdm_transform(energy, tau="p95", alpha=alpha)


def contour_points(
    confidence: np.ndarray,
    *,
    threshold: float = 0.55,
    max_points: int = 2500,
) -> np.ndarray:
    """Return sampled contour coordinates as Nx2 `(x, y)` float points."""
    mask = np.asarray(confidence, dtype=float) >= threshold
    if not mask.any():
        return np.empty((0, 2), dtype=float)

    eroded = ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(2, 2))
    contour = mask & ~eroded
    ys, xs = np.nonzero(contour)
    if xs.size == 0:
        return np.empty((0, 2), dtype=float)

    points = np.column_stack([xs, ys]).astype(float)
    if points.shape[0] > max_points:
        step = int(np.ceil(points.shape[0] / max_points))
        points = points[::step]
    return points


def contour_points_weighted(
    confidence: np.ndarray,
    *,
    threshold: float = 0.55,
    max_points: int = 2500,
    confidence_power: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sampled contour points and confidence-derived weights."""
    conf = np.asarray(confidence, dtype=float)
    mask = conf >= threshold
    if not mask.any():
        return np.empty((0, 2), dtype=float), np.empty((0,), dtype=float)

    eroded = ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(2, 2))
    contour = mask & ~eroded
    ys, xs = np.nonzero(contour)
    if xs.size == 0:
        return np.empty((0, 2), dtype=float), np.empty((0,), dtype=float)

    points = np.column_stack([xs, ys]).astype(float)
    weights = np.maximum(conf[ys, xs] - threshold, 0.0)
    if confidence_power > 0:
        weights = np.power(weights + 1e-6, confidence_power)
    else:
        weights = np.ones_like(weights, dtype=float)

    if points.shape[0] > max_points:
        step = int(np.ceil(points.shape[0] / max_points))
        points = points[::step]
        weights = weights[::step]
    weights = weights / max(float(np.mean(weights)), 1e-9)
    return points, weights


def transform_points(
    points: np.ndarray,
    transform: RigidTransform2D,
    *,
    center: tuple[float, float],
) -> np.ndarray:
    """Apply a 2D rigid transform around `center`."""
    pts = np.asarray(points, dtype=float)
    if pts.size == 0:
        return pts.reshape(0, 2)

    theta = np.deg2rad(transform.angle_deg)
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    cx, cy = center
    x = pts[:, 0] - cx
    y = pts[:, 1] - cy
    out = np.empty_like(pts)
    out[:, 0] = c * x - s * y + cx + transform.tx
    out[:, 1] = s * x + c * y + cy + transform.ty
    return out


def warp_image_rigid(
    image: np.ndarray,
    transform: RigidTransform2D,
    *,
    output_shape: tuple[int, int] | None = None,
    order: int = 1,
) -> np.ndarray:
    """Warp moving image into fixed coordinates using a rigid transform."""
    img = np.asarray(image, dtype=float)
    if img.ndim != 2:
        raise ValueError("warp_image_rigid expects a 2D image")

    shape = output_shape or img.shape
    h, w = shape
    yy, xx = np.indices((h, w), dtype=float)
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    theta = np.deg2rad(transform.angle_deg)
    c = float(np.cos(theta))
    s = float(np.sin(theta))

    # Inverse mapping: fixed output coordinates -> moving input coordinates.
    x = xx - transform.tx - cx
    y = yy - transform.ty - cy
    src_x = c * x + s * y + cx
    src_y = -s * x + c * y + cy
    return ndi.map_coordinates(img, [src_y, src_x], order=order, mode="constant", cval=0.0)


def _angle_values(config: RigidRegistrationConfig) -> np.ndarray:
    if config.angle_step <= 0:
        return np.array([0.0])
    count = int(np.floor(config.angle_range / config.angle_step))
    return np.arange(-count, count + 1, dtype=float) * config.angle_step


def _shift_values(config: RigidRegistrationConfig) -> np.ndarray:
    step = max(1, int(config.shift_step))
    return np.arange(-int(config.max_shift), int(config.max_shift) + 1, step, dtype=float)


def _compose_transforms(base: RigidTransform2D, delta: RigidTransform2D) -> RigidTransform2D:
    return RigidTransform2D(
        angle_deg=base.angle_deg + delta.angle_deg,
        tx=base.tx + delta.tx,
        ty=base.ty + delta.ty,
        score=delta.score,
        points=delta.points,
    )


def _scaled_transform(transform: RigidTransform2D, scale: float) -> RigidTransform2D:
    return RigidTransform2D(
        angle_deg=transform.angle_deg,
        tx=transform.tx * scale,
        ty=transform.ty * scale,
        score=transform.score,
        points=transform.points,
    )


def _downsample(image: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return image
    smoothed = ndi.gaussian_filter(image, sigma=max(0.0, 0.5 * factor), mode="reflect")
    return smoothed[::factor, ::factor]


def _registration_error(
    fixed_confidence: np.ndarray,
    moving_confidence: np.ndarray,
    transform: RigidTransform2D,
) -> tuple[float, float]:
    before = float(np.mean(np.abs(fixed_confidence - moving_confidence)))
    aligned = warp_image_rigid(moving_confidence, transform, order=1)
    after = float(np.mean(np.abs(fixed_confidence - aligned)))
    return before, after


def register_rigid_contours(
    fixed_confidence: np.ndarray,
    moving_confidence: np.ndarray,
    *,
    config: RigidRegistrationConfig | None = None,
    angles: Iterable[float] | None = None,
    initial: RigidTransform2D | None = None,
) -> RigidTransform2D:
    """Register moving VDM contours to fixed VDM contours by distance-transform search."""
    cfg = config or RigidRegistrationConfig()
    fixed = np.asarray(fixed_confidence, dtype=float)
    moving = np.asarray(moving_confidence, dtype=float)
    if fixed.shape != moving.shape:
        raise ValueError("fixed and moving confidence maps must have the same shape")

    fixed_mask = fixed >= cfg.threshold
    if not fixed_mask.any():
        return RigidTransform2D(points=0)
    fixed_dt = ndi.distance_transform_edt(~fixed_mask)

    moving_points, weights = contour_points_weighted(
        moving,
        threshold=cfg.threshold,
        max_points=cfg.max_points,
        confidence_power=cfg.confidence_power,
    )
    if moving_points.shape[0] == 0:
        return RigidTransform2D(points=0)

    h, w = fixed.shape
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    base = initial or RigidTransform2D()
    angle_deltas = np.asarray(list(angles), dtype=float) if angles is not None else _angle_values(cfg)
    shifts = _shift_values(cfg)

    best = RigidTransform2D(
        angle_deg=base.angle_deg,
        tx=base.tx,
        ty=base.ty,
        points=int(moving_points.shape[0]),
    )
    min_valid = max(8, int(moving_points.shape[0] * cfg.min_valid_fraction))

    for angle_delta in angle_deltas:
        angle = base.angle_deg + float(angle_delta)
        rotated = transform_points(
            moving_points,
            RigidTransform2D(angle_deg=float(angle)),
            center=center,
        )
        for ty_delta in shifts:
            ty = base.ty + float(ty_delta)
            y = np.rint(rotated[:, 1] + ty).astype(int)
            valid_y = (y >= 0) & (y < h)
            if not valid_y.any():
                continue
            for tx_delta in shifts:
                tx = base.tx + float(tx_delta)
                x = np.rint(rotated[:, 0] + tx).astype(int)
                valid = valid_y & (x >= 0) & (x < w)
                if np.count_nonzero(valid) < min_valid:
                    continue
                distances = fixed_dt[y[valid], x[valid]]
                local_weights = weights[valid]
                weighted = distances * local_weights
                if 0.0 < cfg.robust_quantile < 1.0:
                    score = float(np.quantile(weighted, cfg.robust_quantile))
                else:
                    score = float(np.mean(weighted))
                if score < best.score:
                    best = RigidTransform2D(
                        angle_deg=float(angle),
                        tx=float(tx),
                        ty=float(ty),
                        score=score,
                        points=int(np.count_nonzero(valid)),
                    )
    return best


def refine_rigid_contours(
    fixed_confidence: np.ndarray,
    moving_confidence: np.ndarray,
    transform: RigidTransform2D,
    *,
    config: RigidRegistrationConfig | None = None,
) -> RigidTransform2D:
    """Refine an existing transform with progressively smaller local searches."""
    cfg = config or RigidRegistrationConfig()
    current = transform
    angle_step = max(float(cfg.angle_step) * 0.5, 0.125)
    shift_step = max(float(cfg.shift_step) * 0.5, 0.25)

    for _ in range(max(0, int(cfg.refine_steps))):
        local = replace(
            cfg,
            angle_range=max(angle_step, 0.125),
            angle_step=angle_step,
            max_shift=max(1, int(np.ceil(shift_step))),
            shift_step=1,
        )
        angles = np.array([-angle_step, 0.0, angle_step], dtype=float)
        candidates = []
        for dy in (-shift_step, 0.0, shift_step):
            for dx in (-shift_step, 0.0, shift_step):
                trial_initial = RigidTransform2D(
                    angle_deg=current.angle_deg,
                    tx=current.tx + dx,
                    ty=current.ty + dy,
                )
                candidates.append(
                    register_rigid_contours(
                        fixed_confidence,
                        moving_confidence,
                        config=local,
                        angles=angles,
                        initial=trial_initial,
                    )
                )
        current = min(candidates, key=lambda item: item.score)
        angle_step *= 0.5
        shift_step *= 0.5
    return current


def register_rigid_contours_pyramid(
    fixed_confidence: np.ndarray,
    moving_confidence: np.ndarray,
    *,
    config: RigidRegistrationConfig | None = None,
    initial: RigidTransform2D | None = None,
) -> tuple[RigidTransform2D, tuple[RigidTransform2D, ...]]:
    """Coarse-to-fine rigid registration over VDM confidence maps."""
    cfg = config or RigidRegistrationConfig()
    fixed = np.asarray(fixed_confidence, dtype=float)
    moving = np.asarray(moving_confidence, dtype=float)
    levels = max(1, int(cfg.pyramid_levels))
    factors = [2 ** i for i in range(levels - 1, -1, -1)]

    current = initial or RigidTransform2D()
    diagnostics: list[RigidTransform2D] = []
    previous_factor = 1

    for factor in factors:
        fixed_l = _downsample(fixed, factor)
        moving_l = _downsample(moving, factor)
        if factor != previous_factor:
            current = _scaled_transform(current, previous_factor / factor)

        level_cfg = replace(
            cfg,
            max_shift=max(1, int(np.ceil(cfg.max_shift / factor))),
            shift_step=max(1, int(np.ceil(cfg.shift_step / factor))),
            max_points=max(300, int(cfg.max_points / max(1, factor))),
        )
        current = register_rigid_contours(
            fixed_l,
            moving_l,
            config=level_cfg,
            initial=current,
        )
        current = refine_rigid_contours(fixed_l, moving_l, current, config=level_cfg)
        diagnostics.append(_scaled_transform(current, factor))
        previous_factor = factor

    final_transform = _scaled_transform(current, previous_factor)
    return final_transform, tuple(diagnostics)


def register_rigid_vdm(
    fixed_image: np.ndarray,
    moving_image: np.ndarray,
    *,
    config: RigidRegistrationConfig | None = None,
) -> tuple[RigidTransform2D, np.ndarray, np.ndarray]:
    """Compute VDM maps and estimate a rigid transform from moving to fixed."""
    result = register_rigid_vdm_result(fixed_image, moving_image, config=config)
    return result.transform, result.fixed_confidence, result.moving_confidence


def register_rigid_vdm_result(
    fixed_image: np.ndarray,
    moving_image: np.ndarray,
    *,
    config: RigidRegistrationConfig | None = None,
    initial: RigidTransform2D | None = None,
) -> RigidRegistrationResult:
    """Compute VDM maps and return a rigid registration result with diagnostics."""
    cfg = config or RigidRegistrationConfig()
    fixed_confidence = vdm_confidence_map(
        fixed_image,
        driver=cfg.driver,
        sigma=cfg.sigma,
        alpha=cfg.alpha,
    )
    moving_confidence = vdm_confidence_map(
        moving_image,
        driver=cfg.driver,
        sigma=cfg.sigma,
        alpha=cfg.alpha,
    )
    transform, levels = register_rigid_contours_pyramid(
        fixed_confidence,
        moving_confidence,
        config=cfg,
        initial=initial,
    )
    before_error, after_error = _registration_error(
        fixed_confidence,
        moving_confidence,
        transform,
    )
    return RigidRegistrationResult(
        transform=transform,
        fixed_confidence=fixed_confidence,
        moving_confidence=moving_confidence,
        levels=levels,
        before_error=before_error,
        after_error=after_error,
    )
