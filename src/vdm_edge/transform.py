from __future__ import annotations

import numpy as np


def resolve_scale(
    energy: np.ndarray,
    tau: float | str = "p95",
    *,
    alpha: float = 0.15,
    q: float = 95.0,
    eps: float = 1e-12,
) -> float:
    """Resolve numeric VDM resistance scale from robust energy statistics."""
    y = np.asarray(energy, dtype=float)
    finite = y[np.isfinite(y) & (y > 0)]
    if finite.size == 0:
        return eps

    if isinstance(tau, str):
        key = tau.lower()
        if key.startswith("p"):
            pct = q if key == "p" else float(key[1:])
            scale = np.percentile(finite, pct)
        elif key in {"median", "med"}:
            scale = np.median(finite)
        elif key in {"mean", "avg"}:
            scale = np.mean(finite)
        else:
            raise ValueError(f"unknown tau rule: {tau!r}")
        return max(float(alpha) * float(scale), eps)

    return max(float(tau), eps)


def vdm_transform(
    energy: np.ndarray,
    tau: float | str = "p95",
    *,
    alpha: float = 0.15,
    q: float = 95.0,
    mode: str = "soft",
    m: float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Map nonnegative local energy to a [0, 1] boundary-confidence field."""
    y = np.maximum(np.nan_to_num(np.asarray(energy, dtype=float)), 0.0)
    name = mode.lower()

    if name in {"soft", "no_threshold", "saturation"}:
        scale = resolve_scale(y, tau, alpha=alpha, q=q, eps=eps)
        out = y / (y + scale)
    elif name in {"phase", "threshold", "critical"}:
        yc = resolve_scale(y, tau, alpha=alpha, q=q, eps=eps)
        out = np.zeros_like(y)
        active = y > yc
        out[active] = 1.0 - np.power(yc / np.maximum(y[active], eps), 1.0 / max(m, eps))
    elif name in {"power_soft", "vdm_power"}:
        scale = resolve_scale(y, tau, alpha=alpha, q=q, eps=eps)
        r = np.power(y / scale, 1.0 / max(m, eps))
        out = r / (1.0 + r)
    else:
        raise ValueError(f"unknown transform mode: {mode!r}")

    return np.clip(np.nan_to_num(out, copy=False), 0.0, 1.0)


def phase_transform(
    energy: np.ndarray,
    *,
    yc: float | str = "p95",
    alpha: float = 0.15,
    q: float = 95.0,
    m: float = 1.0,
) -> np.ndarray:
    return vdm_transform(energy, tau=yc, alpha=alpha, q=q, mode="phase", m=m)
