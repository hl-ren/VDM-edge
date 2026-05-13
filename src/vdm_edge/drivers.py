from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


_SCHARR_X = np.array(
    [[3.0, 0.0, -3.0], [10.0, 0.0, -10.0], [3.0, 0.0, -3.0]], dtype=float
) / 32.0
_SCHARR_Y = _SCHARR_X.T


def as_float_image(image: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    """Return a finite 2D float image, optionally scaled to [0, 1]."""
    arr = np.asarray(image, dtype=float)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    if arr.ndim != 2:
        raise ValueError("image must be a 2D array or an RGB-like 3D array")
    arr = np.nan_to_num(arr, copy=False)
    if normalize:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if hi > lo:
            arr = (arr - lo) / (hi - lo)
        else:
            arr = np.zeros_like(arr, dtype=float)
    return arr


def _smooth(image: np.ndarray, sigma: float | None) -> np.ndarray:
    if sigma is None or sigma <= 0:
        return image
    return ndi.gaussian_filter(image, sigma=float(sigma), mode="reflect")


def central_diff_energy(image: np.ndarray, *, sigma: float = 0.0) -> np.ndarray:
    img = _smooth(image, sigma)
    gy, gx = np.gradient(img)
    return gx * gx + gy * gy


def sobel_energy(image: np.ndarray, *, sigma: float = 0.0) -> np.ndarray:
    img = _smooth(image, sigma)
    gx = ndi.sobel(img, axis=1, mode="reflect") / 8.0
    gy = ndi.sobel(img, axis=0, mode="reflect") / 8.0
    return gx * gx + gy * gy


def scharr_energy(image: np.ndarray, *, sigma: float = 0.0) -> np.ndarray:
    img = _smooth(image, sigma)
    gx = ndi.convolve(img, _SCHARR_X, mode="reflect")
    gy = ndi.convolve(img, _SCHARR_Y, mode="reflect")
    return gx * gx + gy * gy


def local_variance_energy(image: np.ndarray, *, radius: int = 3, sigma: float = 0.0) -> np.ndarray:
    img = _smooth(image, sigma)
    size = max(1, int(radius) * 2 + 1)
    mean = ndi.uniform_filter(img, size=size, mode="reflect")
    mean_sq = ndi.uniform_filter(img * img, size=size, mode="reflect")
    return np.maximum(mean_sq - mean * mean, 0.0)


def structure_tensor_energy(image: np.ndarray, *, sigma: float = 1.0, rho: float = 2.0) -> np.ndarray:
    img = _smooth(image, sigma)
    gy, gx = np.gradient(img)
    jxx = ndi.gaussian_filter(gx * gx, sigma=rho, mode="reflect")
    jyy = ndi.gaussian_filter(gy * gy, sigma=rho, mode="reflect")
    jxy = ndi.gaussian_filter(gx * gy, sigma=rho, mode="reflect")
    trace = jxx + jyy
    det_term = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    lambda_max = 0.5 * (trace + det_term)
    return np.maximum(lambda_max, 0.0)


def multiscale_energy(
    image: np.ndarray,
    *,
    base_driver: str = "scharr",
    sigmas: tuple[float, ...] = (0.0, 1.0, 2.0),
) -> np.ndarray:
    energies = [
        driving_energy(image, driver=base_driver, sigma=s, normalize=False)
        for s in sigmas
    ]
    return np.maximum.reduce(energies)


def driving_energy(
    image: np.ndarray,
    *,
    driver: str = "scharr",
    sigma: float = 1.0,
    normalize: bool = True,
    **kwargs,
) -> np.ndarray:
    """Compute a nonnegative local driving energy field."""
    img = as_float_image(image, normalize=normalize)
    name = driver.lower().replace("-", "_")

    if name in {"central", "central_diff", "gradient"}:
        energy = central_diff_energy(img, sigma=sigma)
    elif name == "sobel":
        energy = sobel_energy(img, sigma=sigma)
    elif name == "scharr":
        energy = scharr_energy(img, sigma=sigma)
    elif name in {"variance", "local_variance"}:
        energy = local_variance_energy(img, sigma=sigma, radius=kwargs.get("radius", 3))
    elif name in {"tensor", "structure_tensor"}:
        energy = structure_tensor_energy(
            img, sigma=sigma, rho=float(kwargs.get("rho", 2.0))
        )
    elif name == "multiscale":
        energy = multiscale_energy(
            img,
            base_driver=kwargs.get("base_driver", "scharr"),
            sigmas=tuple(kwargs.get("sigmas", (0.0, 1.0, 2.0))),
        )
    else:
        raise ValueError(f"unknown driver: {driver!r}")

    return np.maximum(np.nan_to_num(energy, copy=False), 0.0)
