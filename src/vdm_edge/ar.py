from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .drivers import _SCHARR_X, _SCHARR_Y
from .drivers import as_float_image, driving_energy
from .linking import link_edge_gaps
from .stability import confidence_colored_overlay, filter_edge_components, roi_bounds
from .threshold import centerline_suppression, hysteresis_threshold, normalize01
from .transform import vdm_transform


def mask_contour(mask: np.ndarray, *, width: int = 1) -> np.ndarray:
    """Return a binary contour around a mask."""
    binary = np.asarray(mask, dtype=bool)
    if width <= 0:
        return binary
    structure = ndi.generate_binary_structure(2, 2)
    dilated = ndi.binary_dilation(binary, structure=structure, iterations=width)
    eroded = ndi.binary_erosion(binary, structure=structure, iterations=width)
    return dilated ^ eroded


def overlay_contour(
    image: np.ndarray,
    contour: np.ndarray,
    *,
    color=(0.0, 1.0, 0.35),
    alpha: float = 0.85,
) -> np.ndarray:
    """Blend a colored contour onto a grayscale or RGB image."""
    img = np.asarray(image, dtype=float)
    if img.ndim == 2:
        base = np.repeat(as_float_image(img, normalize=True)[..., None], 3, axis=2)
    elif img.ndim == 3 and img.shape[2] >= 3:
        base = img[..., :3].astype(float)
        if base.max(initial=0.0) > 1.0:
            base = base / 255.0
        base = np.clip(base, 0.0, 1.0)
    else:
        raise ValueError("image must be grayscale or RGB-like")

    line = np.asarray(contour, dtype=bool)
    if line.shape != base.shape[:2]:
        raise ValueError("contour shape must match image height and width")

    out = base.copy()
    tint = np.asarray(color, dtype=float)
    out[line] = (1.0 - alpha) * out[line] + alpha * tint
    return np.clip(out, 0.0, 1.0)


def edge_gradients(
    image: np.ndarray,
    *,
    driver: str = "scharr",
    sigma: float = 1.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return signed gx, gy gradients used for edge localization."""
    img = as_float_image(image, normalize=True)
    if sigma is not None and sigma > 0:
        img = ndi.gaussian_filter(img, sigma=float(sigma), mode="reflect")
    name = driver.lower().replace("-", "_")
    if name == "sobel":
        gx = ndi.sobel(img, axis=1, mode="reflect") / 8.0
        gy = ndi.sobel(img, axis=0, mode="reflect") / 8.0
    elif name == "scharr":
        gx = ndi.convolve(img, _SCHARR_X, mode="reflect")
        gy = ndi.convolve(img, _SCHARR_Y, mode="reflect")
    else:
        gy, gx = np.gradient(img)
    return gx, gy


def _energy_and_gradients(
    image: np.ndarray,
    *,
    driver: str,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    img = as_float_image(image, normalize=True)
    if sigma is not None and sigma > 0:
        img = ndi.gaussian_filter(img, sigma=float(sigma), mode="reflect")
    name = driver.lower().replace("-", "_")
    if name == "scharr":
        gx = ndi.convolve(img, _SCHARR_X, mode="reflect")
        gy = ndi.convolve(img, _SCHARR_Y, mode="reflect")
        return gx * gx + gy * gy, gx, gy
    if name == "sobel":
        gx = ndi.sobel(img, axis=1, mode="reflect") / 8.0
        gy = ndi.sobel(img, axis=0, mode="reflect") / 8.0
        return gx * gx + gy * gy, gx, gy
    if name in {"central", "central_diff", "gradient"}:
        gy, gx = np.gradient(img)
        return gx * gx + gy * gy, gx, gy
    return driving_energy(image, driver=driver, sigma=sigma), None, None


def vdm_contour_mask(
    image: np.ndarray,
    *,
    roi_mask: np.ndarray | None = None,
    driver: str = "scharr",
    sigma: float = 1.1,
    alpha: float = 0.7,
    low: float = 0.68,
    high: float = 0.86,
    contour_width: int = 1,
    thin: bool = False,
    thin_tie_break: bool = True,
    link_gaps: bool = False,
    max_gap: int = 8,
    link_angle_tolerance: float = 30.0,
    link_min_support: float = 0.0,
    link_bridge: str = "line",
    link_max_candidates: int = 4096,
    link_max_links: int | None = None,
    min_component_size: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a lightweight VDM response and contour mask.

    The optional `thin` path applies vectorized ridge-center suppression to
    avoid double parallel lines on sharp step edges.
    """
    energy, gx, gy = _energy_and_gradients(image, driver=driver, sigma=sigma)
    confidence = vdm_transform(energy, tau="p95", alpha=alpha)
    response = confidence
    if thin:
        if gx is None or gy is None:
            gx, gy = edge_gradients(image, driver=driver, sigma=sigma)
        response = centerline_suppression(confidence, gx, gy, tie_break=thin_tie_break)
    edges = hysteresis_threshold(response, low=low, high=high)
    if roi_mask is not None:
        roi = np.asarray(roi_mask, dtype=bool)
        if roi.shape != edges.shape:
            raise ValueError("roi_mask shape must match image height and width")
        edges &= roi
    if link_gaps:
        edges = link_edge_gaps(
            edges,
            response,
            max_gap=max_gap,
            angle_tolerance_deg=link_angle_tolerance,
            min_support=link_min_support,
            bridge=link_bridge,
            max_candidates=link_max_candidates,
            max_links=link_max_links,
        )
        if roi_mask is not None:
            edges &= roi
    if min_component_size > 1:
        edges = filter_edge_components(edges, min_size=min_component_size)
    contour = mask_contour(edges, width=contour_width)
    return response, contour


def vdm_contour_overlay(
    image: np.ndarray,
    *,
    roi_mask: np.ndarray | None = None,
    driver: str = "scharr",
    sigma: float = 1.1,
    alpha: float = 0.7,
    low: float = 0.68,
    high: float = 0.86,
    contour_width: int = 1,
    color=(0.0, 1.0, 0.35),
    thin: bool = False,
    thin_tie_break: bool = True,
    link_gaps: bool = False,
    max_gap: int = 8,
    link_angle_tolerance: float = 30.0,
    link_min_support: float = 0.0,
    link_bridge: str = "line",
    link_max_candidates: int = 4096,
    link_max_links: int | None = None,
    min_component_size: int = 0,
    color_by_confidence: bool = False,
    persistence: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a lightweight VDM edge map and return an AR-style contour overlay."""
    response, contour = vdm_contour_mask(
        image,
        roi_mask=roi_mask,
        driver=driver,
        sigma=sigma,
        alpha=alpha,
        low=low,
        high=high,
        contour_width=contour_width,
        thin=thin,
        thin_tie_break=thin_tie_break,
        link_gaps=link_gaps,
        max_gap=max_gap,
        link_angle_tolerance=link_angle_tolerance,
        link_min_support=link_min_support,
        link_bridge=link_bridge,
        link_max_candidates=link_max_candidates,
        link_max_links=link_max_links,
        min_component_size=min_component_size,
    )
    if color_by_confidence:
        overlay = confidence_colored_overlay(
            image,
            contour,
            response,
            persistence=persistence,
        )
    else:
        overlay = overlay_contour(image, contour, color=color)
    return overlay, response, contour


def vdm_contour_overlay_roi(
    image: np.ndarray,
    roi_mask: np.ndarray,
    *,
    padding: int = 8,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute VDM overlay only inside a padded ROI and paste it back."""
    img = np.asarray(image)
    if img.ndim not in {2, 3}:
        raise ValueError("image must be grayscale or RGB-like")
    roi = np.asarray(roi_mask, dtype=bool)
    if roi.shape != img.shape[:2]:
        raise ValueError("roi_mask shape must match image height and width")

    overlay = overlay_contour(img, np.zeros(roi.shape, dtype=bool), alpha=0.0)
    response, contour = vdm_contour_mask_roi(
        img,
        roi,
        padding=padding,
        **kwargs,
    )
    if kwargs.get("color_by_confidence", False):
        overlay = confidence_colored_overlay(
            img,
            contour,
            response,
            persistence=kwargs.get("persistence"),
        )
    else:
        overlay = overlay_contour(img, contour, color=kwargs.get("color", (0.0, 1.0, 0.35)))
    return overlay, response, contour


def vdm_contour_mask_roi(
    image: np.ndarray,
    roi_mask: np.ndarray,
    *,
    padding: int = 8,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute VDM response and contour only inside a padded ROI."""
    img = np.asarray(image)
    if img.ndim not in {2, 3}:
        raise ValueError("image must be grayscale or RGB-like")
    roi = np.asarray(roi_mask, dtype=bool)
    if roi.shape != img.shape[:2]:
        raise ValueError("roi_mask shape must match image height and width")

    response = np.zeros(roi.shape, dtype=float)
    contour = np.zeros(roi.shape, dtype=bool)
    bounds = roi_bounds(roi, padding=padding, shape=roi.shape)
    if bounds is None:
        return response, contour

    ys, xs = bounds
    crop = img[ys, xs]
    crop_roi = roi[ys, xs]
    mask_kwargs = dict(kwargs)
    mask_kwargs.pop("color", None)
    mask_kwargs.pop("color_by_confidence", None)
    mask_kwargs.pop("persistence", None)
    crop_response, crop_contour = vdm_contour_mask(
        crop,
        roi_mask=crop_roi,
        **mask_kwargs,
    )
    response[ys, xs] = crop_response
    contour[ys, xs] = crop_contour
    return response, contour


def cheap_gradient_overlay(
    image: np.ndarray,
    *,
    driver: str = "scharr",
    sigma: float = 0.7,
    threshold: float = 0.25,
    contour_width: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Baseline overlay using max-normalized local gradient energy."""
    energy = driving_energy(image, driver=driver, sigma=sigma)
    response = normalize01(energy, percentile=None)
    edges = response >= threshold
    contour = mask_contour(edges, width=contour_width)
    overlay = overlay_contour(image, contour, color=(1.0, 0.72, 0.05))
    return overlay, response, contour
