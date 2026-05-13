from __future__ import annotations

import numpy as np

from .drivers import as_float_image


def registration_features(
    image: np.ndarray,
    edge_confidence: np.ndarray,
    *,
    channels=("intensity", "edge"),
) -> np.ndarray:
    """Stack deterministic feature channels for registration objectives."""
    img = as_float_image(image, normalize=True)
    edge = np.asarray(edge_confidence, dtype=float)
    parts = []
    for channel in channels:
        name = channel.lower()
        if name == "intensity":
            parts.append(img)
        elif name == "edge":
            parts.append(edge)
        elif name == "inverse_edge":
            parts.append(1.0 - edge)
        else:
            raise ValueError(f"unknown registration feature channel: {channel!r}")
    if not parts:
        raise ValueError("at least one feature channel is required")
    return np.stack(parts, axis=-1)
