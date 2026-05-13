from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable

import numpy as np
from PIL import Image

from .ar import (
    cheap_gradient_overlay,
    overlay_contour,
    vdm_contour_mask,
    vdm_contour_mask_roi,
    vdm_contour_overlay,
)
from .stability import TemporalContourStabilizer, adaptive_roi_mask, confidence_colored_overlay


@dataclass(frozen=True)
class VideoOverlayConfig:
    """Parameters for frame-by-frame contour overlays."""

    method: str = "vdm"
    driver: str = "scharr"
    sigma: float = 1.1
    alpha: float = 0.7
    low: float = 0.68
    high: float = 0.86
    threshold: float = 0.25
    contour_width: int = 1
    color: tuple[float, float, float] = (0.0, 1.0, 0.35)
    thin: bool = False
    thin_tie_break: bool = True
    link_gaps: bool = False
    max_gap: int = 8
    link_angle_tolerance: float = 30.0
    link_min_support: float = 0.0
    link_bridge: str = "line"
    link_max_candidates: int = 4096
    link_max_links: int | None = None
    min_component_size: int = 0
    color_by_confidence: bool = False
    temporal_smoothing: bool = False
    temporal_response_decay: float = 0.72
    temporal_edge_decay: float = 0.82
    temporal_low: float = 0.35
    temporal_high: float = 0.55
    temporal_min_age: float = 0.25
    adaptive_roi: bool = False
    roi_padding: int = 12
    roi_min_area: int = 64


@dataclass(frozen=True)
class VideoOverlayStats:
    """Runtime summary for a processed frame sequence or video file."""

    frames: int
    width: int
    height: int
    processing_seconds: float

    @property
    def fps(self) -> float:
        if self.processing_seconds <= 0.0:
            return 0.0
        return self.frames / self.processing_seconds

    @property
    def ms_per_frame(self) -> float:
        if self.frames <= 0:
            return 0.0
        return 1000.0 * self.processing_seconds / self.frames


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("overlay output must be RGB-like")
    rgb = arr[..., :3]
    if np.issubdtype(rgb.dtype, np.floating):
        rgb = np.clip(rgb, 0.0, 1.0) * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def overlay_video_frame(
    frame: np.ndarray,
    *,
    config: VideoOverlayConfig | None = None,
    roi_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a contour overlay to one grayscale/RGB frame.

    Returns an 8-bit RGB overlay, the soft response map, and the binary contour.
    """
    config = config or VideoOverlayConfig()
    method = config.method.lower()
    if method == "vdm":
        overlay, response, contour = vdm_contour_overlay(
            frame,
            roi_mask=roi_mask,
            driver=config.driver,
            sigma=config.sigma,
            alpha=config.alpha,
            low=config.low,
            high=config.high,
            contour_width=config.contour_width,
            color=config.color,
            thin=config.thin,
            thin_tie_break=config.thin_tie_break,
            link_gaps=config.link_gaps,
            max_gap=config.max_gap,
            link_angle_tolerance=config.link_angle_tolerance,
            link_min_support=config.link_min_support,
            link_bridge=config.link_bridge,
            link_max_candidates=config.link_max_candidates,
            link_max_links=config.link_max_links,
            min_component_size=config.min_component_size,
            color_by_confidence=config.color_by_confidence,
        )
    elif method in {"gradient", "cheap_gradient"}:
        overlay, response, contour = cheap_gradient_overlay(
            frame,
            driver=config.driver,
            sigma=config.sigma,
            threshold=config.threshold,
            contour_width=config.contour_width,
        )
    else:
        raise ValueError("config.method must be 'vdm' or 'gradient'")
    return _to_uint8_rgb(overlay), response, contour


def _vdm_response_contour(
    frame: np.ndarray,
    config: VideoOverlayConfig,
    roi_mask: np.ndarray | None,
    *,
    roi_crop: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if roi_crop and roi_mask is not None:
        return vdm_contour_mask_roi(
            frame,
            roi_mask,
            padding=config.roi_padding,
            driver=config.driver,
            sigma=config.sigma,
            alpha=config.alpha,
            low=config.low,
            high=config.high,
            contour_width=config.contour_width,
            thin=config.thin,
            thin_tie_break=config.thin_tie_break,
            link_gaps=config.link_gaps,
            max_gap=config.max_gap,
            link_angle_tolerance=config.link_angle_tolerance,
            link_min_support=config.link_min_support,
            link_bridge=config.link_bridge,
            link_max_candidates=config.link_max_candidates,
            link_max_links=config.link_max_links,
            min_component_size=config.min_component_size,
        )
    return vdm_contour_mask(
        frame,
        roi_mask=roi_mask,
        driver=config.driver,
        sigma=config.sigma,
        alpha=config.alpha,
        low=config.low,
        high=config.high,
        contour_width=config.contour_width,
        thin=config.thin,
        thin_tie_break=config.thin_tie_break,
        link_gaps=config.link_gaps,
        max_gap=config.max_gap,
        link_angle_tolerance=config.link_angle_tolerance,
        link_min_support=config.link_min_support,
        link_bridge=config.link_bridge,
        link_max_candidates=config.link_max_candidates,
        link_max_links=config.link_max_links,
        min_component_size=config.min_component_size,
    )


def overlay_frame_sequence(
    frames: Iterable[np.ndarray],
    *,
    config: VideoOverlayConfig | None = None,
    roi_mask: np.ndarray | None = None,
) -> tuple[list[np.ndarray], VideoOverlayStats]:
    """Process an iterable of frames as a small video stream."""
    config = config or VideoOverlayConfig()
    overlays: list[np.ndarray] = []
    width = 0
    height = 0
    stabilizer = None
    if config.temporal_smoothing:
        stabilizer = TemporalContourStabilizer(
            response_decay=config.temporal_response_decay,
            edge_decay=config.temporal_edge_decay,
            low=config.temporal_low,
            high=config.temporal_high,
            min_age=config.temporal_min_age,
        )
    previous_contour = None
    start = perf_counter()
    for frame in frames:
        active_roi = roi_mask
        if config.adaptive_roi:
            active_roi = adaptive_roi_mask(
                frame.shape[:2],
                previous_contour=previous_contour,
                motion_mask=roi_mask,
                padding=config.roi_padding,
                min_area=config.roi_min_area,
                full_on_empty=True,
            )
        if stabilizer is not None:
            if config.method.lower() == "vdm":
                response, contour = _vdm_response_contour(
                    frame,
                    config,
                    active_roi,
                    roi_crop=config.adaptive_roi,
                )
            else:
                _, response, contour = overlay_video_frame(frame, config=config, roi_mask=active_roi)
            smoothed, stable = stabilizer.update(response, contour)
            if config.color_by_confidence:
                overlay = _to_uint8_rgb(confidence_colored_overlay(frame, stable, smoothed))
            else:
                overlay = _to_uint8_rgb(overlay_contour(frame, stable, color=config.color))
            previous_contour = stable
        else:
            if config.method.lower() == "vdm" and config.adaptive_roi:
                response, contour = _vdm_response_contour(
                    frame,
                    config,
                    active_roi,
                    roi_crop=True,
                )
                overlay = _to_uint8_rgb(
                    confidence_colored_overlay(frame, contour, response)
                    if config.color_by_confidence
                    else overlay_contour(frame, contour, color=config.color)
                )
                previous_contour = contour
            else:
                overlay, _, contour = overlay_video_frame(frame, config=config, roi_mask=active_roi)
                previous_contour = contour
        if not overlays:
            height, width = overlay.shape[:2]
        overlays.append(overlay)
    elapsed = perf_counter() - start
    return overlays, VideoOverlayStats(len(overlays), width, height, elapsed)


def save_overlay_gif(
    frames: Iterable[np.ndarray],
    output_path: str | Path,
    *,
    fps: float = 15.0,
    config: VideoOverlayConfig | None = None,
    roi_mask: np.ndarray | None = None,
) -> VideoOverlayStats:
    """Process frames and save the overlaid result as an animated GIF."""
    overlays, stats = overlay_frame_sequence(frames, config=config, roi_mask=roi_mask)
    if not overlays:
        raise ValueError("frames must contain at least one frame")
    duration_ms = max(1, int(round(1000.0 / max(fps, 1e-6))))
    pil_frames = [Image.fromarray(frame) for frame in overlays]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        output,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return stats


def process_video_file_cv2(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    config: VideoOverlayConfig | None = None,
    max_frames: int | None = None,
    display: bool = False,
) -> VideoOverlayStats:
    """Process an MP4/AVI/MOV file with OpenCV when it is installed.

    This is optional so the core package stays small. Install `opencv-python`
    when direct video files, windows, or camera adapters are needed.
    """
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError("process_video_file_cv2 requires opencv-python") from exc

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError(f"could not open video file: {input_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    writer = None
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output), fourcc, fps, (width, height))

    frames = 0
    stabilizer = None
    cfg = config or VideoOverlayConfig()
    if cfg.temporal_smoothing:
        stabilizer = TemporalContourStabilizer(
            response_decay=cfg.temporal_response_decay,
            edge_decay=cfg.temporal_edge_decay,
            low=cfg.temporal_low,
            high=cfg.temporal_high,
            min_age=cfg.temporal_min_age,
        )
    previous_contour = None
    start = perf_counter()
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            active_roi = None
            if cfg.adaptive_roi:
                active_roi = adaptive_roi_mask(
                    rgb.shape[:2],
                    previous_contour=previous_contour,
                    padding=cfg.roi_padding,
                    min_area=cfg.roi_min_area,
                    full_on_empty=True,
                )
            if stabilizer is not None:
                if cfg.method.lower() == "vdm":
                    response, contour = _vdm_response_contour(
                        rgb,
                        cfg,
                        active_roi,
                        roi_crop=cfg.adaptive_roi,
                    )
                else:
                    _, response, contour = overlay_video_frame(rgb, config=cfg, roi_mask=active_roi)
                smoothed, stable = stabilizer.update(response, contour)
                if cfg.color_by_confidence:
                    overlay_rgb = _to_uint8_rgb(confidence_colored_overlay(rgb, stable, smoothed))
                else:
                    overlay_rgb = _to_uint8_rgb(overlay_contour(rgb, stable, color=cfg.color))
                previous_contour = stable
            else:
                if cfg.method.lower() == "vdm" and cfg.adaptive_roi:
                    response, contour = _vdm_response_contour(
                        rgb,
                        cfg,
                        active_roi,
                        roi_crop=True,
                    )
                    overlay_rgb = _to_uint8_rgb(
                        confidence_colored_overlay(rgb, contour, response)
                        if cfg.color_by_confidence
                        else overlay_contour(rgb, contour, color=cfg.color)
                    )
                    previous_contour = contour
                else:
                    overlay_rgb, _, previous_contour = overlay_video_frame(
                        rgb,
                        config=cfg,
                        roi_mask=active_roi,
                    )
            overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
            if writer is not None:
                writer.write(overlay_bgr)
            if display:
                cv2.imshow("VDM Edge Overlay", overlay_bgr)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frames += 1
            if max_frames is not None and frames >= max_frames:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    elapsed = perf_counter() - start
    return VideoOverlayStats(frames, width, height, elapsed)
