from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from vdm_edge import (
    VideoOverlayConfig,
    overlay_frame_sequence,
    process_video_file_cv2,
)


def synthetic_video_frames(count: int = 48, height: int = 180, width: int = 240):
    yy, xx = np.indices((height, width))
    for i in range(count):
        t = i / max(1, count - 1)
        frame = np.zeros((height, width, 3), dtype=float)
        frame[..., 0] = 0.12 + 0.22 * xx / width
        frame[..., 1] = 0.15 + 0.18 * yy / height
        frame[..., 2] = 0.22 + 0.10 * np.sin((xx + 2.0 * i) / 17.0)

        cx = int(34 + t * (width - 76))
        cy = int(54 + 18 * np.sin(2.0 * np.pi * t))
        frame[cy : cy + 66, cx : cx + 48, :] = (0.78, 0.78, 0.70)
        frame[cy + 8 : cy + 24, cx + 10 : cx + 36, :] = (0.16, 0.22, 0.36)

        ring = (xx - (172 - 20 * np.sin(2.0 * np.pi * t))) ** 2 + (yy - 92) ** 2
        frame[ring < 28**2] = (0.18, 0.52, 0.82)
        frame[ring < 16**2] = (0.10, 0.16, 0.24)

        stripe = np.abs((yy - 128) - 0.35 * (xx - 36)) < 3.0
        frame[stripe] = (0.86, 0.36, 0.18)

        yield np.clip(frame * 255.0, 0, 255).astype(np.uint8)


def save_gif(frames: list[np.ndarray], path: Path, fps: float = 15.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1, int(round(1000.0 / fps)))
    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=duration, loop=0)


def save_contact_sheet(originals: list[np.ndarray], overlays: list[np.ndarray], path: Path) -> None:
    picks = np.linspace(0, len(overlays) - 1, 6).astype(int)
    h, w = overlays[0].shape[:2]
    sheet = Image.new("RGB", (w * len(picks), h * 2), (20, 24, 28))
    draw = ImageDraw.Draw(sheet)
    for col, idx in enumerate(picks):
        x = col * w
        sheet.paste(Image.fromarray(originals[idx]), (x, 0))
        sheet.paste(Image.fromarray(overlays[idx]), (x, h))
        draw.text((x + 6, 6), f"frame {idx}", fill=(235, 240, 245))
        draw.text((x + 6, h + 6), "VDM overlay", fill=(120, 255, 170))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply VDM contour overlay to a video-like stream.")
    parser.add_argument("input", nargs="?", help="optional MP4/AVI/MOV path; requires opencv-python")
    parser.add_argument("--output", default=None, help="output video path for file input")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--display", action="store_true", help="show an OpenCV preview window")
    parser.add_argument("--gif", default="assets/video_overlay_demo.gif")
    parser.add_argument("--sheet", default="assets/video_overlay_demo.png")
    args = parser.parse_args()

    config = VideoOverlayConfig(
        sigma=0.9,
        alpha=0.55,
        low=0.55,
        high=0.76,
        thin=True,
        contour_width=0,
        link_gaps=True,
        max_gap=6,
        min_component_size=8,
        color_by_confidence=True,
        temporal_smoothing=True,
        adaptive_roi=True,
        roi_padding=14,
    )
    if args.input:
        stats = process_video_file_cv2(
            args.input,
            args.output,
            config=config,
            max_frames=args.max_frames,
            display=args.display,
        )
        print(
            f"processed {stats.frames} frames at {stats.width}x{stats.height}; "
            f"{stats.ms_per_frame:.2f} ms/frame, {stats.fps:.1f} fps"
        )
        return

    originals = list(synthetic_video_frames(count=args.max_frames or 48))
    overlays, stats = overlay_frame_sequence(originals, config=config)
    save_gif(overlays, Path(args.gif))
    save_contact_sheet(originals, overlays, Path(args.sheet))
    print(
        f"wrote {args.gif} and {args.sheet}; "
        f"{stats.ms_per_frame:.2f} ms/frame, {stats.fps:.1f} fps"
    )


if __name__ == "__main__":
    main()
