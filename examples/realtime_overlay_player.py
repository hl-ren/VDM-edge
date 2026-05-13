from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from time import perf_counter
from typing import Iterator

import numpy as np
from PIL import Image, ImageSequence, ImageTk

from vdm_edge import VideoOverlayConfig, overlay_video_frame
from video_overlay_demo import synthetic_video_frames


def gif_frames(path: str | Path, *, max_frames: int | None = None) -> Iterator[np.ndarray]:
    image = Image.open(path)
    count = 0
    for frame in ImageSequence.Iterator(image):
        yield np.asarray(frame.convert("RGB"))
        count += 1
        if max_frames is not None and count >= max_frames:
            break


def cv2_video_frames(path: str | Path, *, max_frames: int | None = None) -> Iterator[np.ndarray]:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("MP4/AVI/MOV playback requires opencv-python") from exc

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"could not open video file: {path}")
    count = 0
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            count += 1
            if max_frames is not None and count >= max_frames:
                break
    finally:
        capture.release()


def load_frames(path: str | None, *, max_frames: int | None) -> list[np.ndarray]:
    if not path:
        return list(synthetic_video_frames(count=max_frames or 180, height=180, width=240))
    suffix = Path(path).suffix.lower()
    if suffix == ".gif":
        return list(gif_frames(path, max_frames=max_frames))
    return list(cv2_video_frames(path, max_frames=max_frames))


def benchmark(frames: list[np.ndarray], config: VideoOverlayConfig) -> tuple[float, float]:
    start = perf_counter()
    for frame in frames:
        overlay_video_frame(frame, config=config)
    seconds = perf_counter() - start
    fps = len(frames) / seconds if seconds > 0.0 else 0.0
    ms = 1000.0 * seconds / len(frames) if frames else 0.0
    return ms, fps


def play_realtime(
    frames: list[np.ndarray],
    *,
    config: VideoOverlayConfig,
    target_fps: float,
    title: str = "VDM Edge realtime overlay",
) -> None:
    import tkinter as tk

    if not frames:
        raise ValueError("no frames to play")

    root = tk.Tk()
    root.title(title)
    label = tk.Label(root)
    label.pack()
    status = tk.Label(root, anchor="w")
    status.pack(fill="x")

    frame_period_ms = max(1, int(round(1000.0 / max(target_fps, 1e-6))))
    timings: deque[float] = deque(maxlen=30)
    state = {"index": 0, "photo": None}

    def tick() -> None:
        frame = frames[state["index"] % len(frames)]
        start = perf_counter()
        overlay, _, _ = overlay_video_frame(frame, config=config)
        elapsed = perf_counter() - start
        timings.append(elapsed)
        photo = ImageTk.PhotoImage(Image.fromarray(overlay))
        state["photo"] = photo
        label.configure(image=photo)
        avg = sum(timings) / len(timings)
        status.configure(
            text=(
                f"frame {state['index'] % len(frames) + 1}/{len(frames)}  "
                f"processing {avg * 1000.0:.2f} ms/frame  "
                f"{(1.0 / avg) if avg > 0.0 else 0.0:.1f} processing fps"
            )
        )
        state["index"] += 1
        root.after(frame_period_ms, tick)

    root.after(0, tick)
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Realtime VDM contour overlay player.")
    parser.add_argument("input", nargs="?", help="optional GIF/MP4/AVI/MOV video path")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--benchmark", action="store_true", help="process frames without opening a window")
    parser.add_argument("--no-thin", action="store_true", help="disable centerline thinning")
    args = parser.parse_args()

    config = VideoOverlayConfig(
        sigma=0.9,
        alpha=0.55,
        low=0.55,
        high=0.76,
        contour_width=0,
        thin=not args.no_thin,
        link_gaps=True,
        max_gap=6,
        link_angle_tolerance=30.0,
        min_component_size=8,
        color_by_confidence=True,
        temporal_smoothing=True,
        adaptive_roi=True,
        roi_padding=14,
    )
    frames = load_frames(args.input, max_frames=args.max_frames)
    if args.benchmark:
        ms, fps = benchmark(frames, config)
        print(f"processed {len(frames)} frames; {ms:.2f} ms/frame, {fps:.1f} fps")
        return
    play_realtime(frames, config=config, target_fps=args.fps)


if __name__ == "__main__":
    main()
