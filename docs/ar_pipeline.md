# AR Contour Pipeline

VDM Edge is intended to sit in a practical AR vision stack as a low-power contour front-end:

```text
camera frame / luma
  -> coarse foreground or ROI prior
  -> VDM boundary confidence
  -> contour mask
  -> temporal smoothing
  -> AR compositor overlay
```

For scene understanding, the same boundary layer can be used in a coarse-to-fine mode:

```text
coarse foreground / object ROI
  -> large-scale VDM segmentation
  -> per-region smaller-scale VDM segmentation
  -> local labels / contours
  -> recognition, tracking, interaction, or registration
```

For frame-to-frame stabilization or object anchoring, VDM contours can drive a small rigid registration:

```text
previous frame VDM contour
current frame VDM contour
  -> distance transform matching
  -> coarse-to-fine estimate of angle, tx, ty
  -> stabilize overlay / update object pose
```

This is a lightweight 2D helper, not a replacement for full visual-inertial odometry or SLAM.

For video playback or recorded clips, the same loop can run on decoded frames:

```text
video frame RGB/YUV
  -> VDM overlay per frame
  -> display window, GIF, MP4 writer, or AR compositor
```

The Python examples include a realtime preview loop. It is intentionally built
around decoded frames instead of camera or screen capture so it can be run as a
safe demo:

```bash
python examples/realtime_overlay_player.py
python examples/realtime_overlay_player.py clip.gif --fps 30
```

For a system-level screen overlay, the capture layer is separate from VDM Edge:

```text
visible screen-capture permission
  -> selected window / monitor pixels
  -> VDM overlay
  -> transparent topmost overlay window
```

Screen capture should always show an explicit indicator and should be opt-in because it can expose private content.

The coarse ROI can come from depth, motion, background subtraction, SLAM context, a tiny human detector, a hand tracker, or an existing model. VDM then refines the boundary and produces a visible contour that users can immediately understand.

## Why This Helps

- A rectangle only says "something is here".
- A contour says "the system sees this boundary".
- A soft boundary confidence map can also feed mask refinement, region growing, watershed, graph methods, or registration features.

## Performance Notes

The first native Windows camera prototype measured:

```text
1280x720 native benchmark: about 6.9 ms/frame
1280x720 C++ VDM overlay processing: about 8.1 ms/frame
```

That measurement used a desktop webcam through an old Windows VFW capture path. The capture layer itself was slow, but the VDM overlay computation was already fast enough to show that the algorithm is not the main bottleneck.

Expected production optimizations:

- operate on camera Y/NV12 luma directly;
- avoid MJPG decode when possible;
- process only an ROI band;
- approximate percentile scale with a histogram;
- use a LUT for `Y / (Y + tau)`;
- fuse gradient, confidence, threshold, and overlay passes;
- port the kernel to NEON, GPU compute, DSP, ISP, or FPGA paths.
