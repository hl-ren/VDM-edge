# VDM Edge

VDM Edge is a lightweight white-box boundary confidence layer for real-time contour overlay, mask refinement, segmentation preprocessing, and registration features.

It is designed to be a small vision front-end:

```text
image / camera luma
  -> local energy
  -> VDM confidence transform
  -> contour / mask / feature channel
```

The core transform is:

```math
s = Y / (Y + tau)
```

where `Y` is a local driving energy and `tau` is a robust scale. In practice, Scharr, Sobel, local variance, structure tensor energy, or multiscale energy can be used as the driver.

![AR contour overlay demo](assets/ar_contour_overlay_demo.png)

## Why

Many real-time vision systems still expose only a rectangle, a rough mask, or a black-box class label. VDM Edge adds a cheap deterministic boundary layer that can make the system visibly "see" object contours while staying simple enough for CPU, SIMD, GPU shader, DSP, ISP, FPGA, or embedded pipelines.

VDM Edge is not a semantic segmentation model. It works best as:

- a real-time AR contour overlay front-end;
- a mask refinement layer after a box, ROI, or rough foreground prior;
- a segmentation preprocessing stage;
- an adaptive coarse-to-fine segmentation stage;
- a color-block / mosaic stylization tool;
- an SVG contour vectorization tool;
- a registration feature channel;
- a rigid contour registration helper;
- a low-power white-box alternative to heavier boundary scoring.

## Status

This is an early prototype. The Python package is useful for experimentation and visualization. The native C++ API is the intended direction for low-latency deployment.

Current local measurements from the first native Windows webcam prototype:

```text
1280x720 native benchmark: about 6.9 ms/frame
1280x720 C++ VDM overlay processing: about 8.1 ms/frame
```

The webcam capture path used in that test was slow, but the VDM overlay computation itself was already above real-time speed.

## Install

```bash
python -m pip install -e .
```

## Python Quick Start

```python
from vdm_edge import vdm_edge

edge = vdm_edge(image, driver="scharr", alpha=0.15)
```

Lower-level API:

```python
from vdm_edge import driving_energy, hysteresis_threshold, vdm_transform

Y = driving_energy(image, driver="scharr", sigma=1.0)
s = vdm_transform(Y, tau="p95", alpha=0.15)
edges = hysteresis_threshold(s, low=0.35, high=0.6)
```

AR-style overlay:

```python
from vdm_edge import vdm_contour_overlay

overlay, confidence, contour = vdm_contour_overlay(image, roi_mask=roi)
```

Video-style frame overlay:

```python
from vdm_edge import VideoOverlayConfig, overlay_video_frame

config = VideoOverlayConfig(sigma=0.9, alpha=0.55, low=0.55, high=0.76)
overlay_rgb, confidence, contour = overlay_video_frame(frame_rgb, config=config)
```

Optimized realtime overlay profile:

```python
config = VideoOverlayConfig(
    sigma=0.9,
    alpha=0.55,
    low=0.55,
    high=0.76,
    thin=True,
    link_gaps=True,
    min_component_size=8,
    color_by_confidence=True,
    temporal_smoothing=True,
    adaptive_roi=True,
)
```

Thin sharp-edge overlays:

```python
overlay, confidence, contour = vdm_contour_overlay(image, thin=True, contour_width=0)
```

Repair short contour gaps:

```python
from vdm_edge import link_edge_gaps

linked = link_edge_gaps(contour, confidence, max_gap=8, angle_tolerance_deg=30)
```

Stabilize and rank contours:

```python
from vdm_edge import (
    TemporalContourStabilizer,
    adaptive_roi_mask,
    contour_quality_scores,
    edge_persistence_map,
    filter_edge_components,
    vdm_contour_overlay_roi,
)

clean = filter_edge_components(contour, min_size=16)
persistence = edge_persistence_map(edge_levels, thresholds=(0.55, 0.48, 0.42))
quality = contour_quality_scores(clean, confidence, persistence)
smoothed, stable = TemporalContourStabilizer().update(confidence, clean)
roi = adaptive_roi_mask(image.shape[:2], previous_contour=stable, padding=12)
overlay, confidence, contour = vdm_contour_overlay_roi(image, roi, thin=True)
```

Curved short-gap repair:

```python
linked = link_edge_gaps(contour, confidence, max_gap=12, bridge="curve")
```

Adaptive multiscale segmentation:

```python
from vdm_edge import AdaptiveSegmentConfig, adaptive_vdm_segment

config = AdaptiveSegmentConfig(
    sigmas=(3.0, 1.4, 0.55),
    barriers=(0.55, 0.48, 0.40),
    alphas=(0.70, 0.45, 0.28),
    min_size=50,
)
labels, levels = adaptive_vdm_segment(image, config=config, return_levels=True)
```

![adaptive segmentation demo](assets/adaptive_segmentation_demo.png)

Scale-aware VDM edge fusion:

```python
from vdm_edge import MultiscaleEdgeConfig, multiscale_vdm_segment

config = MultiscaleEdgeConfig(
    sigmas=(3.0, 1.4, 0.45),
    fusion="gated_sum",
)
labels, fused_edge, scale_map, levels = multiscale_vdm_segment(
    image, edge_config=config, return_edges=True
)
```

![multiscale segmentation demo](assets/multiscale_segmentation_demo.png)

Color-block stylization:

```python
from vdm_edge import ColorBlockConfig, vdm_color_blocks

blocks, labels = vdm_color_blocks(image, config=ColorBlockConfig(), return_labels=True)
```

![color block demo](assets/color_blocks_demo.png)

SVG contour vectorization:

```python
from vdm_edge import VectorizeConfig, vdm_vectorize

svg, polylines, edge_mask = vdm_vectorize(image, config=VectorizeConfig())
```

![vectorize demo](assets/vectorize_demo.png)

Primitive vectorization:

```python
from vdm_edge import PrimitiveFitConfig, vdm_vectorize_primitives

svg, primitive_paths, polylines, edge_mask = vdm_vectorize_primitives(
    image,
    config=VectorizeConfig(),
    fit_config=PrimitiveFitConfig(),
)
```

![primitive vectorize demo](assets/vectorize_primitives_demo.png)

Shape-aware vectorization recognizes smooth conics and hard-corner shapes:

```python
from vdm_edge import fit_closed_shape

shape = fit_closed_shape(polyline)  # circle, ellipse, square, rectangle, trapezoid...
```

![shape vectorization demo](assets/shape_vectorization_demo.png)

Rigid VDM contour registration:

```python
from vdm_edge import RigidRegistrationConfig, register_rigid_vdm, warp_image_rigid

config = RigidRegistrationConfig(angle_range=7, max_shift=10)
transform, fixed_edge, moving_edge = register_rigid_vdm(fixed, moving, config=config)
aligned = warp_image_rigid(moving, transform)
```

![registration demo](assets/registration_demo.png)

For diagnostics and coarse-to-fine search:

```python
from vdm_edge import register_rigid_vdm_result

config = RigidRegistrationConfig(
    pyramid_levels=2,
    refine_steps=1,
    robust_quantile=0.85,
)
result = register_rigid_vdm_result(fixed, moving, config=config)
print(result.transform, result.before_error, result.after_error)
```

## Native C++ Quick Start

```cpp
#include "vdm_edge.h"

VdmEdgeParams params = vdm_default_params();
vdm_process_bgr_u8(
    bgr, width, height, width * 3, 1,
    params,
    confidence,
    contour,
    overlay_bgr
);
```

Build with CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/vdm_edge_benchmark 1280 720 240
```

On Windows, the optional VFW camera example is also built:

```powershell
.\build\vdm_camera_vfw.exe 0 120 640 480 outputs\camera_vdm_overlay.bmp
```

The camera example opens a local camera only when explicitly run. See [docs/privacy.md](docs/privacy.md).

## Demos

Generate synthetic comparison images:

```bash
python examples/compare_methods.py
```

Generate an AR contour overlay demo:

```bash
python examples/ar_overlay_demo.py
```

Generate a sharp-edge centerline thinning demo:

```bash
python examples/sharp_edge_thinning_demo.py
```

![sharp edge thinning demo](assets/sharp_edge_thinning_demo.png)

Generate a local topology gap-linking demo:

```bash
python examples/gap_linking_demo.py
```

![gap linking demo](assets/gap_linking_demo.png)

Generate a contour stability enhancement demo:

```bash
python examples/stability_enhancement_demo.py
```

![stability enhancement demo](assets/stability_enhancement_demo.png)

Generate an adaptive ROI, curved bridge, aging, and quality demo:

```bash
python examples/roi_curvature_quality_demo.py
```

![ROI curvature quality demo](assets/roi_curvature_quality_demo.png)

Download and process more complex public web examples:

```bash
python examples/complex_web_examples_demo.py
```

![complex web examples demo](assets/complex_web_examples_demo.png)

Generate a short synthetic video overlay demo:

```bash
python examples/video_overlay_demo.py
```

![video overlay demo](assets/video_overlay_demo.png)

For direct MP4/AVI/MOV processing, install `opencv-python` and pass a video path:

```bash
python examples/video_overlay_demo.py input.mp4 --output outputs/vdm_overlay.mp4
```

Play a realtime overlay preview window:

```bash
python examples/realtime_overlay_player.py
python examples/realtime_overlay_player.py assets/video_overlay_demo.gif --fps 30
```

For MP4/AVI/MOV realtime preview, install `opencv-python`:

```bash
python examples/realtime_overlay_player.py input.mp4 --fps 30
```

Generate an adaptive coarse-to-fine segmentation demo:

```bash
python examples/adaptive_segmentation_demo.py
```

Generate a scale-aware multiscale segmentation demo:

```bash
python examples/multiscale_segmentation_demo.py
```

Generate a topology-aware weak-boundary merge demo:

```bash
python examples/topology_merge_demo.py
```

![topology merge demo](assets/topology_merge_demo.png)

Generate a multiscale topology support demo:

```bash
python examples/multiscale_topology_demo.py
```

![multiscale topology demo](assets/multiscale_topology_demo.png)

Generate a VDM color-block / mosaic stylization demo:

```bash
python examples/color_blocks_demo.py
python examples/color_blocks_demo.py path/to/photo.jpg
```

Generate a VDM SVG vectorization demo:

```bash
python examples/vectorize_demo.py
python examples/vectorize_demo.py path/to/photo.jpg
```

Generate shape-aware primitive fitting examples:

```bash
python examples/shape_vectorization_demo.py
```

Generate vectorization stress cases for small-feature pruning and curve fitting:

```bash
python examples/vectorization_stress_demo.py
```

![vectorization stress demo](assets/vectorization_stress_demo.png)

Generate a VDM contour registration demo:

```bash
python examples/registration_demo.py
```

Generate a short public-domain GIF registration demo:

```bash
python examples/gif_registration_demo.py
```

The GIF demo uses Wikimedia Commons `Stick figure walking.gif`, which is marked CC0 on its file page.

Example comparison:

![material boundary comparison](assets/material_boundary_comparison.png)

Real local webcam overlay example:

![camera VDM overlay](assets/camera_vdm_overlay.png)

## Project Layout

```text
src/vdm_edge/        Python prototype and experiments
native/include/     Public C/C++ API
native/src/         Native implementation
native/examples/    Benchmark and camera examples
examples/           Python visual demos
tests/              Python tests
docs/               Method, AR pipeline, privacy notes
assets/             README images
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT. See [LICENSE](LICENSE).
