# VDM Edge Project Notes

Date: 2026-05-13

This note records the discussion about turning the VDM idea into a practical image-processing module. It is intended as restart context for a future separate project or submodule.

## Core Judgment

The important value is not academic novelty for edge-detection theory. The practical value is to build a fast, local, explainable, low-level image operator that converts local image energy into a boundary or phase-transition confidence field.

The VDM edge idea should be positioned as:

> A local phase-boundary transform for downstream segmentation, registration, crack detection, grain detection, medical/industrial boundary extraction, and other fast image-processing workflows.

It should not be sold as a universal replacement for all edge detectors or as state-of-the-art natural-image object-boundary detection.

## Manuscript Reading Summary

The draft manuscript proposes a modified Ambrosio-Tortorelli functional for edge detection by removing the gradient term of the edge variable. The resulting edge density can be solved locally.

The main formula in the draft is equivalent to:

```math
c = \frac{|\nabla u|^2}{|\nabla u|^2 + \tau},
\qquad \tau = \mu/(2\ell).
```

This means the current manuscript version is essentially a saturation transform of local gradient energy. Weak gradients are suppressed; strong gradients saturate toward one.

The meaningful engineering interpretation is:

```text
local driving energy Y -> VDM phase transform -> boundary confidence c
```

not:

```text
Sobel is the VDM method
```

Sobel is only one possible way to estimate local image energy. VDM-edge should not be coupled to Sobel.

## Why This Has Application Value

The method can be useful as a low-level image algorithm because it is:

- local;
- algebraic;
- cheap;
- explainable;
- training-free;
- easy to vectorize;
- suitable for CPU, GPU, SIMD, FPGA, and embedded pipelines;
- naturally compatible with material, crack, grain, pore, X-ray, medical, and industrial images where boundaries look like local phase transitions.

The useful output is not only a binary edge image. The more important output is a soft boundary-confidence field:

```math
c(x) \in [0,1].
```

This field can then feed segmentation, registration, tracking, morphology, graph-based methods, connected-component analysis, or watershed.

## Relationship to Existing Algorithms

### Sobel / Prewitt

Sobel and Prewitt are just local gradient estimators. Their long theoretical packaging is not the important part from an engineering point of view. They survived because they are simple, fast, stable, and composable.

VDM-edge should follow the same standard: simple formula, strong engineering behavior, and useful downstream results.

VDM-edge can use central differences, Scharr, local variance, patch contrast, structure tensor energy, or multiscale energy. It does not require Sobel.

### Canny

Canny contains smoothing, gradient, non-maximum suppression, double thresholding, and hysteresis connection. VDM-edge by itself should not try to replace all of that. It can provide a cleaner confidence field before thresholding and connectivity processing.

### Ambrosio-Tortorelli / Mumford-Shah

Compared with PDE-based variational image models, the VDM-style local transform is much faster because it avoids solving global equations.

But after removing the gradient term of the edge variable, spatial regularization, edge-length penalty, and connectivity constraints are no longer part of the core energy. Those should be handled downstream by ordinary image algorithms.

### Deep Edge Detectors

Deep methods such as HED, RCF, DexiNed, and PiDiNet are stronger for natural-image semantic boundaries. VDM-edge should not compete there as a universal SOTA method.

VDM-edge is more suitable where:

- labels are scarce;
- training is undesirable;
- latency is critical;
- images are grayscale or physical-field-like;
- the boundary corresponds to a real material/interface transition;
- an explainable deterministic transform is preferred.

## Better Mathematical Form

Do not define VDM-edge around Sobel. Define it around a local driving energy:

```math
Y(x) \ge 0.
```

No-threshold VDM-style transform:

```math
s = \frac{Y}{Y+\tau}.
```

Threshold phase-transition form:

```math
s = 0, \quad Y \le Y_c,
```

```math
s = 1 - \left(\frac{Y_c}{Y}\right)^{1/m}, \quad Y > Y_c.
```

More general no-threshold form, consistent with VDM phase-transition notation:

```math
r = (Y/A)^{1/m},
\qquad
s = \frac{r}{1+r}.
```

Here:

- `Y` is the local image driving energy;
- `A` or `tau` is the local resistance/threshold/regularization scale;
- `s` is the boundary phase/confidence variable.

## Candidate Local Driving Energies

The module should support multiple drivers:

1. Central-difference gradient energy

```math
Y = I_x^2 + I_y^2.
```

2. Scharr gradient energy

Better rotational behavior than Sobel in many practical cases.

3. Local variance

```math
Y = \operatorname{Var}_{B_r}(I).
```

Useful for texture and material boundaries.

4. Local contrast / two-side difference

Compare neighborhoods across candidate directions.

5. Structure tensor energy

Use eigenvalues of the local structure tensor to distinguish oriented edges, corners, and texture.

6. Multiscale energy

```math
Y = \max_\sigma Y_\sigma
```

or weighted fusion across scales.

7. Patch dissimilarity energy

Useful for nonlocal or self-similar image structures, but more expensive.

## Recommended Engineering Pipeline

VDM-edge should be a preprocessing and feature layer, not a full segmentation method.

Recommended pipeline:

```text
image
  -> optional denoise/smooth
  -> local driving energy Y
  -> VDM transform s
  -> optional non-maximum suppression
  -> threshold / hysteresis
  -> morphology
  -> connected components / watershed / graph cut / random walker
```

For registration:

```text
fixed image, moving image
  -> VDM edge confidence maps
  -> use edge maps as additional feature channels
  -> optimize registration objective on intensity + edge features
```

For segmentation:

```text
image
  -> VDM boundary confidence
  -> invert or use as barrier field
  -> watershed / graph cut / region growing
  -> connected-component cleanup
```

The key point from the discussion:

> Once the boundary field is good, segmentation and connectivity can be handled conveniently by existing algorithms.

VDM does not need to solve topology by itself.

## Suggested Module Boundary

This should be developed as an independent `vdm-edge` project or sibling module. It does not need to touch the current FEM project.

Preferred layout:

```text
vdm-edge/
  pyproject.toml
  README.md
  src/vdm_edge/
    __init__.py
    drivers.py
    transform.py
    threshold.py
    morphology.py
    segmentation.py
    registration.py
    io.py
  examples/
    crack_detection.py
    grain_segmentation.py
    xray_boundary.py
    registration_demo.py
  tests/
    test_transform.py
    test_drivers.py
    test_threshold.py
    test_segmentation.py
```

If it later becomes useful to connect it to the FEM repository, do that by:

- separate Git repository;
- Git submodule;
- Python dependency;
- or a thin example script.

Avoid mixing the image-processing module into the FEM material-point architecture at the beginning.

## Minimal API Idea

```python
from vdm_edge import vdm_edge, vdm_segment, vdm_registration_features

edge = vdm_edge(image, driver="scharr", mode="no_threshold", alpha=0.08)
mask = vdm_segment(image, driver="scharr", method="watershed")
features = vdm_registration_features(image, channels=("intensity", "edge"))
```

Alternative lower-level API:

```python
Y = driving_energy(image, driver="central_diff", sigma=1.0)
s = vdm_transform(Y, tau="p95", alpha=0.08)
edges = hysteresis_threshold(s, low=0.2, high=0.5)
labels = connected_components(edges)
```

## Parameter Strategy

Avoid using only `max(Y)` for scaling because it can be unstable under outliers.

Prefer robust automatic scales:

```math
\tau = \alpha \, P_{95}(Y)
```

or:

```math
\tau = \alpha \, \operatorname{median}(Y[Y>0])
```

or:

```math
Y_c = \alpha \, P_q(Y).
```

Expose:

- `alpha`;
- percentile `q`;
- driver type;
- scale `sigma`;
- multiscale mode;
- threshold mode;
- morphology size.

Keep defaults deterministic and simple.

## What to Benchmark

Do not start with academic natural-image SOTA. Start with application datasets:

- crack images;
- soil cracking;
- grain/microstructure images;
- pores and inclusions;
- X-ray hands or industrial X-ray;
- medical grayscale boundaries;
- remote-sensing road/river boundaries;
- synthetic shapes with controlled noise and blur.

Compare:

- raw gradient;
- Sobel;
- Scharr;
- Canny;
- VDM transform with several drivers;
- VDM + NMS;
- VDM + watershed;
- VDM + connected components.

Metrics:

- runtime;
- edge precision/recall/F1 if ground truth exists;
- segmentation IoU/Dice if masks exist;
- connected-component count accuracy;
- boundary localization error;
- robustness to noise;
- robustness to blur;
- parameter sensitivity;
- registration convergence and final alignment error.

## Strong Application Claims That Are Reasonable

Reasonable:

- VDM-edge is a fast local boundary-confidence transform.
- It is useful as preprocessing for segmentation and registration.
- It can suppress weak gradient clutter while preserving strong interfaces.
- It is training-free and deterministic.
- It is suitable for material, industrial, crack, X-ray, and grayscale scientific images.
- It can be implemented as a compact low-level operator.

Avoid:

- claiming universal superiority over Canny;
- claiming state-of-the-art edge detection on natural images without benchmark;
- claiming it remains a full Ambrosio-Tortorelli approximation after removing spatial regularization;
- claiming segmentation is solved by the VDM formula alone.

## Key Engineering Philosophy

The useful idea is simple:

```text
Use a local phase-transition formula to convert a local energy field into a boundary field.
```

Do not overcomplicate the first implementation. Build the low-level transform, then connect mature algorithms for thresholding, morphology, connected components, watershed, graph cut, and registration.

VDM-edge should be treated like a robust primitive, not a heavy framework.

## Side Thread Notes: Open Source Positioning And Practical Value

Date: 2026-05-14

This side conversation focused on project positioning rather than implementation.

Current judgment:

- Image, video, GIF, and camera overlay support means the project has crossed from
  a single edge function into a usable low-level vision front-end.
- The basic algorithm and basic tool layer are now largely present:
  VDM confidence, contour overlay, video overlay, camera prototype, sharp-edge
  centerline thinning, short-gap linking, multiscale segmentation/topology,
  registration, color-block stylization, and vectorization.
- The next important phase is not proving the idea again. It is polishing the
  project into a small library that other people can run, trust, embed, and test.

Important framing:

```text
VDM is the boundary primitive.
Stability layers make it useful.
Open-source packaging makes it visible and usable.
```

The useful low-cost stability tricks discussed were:

- centerline thinning for sharp-edge double-line artifacts;
- short gap linking with endpoint tangents;
- small component filtering;
- temporal smoothing for video;
- edge aging / temporal hysteresis;
- cross-scale persistence;
- contour quality scoring;
- confidence or scale colored overlays;
- ROI processing for speed and power saving;
- curvature-aware bridge completion.

These are not black-box add-ons. They come from first principles:

```text
images have local changes;
edges have direction;
contours tend to continue;
video has temporal continuity;
real boundaries persist across scale;
regions have connectivity.
```

This gives the project a strong white-box identity:

```text
local energy -> VDM confidence
scale -> multiscale / persistence
direction -> centerline localization
continuity -> gap linking
noise -> component filtering
time -> smoothing / aging
usability -> quality score / colored overlay
```

Open-source value:

- It lets others verify the method directly instead of only hearing the idea.
- It creates a public time-stamped engineering record.
- It attracts users with real AR, embedded, industrial, registration, or
  image-tooling problems.
- It turns the method into a reusable technical asset: code, tests, demos,
  docs, benchmarks, examples, issues, and releases.
- It can become a hook for consulting, platform porting, C/NEON/DSP
  optimization, AR/MCU demos, SDK work, or product prototypes.

The realistic commercialization path is:

```text
open-source demo -> technical reputation -> real users -> application cases
-> custom integration / optimization / platform porting -> possible income
```

Open source was described as a "hook", but a good one: it should hook trust,
attention, feedback, collaborators, and real use cases, not create false
promises or artificial lock-in.

Language direction:

```text
C core
  -> Python research/demo layer
  -> C++ / Rust / mobile / JS bindings later
```

C is the best long-term core candidate because it is portable, ABI-stable,
easy to bind, suitable for MCU/DSP/ISP/FPGA/NDK/iOS/Linux/Windows, and friendly
to fixed-point, LUT, SIMD, and row-buffer implementations.

Recommended positioning:

```text
VDM Edge is a lightweight, white-box boundary primitive and contour overlay
front-end for real-time image, video, AR, embedded, segmentation, and
registration workflows.
```

Avoid positioning it as a universal replacement for semantic segmentation or
all edge detectors. Its strength is being cheap, transparent, stable, portable,
and immediately visible when overlaid on images or video.
