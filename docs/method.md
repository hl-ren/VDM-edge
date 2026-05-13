# Method

VDM Edge is a local boundary-confidence transform.

It is best described as:

```text
local image driving energy Y -> VDM phase transform -> boundary confidence s
```

The default no-threshold transform is:

```math
s = Y / (Y + tau)
```

where `Y >= 0` is a local image energy and `tau` is a robust resistance scale. The Python prototype defaults to a percentile scale:

```math
tau = alpha * P95(Y)
```

The native C++ path uses a 256-bin histogram over an 8-bit Scharr-like energy approximation, then applies the same saturating confidence idea through a small lookup table.

## Sharp Edge Localization

Sharp step edges can create a two-pixel response band: both sides of the step
carry high local energy. For visible overlays this is usually undesirable,
because the user sees two parallel contours instead of one boundary.

VDM Edge handles this as a localization problem rather than changing the energy
itself:

```text
VDM confidence
  -> signed image gradient direction
  -> vectorized centerline / non-maximum suppression
  -> hysteresis threshold
```

The `centerline_suppression` helper samples the confidence map along the local
gradient normal and keeps only ridge-center pixels. Its default tie-break also
collapses equal two-pixel plateaus, which is common on hard digital edges.

## Local Topology Repair

Short contour breaks are common after thresholding: a weak span, glare, noise,
or compression artifact can split one perceptual edge into two components.
VDM Edge includes a small local repair primitive for this case:

```text
thin contour
  -> endpoint detection
  -> endpoint tangent estimation
  -> short-range candidate search
  -> direction / distance / confidence scoring
  -> bridge only compatible endpoint pairs
```

This is not semantic completion. It only links nearby endpoints whose tangents
point toward each other and whose bridge does not cross an existing edge. The
continuous VDM confidence map can be used as weak support across the gap, so the
repair is still white-box and local.

## Stability And Quality Helpers

For realtime overlays, raw per-frame contours often need a thin stability layer.
VDM Edge includes five cheap helpers:

- `TemporalContourStabilizer`: exponential confidence smoothing plus edge aging
  to reduce frame-to-frame flicker.
- `filter_edge_components`: removes tiny connected edge components before they
  reach the overlay or topology graph.
- `edge_persistence_map`: measures how consistently an edge is supported across
  multiple VDM scales.
- `contour_quality_scores`: ranks contour components by length, confidence,
  persistence, and closedness.
- `confidence_colored_overlay`: colors edges by confidence or persistence so a
  demo can show strong, weak, and repaired contours differently.

These helpers are intentionally local and explainable. They do not replace the
VDM transform; they turn the confidence map into a steadier visual front-end for
AR, video, registration, and segmentation workflows.

## Adaptive ROI And Curved Bridges

For low-power video or AR use, the next frame often does not need full-frame
processing. `adaptive_roi_mask` builds a padded ROI from the previous contour
and/or a motion mask, and `vdm_contour_overlay_roi` computes VDM only inside the
padded box before pasting the overlay back into the full frame:

```text
previous contour / motion
  -> padded ROI
  -> crop VDM computation
  -> paste confidence and contour into full frame
```

This is a practical power-saving path. If the ROI is empty or too small, the
helper can fall back to full-frame processing.

Short bridge repair also supports `bridge="curve"`. The curved bridge uses a
small cubic Hermite path seeded by the endpoint tangents, which makes short
repairs more natural on arcs than a straight Bresenham segment. The same
distance, tangent, confidence-support, and crossing checks are still applied.

## Primitive Vectorization

VDM Edge also supports a heavier offline vectorization path for drawings,
icons, diagrams, engineering sketches, and other low-complexity raster images.
The goal is not to preserve every edge pixel; it is to recover a small set of
human-like geometric primitives:

```text
VDM edge mask
  -> simplified polylines
  -> recursive primitive fitting
  -> line / circular arc / quadratic/cubic Bezier segments
  -> SVG path output
```

This path uses a simple model-selection idea:

```text
cost = fitting_error + complexity_penalty * parameters
```

Straight lines are preferred when they explain the points well. Circular arcs
are preferred for near-constant curvature. Quadratic or cubic Bezier curves are
used for free curves whose curvature changes continuously. This mirrors a human
drawing prior: clean drawings are usually composed from a small number of
smooth curves and explicit corners, not random pixel wiggles.

Closed contours are handled with shape-level fitting before local curve fitting:

```text
closed contour
  -> circle / ellipse fit
  -> polygon simplification
  -> square / rectangle / trapezoid classification
  -> fallback to local line / arc / Bezier primitives
```

This makes the vectorizer more curvature-aware: smooth circular and elliptical
arcs are preserved as conic-like primitives, while high-curvature corners are
kept as explicit line junctions instead of being rounded away by splines.

The vectorizer also applies a scale prior inspired by manual drawing:

```text
tiny segments / notches below scale
  -> prune or absorb into the dominant long primitive
long nearly collinear pieces
  -> merge into one line
constant curvature
  -> prefer circular arc
changing curvature
  -> prefer quadratic or cubic Bezier
```

This is important because hand-made diagrams are rarely random. Small features
below the drawing scale are often accidental noise, while sustained turning is
usually intentional curve geometry.

Primitive vectorization is allowed to be slower than realtime overlay because
it is typically an offline conversion task. It is useful for SVG cleanup,
icon/logo reconstruction, sketch-to-vector workflows, and CAD-like first-pass
geometry extraction.

## Optimization Notes

The realtime Python path keeps the ten enhancement steps cheap by sharing work:

- Scharr/Sobel gradients are computed once and reused for both VDM energy and
  centerline suppression.
- `vdm_contour_mask` separates contour computation from RGB overlay, so temporal
  smoothing does not draw a discarded intermediate overlay.
- Gap linking uses a KD-tree neighborhood search instead of all endpoint pairs.
- Adaptive ROI processing can call `vdm_contour_mask_roi` to compute only the
  padded crop around the previous contour or motion mask.
- Confidence-colored overlay only computes colors for active contour pixels,
  not for the entire frame.
- Contour quality scoring uses labeled component slices instead of repeatedly
  scanning the full image.

These are still prototype Python optimizations. In a native path the same ideas
map cleanly to line buffers, fixed-size neighborhoods, LUTs, SIMD, or GPU/DSP
kernels.

## What VDM Is

- A white-box local boundary confidence layer.
- A lightweight preprocessing stage for contour overlay, mask refinement, segmentation, and registration.
- A deterministic alternative to black-box boundary scoring when semantic understanding is not required.

## What VDM Is Not

- It is not a full semantic segmentation model.
- It is not a replacement for all edge detectors in all image domains.
- It does not solve object identity, topology, or temporal tracking by itself.

## Drivers

The transform is independent of the local energy driver. Supported Python drivers include:

- central differences;
- Sobel;
- Scharr;
- local variance;
- structure tensor energy;
- multiscale energy.

For real-time AR and embedded use, the native prototype uses a Scharr-like integer driver because it is cheap, compact, and easy to port to SIMD, GPU compute, DSP, or ISP pipelines.

## Adaptive Multiscale Segmentation

The Python package also includes a recursive coarse-to-fine segmentation helper:

```text
whole image
  -> coarse VDM barrier at large sigma
  -> split large basins
  -> re-estimate VDM scale inside each basin
  -> split with smaller sigma and threshold
  -> repeat until depth or size limits
```

This is useful when a single global threshold is too blunt. Large object boundaries and small internal structures often live at different scales and contrast levels. Re-estimating `tau` inside each region lets each local piece use its own boundary scale.

The implementation is deliberately conservative:

- only regions above `min_size` are split;
- every level has its own `sigma`, `alpha`, and `barrier`;
- residual pixels are preserved instead of discarded;
- the output is a labeled region map suitable for later cleanup, merging, tracking, or recognition.

## Scale-Aware Edge Fusion

Single-scale VDM segmentation can over-fragment texture-rich images. The scale-aware helper computes multiple VDM edge maps and fuses them with coarse-scale support:

```text
large sigma edge -> stable object boundaries
medium sigma edge -> part boundaries
small sigma edge -> local detail, gated by larger-scale support
```

The default `gated_sum` mode prevents small-scale texture from becoming a global barrier everywhere. It also returns a `scale_map`, which records which scale was strongest per pixel.

## Topology-Aware Region Merging

VDM itself is local, so topology is handled as a structural post-process:

```text
labels + VDM boundary field
  -> region adjacency graph
  -> boundary strength per adjacent pair
  -> merge weak shared boundaries
  -> compact labels and region stats
```

This helps recover stable regions from over-fragmented small-scale segmentation while preserving strong object-level boundaries.

## Multiscale Topology Support

The topology module can also build one region graph per VDM scale and connect them through parent-child links:

```text
coarse labels / graph
  -> mid labels / graph
  -> fine labels / graph
  -> hierarchy + supported fine edges
```

A fine-scale boundary can then be treated differently depending on whether it is supported by a coarser parent boundary. This lets the pipeline preserve object-level topology while still using cheap fine-scale edges for detail.

## Color-Block Stylization

The same region labels can be used as an artistic primitive:

```text
input image
  -> adaptive VDM labels
  -> fill each label with mean or median color
  -> optional palette quantization
  -> optional boundary ink
```

This creates a puzzle-like or stained-glass color-block rendering. It is not only a visual demo; it is also a useful sanity check for segmentation quality because the output makes region boundaries immediately visible.

## Contour Vectorization

VDM confidence maps can be converted into SVG line art:

```text
input image
  -> VDM edge mask
  -> connected contour extraction
  -> polyline simplification
  -> SVG path output
```

The current vectorizer exports simplified polylines using Ramer-Douglas-Peucker. Future fitting modes can add line/circle/arc/B-spline primitives on top of the same VDM boundary layer.

## Rigid Contour Registration

VDM confidence maps can also be used for small-parameter registration.

The lightweight registration helper follows this pipeline:

```text
fixed image, moving image
  -> VDM confidence maps
  -> contour points from moving map
  -> distance transform from fixed map
  -> search angle, tx, ty
  -> choose the transform with minimum contour distance
```

This is useful for frame-to-frame stabilization, template alignment, AR overlay anchoring, and registration features after segmentation. It is not a full SLAM system and it assumes the initial displacement is inside the configured search range.

The current implementation includes practical robustness features:

- coarse-to-fine pyramid search;
- local refinement around the current best transform;
- confidence-weighted contour points;
- robust quantile distance scoring;
- minimum valid-point checks for partial overlap;
- diagnostic `before_error` and `after_error` values.

## Robustness Notes

The Python API handles common degenerate inputs gracefully:

- constant images produce finite zero/near-zero confidence maps;
- empty multiscale configurations return empty edge levels instead of failing;
- vectorization with no detected edges returns an empty SVG path list;
- topology functions validate label and edge shapes;
- zero-valued label boundary bands can be assigned to the nearest region before adjacency analysis.

The code remains a prototype, but these guardrails make it safer to use in scripts and demos without extensive pre-checks.
