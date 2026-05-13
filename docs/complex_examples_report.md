# Complex Example Report

This report summarizes the current VDM Edge behavior on four more complex public examples. The goal is not to claim semantic segmentation, but to test whether the VDM boundary-confidence framework remains useful when the image has texture, clutter, weak edges, and many small structures.

Generated overview:

![complex web examples demo](../assets/complex_web_examples_demo.png)

## Sources

| Example | Source | License note |
| --- | --- | --- |
| Workbench and tools | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Workbench_and_tools_(Unsplash).jpg) | CC0 |
| Times Square street scene | [Wikimedia Commons / Library of Congress](https://commons.wikimedia.org/wiki/File:(Times_Square_street_scene)_(LOC).jpg) | No known restrictions |
| Mars wind-polished rocks | [NASA Photojournal](https://science.nasa.gov/photojournal/wind-polished-rocks/) | NASA/JPL/Cornell |
| Hand texture | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Hand-351277.jpg) | CC0 |

## Processing Profile

The complex example script uses a heavier demonstration profile:

```text
image
  -> multiscale VDM confidence
  -> scale persistence
  -> centerline thinning
  -> local gap linking
  -> small component filtering
  -> contour quality scoring
  -> confidence-colored overlay
```

This is different from the realtime video profile. The complex profile is meant to show structure and diagnostics; the realtime profile avoids heavier multiscale diagnostics unless needed.

## Results

| Example | Time | Components | Edge density | Mean persistence |
| --- | ---: | ---: | ---: | ---: |
| Workbench and tools | 61.06 ms | 62 | 0.0408 | 0.890 |
| Times Square street | 58.58 ms | 157 | 0.0876 | 0.781 |
| Mars rocks | 68.77 ms | 299 | 0.0794 | 0.835 |
| Hand texture | 57.16 ms | 80 | 0.0512 | 0.842 |

## Observations

### Workbench and tools

This scene has object boundaries, wood grain, metallic tools, highlights, and shallow depth of field. VDM Edge highlights the strong tool and table contours while scale persistence helps keep the overlay from becoming pure wood texture. This is a good example for AR object-attention and tool/workbench assistance.

### Times Square street

The street image is cluttered: signs, people, building windows, vehicle edges, sidewalk structure, and film grain. VDM Edge extracts a dense structural contour layer. It does not understand objects semantically, but it gives many useful candidate boundaries for attention, ROI generation, registration, or downstream recognition.

### Mars rocks

This image is texture-heavy and low in semantic regularity. The high component count is expected: rocks, shadows, sand texture, and small pebbles all create real local discontinuities. The result shows that VDM Edge can be useful for geological/industrial surface inspection, but it needs stronger component ranking, scale filtering, or task-specific energy drivers when the scene is dominated by texture.

### Hand texture

The hand example contains both object silhouette and internal wrinkles/skin texture. VDM Edge captures rich local structure. For AR or gesture support, this is useful as an attention layer, but for clean hand segmentation it should be combined with ROI, motion, depth, or a small hand prior.

## Is It Still Useful In Complex Scenes?

Yes, with the right positioning.

VDM Edge should not be presented as a semantic segmentation replacement. In complex scenes, it behaves best as a white-box boundary-attention layer:

```text
always-on contour confidence
  -> stable contours
  -> candidate regions
  -> ROI hints
  -> registration features
  -> optional AI wake-up
```

The complex examples show three useful properties:

- It remains explainable: every output comes from local energy, VDM normalization, scale persistence, and contour cleanup.
- It surfaces structural information even without object labels.
- It can feed later stages: AI recognition, mask refinement, tracking, vectorization, and registration.

## Current Limits

- Texture-rich images can produce many real but not always useful contours.
- The complex demo profile is heavier than the realtime profile because it computes multiscale persistence and quality diagnostics.
- VDM Edge has no semantic notion of "person", "tool", or "background" by itself.
- Good application behavior depends on driver choice: gradient energy is fast, while color, motion, depth, or region residual energies may be better for specific domains.

## Next High-Value Improvements

- Add color-contrast and local fitting residual energy drivers.
- Add motion-energy support for video scenes.
- Add quality-based contour selection in the realtime player.
- Add task presets: `ar`, `inspection`, `texture`, `registration`, `vectorize`.
- Add native C++ support for thinning, gap linking, component filtering, and temporal aging.

## Conclusion

The complex examples support the main project thesis: VDM Edge has practical potential as a lightweight, always-on, white-box contour attention layer. It is especially suitable where a system needs continuous structure awareness, low power, explainability, and a clean front-end before heavier AI or semantic reasoning.
