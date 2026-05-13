import unittest
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage as ndi

from vdm_edge import (
    AdaptiveSegmentConfig,
    ColorBlockConfig,
    MultiscaleEdgeConfig,
    RigidRegistrationConfig,
    RigidTransform2D,
    VectorizeConfig,
    VideoOverlayConfig,
    adaptive_vdm_segment,
    adaptive_roi_mask,
    barrier_segments,
    centerline_suppression,
    cleanup_primitives,
    confidence_colored_overlay,
    contour_quality_scores,
    driving_energy,
    edge_gradients,
    edge_endpoints,
    edge_persistence_map,
    filter_edge_components,
    fit_closed_shape,
    fit_polyline_primitives,
    hysteresis_threshold,
    link_edge_gaps,
    merge_weak_boundaries,
    merge_with_multiscale_support,
    multiscale_vdm_edges,
    multiscale_vdm_segment,
    multiscale_topology,
    overlay_contour,
    overlay_frame_sequence,
    overlay_video_frame,
    registration_features,
    region_adjacency,
    region_stats,
    register_rigid_vdm_result,
    register_rigid_vdm,
    resolve_scale,
    roi_bounds,
    TemporalContourStabilizer,
    vdm_edge,
    vdm_contour_overlay,
    vdm_contour_overlay_roi,
    vdm_color_blocks,
    vdm_transform,
    vdm_vectorize,
    vdm_vectorize_primitives,
    save_overlay_gif,
    warp_image_rigid,
)


class VdmTransformTests(unittest.TestCase):
    def test_soft_transform_is_bounded_and_monotone(self):
        y = np.array([0.0, 1.0, 2.0, 8.0])
        s = vdm_transform(y, tau=1.0)
        self.assertTrue(np.all(s >= 0.0))
        self.assertTrue(np.all(s <= 1.0))
        self.assertTrue(np.all(np.diff(s) >= 0.0))
        self.assertAlmostEqual(s[0], 0.0)

    def test_percentile_scale_is_less_outlier_sensitive_than_max(self):
        y = np.concatenate([np.ones(100), np.array([10_000.0])])
        p95 = resolve_scale(y, tau="p95", alpha=1.0)
        self.assertLess(p95, 2.0)
        self.assertGreater(np.max(y), 1_000.0)


class DriverTests(unittest.TestCase):
    def test_drivers_return_nonnegative_image_shaped_energy(self):
        image = np.zeros((32, 32), dtype=float)
        image[:, 16:] = 1.0
        for driver in ["central_diff", "sobel", "scharr", "local_variance", "structure_tensor"]:
            with self.subTest(driver=driver):
                energy = driving_energy(image, driver=driver, sigma=0.5)
                self.assertEqual(energy.shape, image.shape)
                self.assertTrue(np.all(energy >= 0.0))

    def test_vdm_edge_highlights_square_boundary(self):
        image = np.zeros((64, 64), dtype=float)
        image[18:46, 18:46] = 1.0
        edge = vdm_edge(image, driver="scharr", sigma=0.5, alpha=0.2)
        boundary_band = np.zeros_like(image, dtype=bool)
        boundary_band[17:47, 17:47] = True
        boundary_band[22:42, 22:42] = False
        interior = np.zeros_like(image, dtype=bool)
        interior[24:40, 24:40] = True
        self.assertGreater(edge[boundary_band].mean(), edge[interior].mean() + 0.25)


class UtilityTests(unittest.TestCase):
    def test_hysteresis_keeps_weak_connected_pixels(self):
        response = np.zeros((5, 5), dtype=float)
        response[2, 1] = 0.3
        response[2, 2] = 0.8
        response[2, 3] = 0.3
        response[0, 0] = 0.3
        out = hysteresis_threshold(response, low=0.2, high=0.6)
        self.assertTrue(out[2, 1])
        self.assertTrue(out[2, 2])
        self.assertTrue(out[2, 3])
        self.assertFalse(out[0, 0])

    def test_barrier_segments_and_registration_features(self):
        edge = np.zeros((20, 20), dtype=float)
        edge[:, 9:11] = 1.0
        labels = barrier_segments(edge, barrier=0.5, min_size=4)
        self.assertGreaterEqual(labels.max(), 2)

        image = np.linspace(0, 1, 400).reshape(20, 20)
        features = registration_features(image, edge, channels=("intensity", "edge"))
        self.assertEqual(features.shape, (20, 20, 2))

    def test_adaptive_vdm_segment_splits_nested_regions(self):
        image = np.zeros((96, 96), dtype=float)
        image[:, 48:] = 0.45
        image[18:42, 12:38] = 0.75
        image[54:82, 58:84] = 0.85
        image[64:74, 66:78] = 0.25
        config = AdaptiveSegmentConfig(
            sigmas=(2.0, 1.0, 0.4),
            barriers=(0.55, 0.48, 0.42),
            alphas=(0.7, 0.45, 0.25),
            min_size=40,
        )
        labels, levels = adaptive_vdm_segment(image, config=config, return_levels=True)
        self.assertEqual(labels.shape, image.shape)
        self.assertEqual(len(levels), 3)
        self.assertGreaterEqual(labels.max(), 3)
        self.assertLessEqual(levels[0].max(), labels.max())

    def test_multiscale_vdm_edges_and_segment_shapes(self):
        image = np.zeros((72, 72), dtype=float)
        image[12:60, 12:60] = 0.45
        image[26:46, 26:46] = 0.85
        image += 0.04 * np.sin(np.indices(image.shape)[1] / 2.0)
        config = MultiscaleEdgeConfig(
            sigmas=(2.0, 1.0, 0.4),
            alphas=(0.65, 0.4, 0.25),
            fusion="gated_sum",
        )
        fused, scale_map, levels = multiscale_vdm_edges(image, config=config)
        labels = multiscale_vdm_segment(image, edge_config=config, barrier=0.30, min_size=20)
        self.assertEqual(fused.shape, image.shape)
        self.assertEqual(scale_map.shape, image.shape)
        self.assertEqual(len(levels), 3)
        self.assertEqual(labels.shape, image.shape)

    def test_topology_merge_and_stats(self):
        labels = np.zeros((12, 12), dtype=int)
        labels[:, :4] = 1
        labels[:, 4:8] = 2
        labels[:, 8:] = 3
        edge = np.ones((12, 12), dtype=float) * 0.8
        edge[:, 3:5] = 0.1
        edge[:, 8] = 0.7
        merged = merge_weak_boundaries(labels, edge, threshold=0.2, min_boundary_length=4)
        self.assertLess(merged.max(), labels.max())
        adjacency = region_adjacency(merged, edge)
        stats = region_stats(np.ones((12, 12)), merged)
        self.assertGreaterEqual(len(adjacency), 1)
        self.assertEqual(len(stats), int(merged.max()))

    def test_multiscale_topology_builds_hierarchy(self):
        image = np.zeros((64, 64), dtype=float)
        image[10:54, 10:54] = 0.55
        image[24:40, 24:40] = 0.9
        edge_config = MultiscaleEdgeConfig(sigmas=(2.0, 0.8), alphas=(0.65, 0.35))
        _, _, levels = multiscale_vdm_edges(image, config=edge_config)
        topo = multiscale_topology(image, levels, barriers=(0.42, 0.34), min_size=20)
        self.assertEqual(len(topo.levels), 2)
        self.assertGreaterEqual(len(topo.hierarchy), 1)
        merged = merge_with_multiscale_support(
            topo.levels[-1].labels,
            levels[-1],
            topo,
            level=1,
            weak_threshold=0.3,
        )
        self.assertEqual(merged.shape, image.shape)

    def test_degenerate_inputs_are_stable(self):
        constant = np.ones((24, 24), dtype=float) * 0.5
        edge = vdm_edge(constant)
        self.assertEqual(edge.shape, constant.shape)
        self.assertTrue(np.all(np.isfinite(edge)))

        empty_config = MultiscaleEdgeConfig(sigmas=())
        fused, scale_map, levels = multiscale_vdm_edges(constant, config=empty_config)
        self.assertEqual(fused.shape, constant.shape)
        self.assertEqual(scale_map.shape, constant.shape)
        self.assertEqual(levels, [])

        topo = multiscale_topology(constant, [])
        self.assertEqual(topo.levels, ())
        self.assertEqual(topo.hierarchy, {})

        svg, polylines, mask = vdm_vectorize(
            constant,
            config=VectorizeConfig(low=0.9, high=0.95),
        )
        self.assertIn("<svg", svg)
        self.assertEqual(polylines, [])
        self.assertFalse(mask.any())

    def test_ar_overlay_shapes(self):
        image = np.zeros((32, 32), dtype=float)
        image[8:24, 10:22] = 1.0
        overlay, confidence, contour = vdm_contour_overlay(
            image, sigma=0.5, alpha=0.2, low=0.35, high=0.55
        )
        self.assertEqual(overlay.shape, (32, 32, 3))
        self.assertEqual(confidence.shape, image.shape)
        self.assertEqual(contour.shape, image.shape)
        self.assertTrue(contour.any())

        direct = overlay_contour(image, contour)
        self.assertEqual(direct.shape, (32, 32, 3))

    def test_centerline_suppression_thins_sharp_step(self):
        image = np.zeros((32, 48), dtype=float)
        image[:, 24:] = 1.0
        confidence = vdm_edge(image, driver="scharr", sigma=0.0, alpha=0.2)
        gx, gy = edge_gradients(image, driver="scharr", sigma=0.0)
        thinned = centerline_suppression(confidence, gx, gy)
        raw_cols = np.flatnonzero((confidence > 0.5).any(axis=0))
        thin_cols = np.flatnonzero((thinned > 0.5).any(axis=0))
        self.assertGreaterEqual(len(raw_cols), 2)
        self.assertEqual(len(thin_cols), 1)

        overlay, response, contour = vdm_contour_overlay(
            image,
            sigma=0.0,
            alpha=0.2,
            low=0.35,
            high=0.55,
            contour_width=0,
            thin=True,
        )
        self.assertEqual(overlay.shape, (32, 48, 3))
        self.assertEqual(response.shape, image.shape)
        self.assertEqual(len(np.flatnonzero(contour.any(axis=0))), 1)

    def test_link_edge_gaps_connects_aligned_short_break(self):
        edge = np.zeros((24, 40), dtype=bool)
        edge[12, 6:16] = True
        edge[12, 21:32] = True
        confidence = np.zeros_like(edge, dtype=float)
        confidence[12, 16:21] = 0.2
        linked, links = link_edge_gaps(
            edge,
            confidence,
            max_gap=8,
            angle_tolerance_deg=20,
            return_links=True,
        )
        self.assertEqual(len(links), 1)
        self.assertTrue(linked[12, 16:21].all())

        endpoints, tangents = edge_endpoints(edge)
        self.assertEqual(len(endpoints), 4)
        self.assertEqual(tangents.shape, (4, 2))

    def test_link_edge_gaps_rejects_misaligned_break(self):
        edge = np.zeros((24, 40), dtype=bool)
        edge[12, 6:16] = True
        edge[6:12, 21] = True
        linked, links = link_edge_gaps(
            edge,
            max_gap=10,
            angle_tolerance_deg=20,
            return_links=True,
        )
        self.assertEqual(len(links), 0)
        self.assertFalse(linked[12, 16:21].any())

    def test_component_filter_persistence_quality_and_colored_overlay(self):
        edge = np.zeros((32, 40), dtype=bool)
        edge[8, 5:30] = True
        edge[20, 5:7] = True
        filtered = filter_edge_components(edge, min_size=5)
        self.assertTrue(filtered[8, 10])
        self.assertFalse(filtered[20, 5])

        level1 = np.zeros(edge.shape, dtype=float)
        level2 = np.zeros(edge.shape, dtype=float)
        level3 = np.zeros(edge.shape, dtype=float)
        level1[8, 5:30] = 0.8
        level2[8, 6:29] = 0.7
        level3[12, 5:30] = 0.8
        persistence = edge_persistence_map([level1, level2, level3], thresholds=0.5, tolerance=1)
        self.assertGreater(persistence[8, 10], persistence[12, 10])

        quality = contour_quality_scores(filtered, level1, persistence, min_size=5)
        self.assertEqual(len(quality), 1)
        self.assertGreater(quality[0].score, 0.0)

        image = np.zeros((32, 40), dtype=float)
        overlay = confidence_colored_overlay(image, filtered, level1, persistence=persistence)
        self.assertEqual(overlay.shape, (32, 40, 3))
        self.assertTrue(np.all(overlay >= 0.0))
        self.assertTrue(np.all(overlay <= 1.0))

    def test_temporal_contour_stabilizer_ages_edges(self):
        stabilizer = TemporalContourStabilizer(response_decay=0.5, edge_decay=0.5, low=0.2, high=0.6, min_age=0.2)
        response = np.zeros((12, 12), dtype=float)
        response[5, 3:9] = 1.0
        _, stable = stabilizer.update(response, response > 0.6)
        self.assertTrue(stable[5, 5])

        empty = np.zeros_like(response)
        _, aged = stabilizer.update(empty, empty > 0.6)
        self.assertTrue(aged[5, 5])
        stabilizer.update(empty, empty > 0.6)
        _, faded = stabilizer.update(empty, empty > 0.6)
        self.assertFalse(faded[5, 5])

    def test_adaptive_roi_and_roi_overlay(self):
        previous = np.zeros((48, 64), dtype=bool)
        previous[18:30, 22:36] = True
        roi = adaptive_roi_mask(previous.shape, previous_contour=previous, padding=4)
        self.assertTrue(roi[16, 20])
        self.assertFalse(roi[4, 4])
        bounds = roi_bounds(roi, padding=0)
        self.assertIsNotNone(bounds)
        assert bounds is not None
        self.assertLess(bounds[0].start, bounds[0].stop)

        image = np.zeros((48, 64), dtype=float)
        image[18:30, 22:36] = 1.0
        image[4:10, 4:10] = 1.0
        overlay, response, contour = vdm_contour_overlay_roi(
            image,
            roi,
            padding=2,
            sigma=0.5,
            alpha=0.2,
            low=0.35,
            high=0.55,
            contour_width=0,
            thin=True,
        )
        self.assertEqual(overlay.shape, (48, 64, 3))
        self.assertEqual(response.shape, image.shape)
        self.assertTrue(contour[18:30, 22:36].any())
        self.assertFalse(contour[4:10, 4:10].any())

    def test_curved_gap_linking_connects_arc_break(self):
        edge = np.zeros((40, 50), dtype=bool)
        edge[24, 10:18] = True
        edge[21, 24:32] = True
        confidence = np.zeros_like(edge, dtype=float)
        confidence[20:25, 17:25] = 0.25
        linked, links = link_edge_gaps(
            edge,
            confidence,
            max_gap=10,
            angle_tolerance_deg=40,
            bridge="curve",
            return_links=True,
        )
        self.assertEqual(len(links), 1)
        self.assertGreater(np.count_nonzero(linked & ~edge), 0)

    def test_vdm_color_blocks_returns_rgb_and_labels(self):
        image = np.zeros((48, 48, 3), dtype=float)
        image[:24, :, :] = (0.8, 0.2, 0.1)
        image[24:, :, :] = (0.1, 0.4, 0.8)
        config = ColorBlockConfig(
            segment=AdaptiveSegmentConfig(
                sigmas=(1.2, 0.5),
                barriers=(0.52, 0.44),
                alphas=(0.5, 0.25),
                min_size=20,
            ),
            palette_levels=6,
        )
        blocks, labels = vdm_color_blocks(image, config=config, return_labels=True)
        self.assertEqual(blocks.shape, image.shape)
        self.assertEqual(labels.shape, image.shape[:2])
        self.assertTrue(np.all(blocks >= 0.0))
        self.assertTrue(np.all(blocks <= 1.0))

    def test_vdm_vectorize_returns_svg_paths(self):
        image = np.zeros((64, 64), dtype=float)
        image[16:48, 20:44] = 1.0
        config = VectorizeConfig(
            sigma=0.5,
            alpha=0.25,
            low=0.35,
            high=0.55,
            min_component_size=8,
            simplify_tolerance=1.5,
        )
        svg, polylines, mask = vdm_vectorize(image, config=config)
        self.assertIn("<svg", svg)
        self.assertIn("<path", svg)
        self.assertGreaterEqual(len(polylines), 1)
        self.assertEqual(mask.shape, image.shape)

    def test_primitive_fitting_detects_line_and_arc(self):
        line = np.column_stack([np.linspace(0, 20, 16), np.linspace(3, 3, 16)])
        line_primitives = fit_polyline_primitives(line)
        self.assertEqual(len(line_primitives), 1)
        self.assertEqual(line_primitives[0].kind, "line")

        theta = np.linspace(0.0, np.pi / 2.0, 32)
        arc = np.column_stack([30 + 12 * np.cos(theta), 30 + 12 * np.sin(theta)])
        arc_primitives = fit_polyline_primitives(arc)
        self.assertEqual(len(arc_primitives), 1)
        self.assertIn(arc_primitives[0].kind, {"arc", "quadratic"})

    def test_closed_shape_fitting_detects_common_shapes(self):
        theta = np.linspace(0.0, 2.0 * np.pi, 96)
        circle = np.column_stack([40 + 15 * np.cos(theta), 35 + 15 * np.sin(theta)])
        circle_shape = fit_closed_shape(circle)
        self.assertIsNotNone(circle_shape)
        assert circle_shape is not None
        self.assertEqual(circle_shape.kind, "circle")

        ellipse = np.column_stack([50 + 24 * np.cos(theta), 42 + 11 * np.sin(theta)])
        ellipse_shape = fit_closed_shape(ellipse)
        self.assertIsNotNone(ellipse_shape)
        assert ellipse_shape is not None
        self.assertEqual(ellipse_shape.kind, "ellipse")

        rect = np.array(
            [
                [10, 10], [40, 10], [40, 28], [10, 28], [10, 10],
            ],
            dtype=float,
        )
        rect_shape = fit_closed_shape(rect)
        self.assertIsNotNone(rect_shape)
        assert rect_shape is not None
        self.assertIn(rect_shape.kind, {"rectangle", "square"})

        trapezoid = np.array(
            [
                [12, 10], [44, 10], [36, 30], [20, 30], [12, 10],
            ],
            dtype=float,
        )
        trap_shape = fit_closed_shape(trapezoid)
        self.assertIsNotNone(trap_shape)
        assert trap_shape is not None
        self.assertEqual(trap_shape.kind, "trapezoid")

    def test_corner_sensitive_fitting_keeps_square_corners(self):
        square = np.array(
            [[12, 12], [42, 12], [42, 42], [12, 42], [12, 12]],
            dtype=float,
        )
        primitives = fit_polyline_primitives(square)
        self.assertEqual(len(primitives), 4)
        self.assertTrue(all(p.kind == "line" for p in primitives))

    def test_trapezoid_with_tiny_tick_is_simplified(self):
        points = np.array(
            [
                [12, 10], [28, 10], [30, 7], [32, 10], [44, 10],
                [36, 30], [20, 30], [12, 10],
            ],
            dtype=float,
        )
        shape = fit_closed_shape(points)
        self.assertIsNotNone(shape)
        assert shape is not None
        self.assertEqual(shape.kind, "trapezoid")
        primitives = fit_polyline_primitives(points)
        self.assertEqual(len(primitives), 4)

    def test_short_feature_pruning_merges_long_lines(self):
        points = np.array(
            [
                [0, 0], [20, 0], [24, 2.5], [28, 0], [52, 0],
            ],
            dtype=float,
        )
        primitives = fit_polyline_primitives(points)
        self.assertEqual(len(primitives), 1)
        self.assertEqual(primitives[0].kind, "line")
        self.assertAlmostEqual(primitives[0].points[0][0], 0.0)
        self.assertAlmostEqual(primitives[0].points[-1][0], 52.0)

    def test_two_circle_splice_splits_into_multiple_curves(self):
        theta1 = np.linspace(np.deg2rad(210), np.deg2rad(310), 36)
        theta2 = np.linspace(np.deg2rad(230), np.deg2rad(120), 42)
        arc1 = np.column_stack([30 + 22 * np.cos(theta1), 38 + 22 * np.sin(theta1)])
        arc2 = np.column_stack([58 + 19 * np.cos(theta2), 42 + 19 * np.sin(theta2)])
        points = np.vstack([arc1, arc2])
        primitives = fit_polyline_primitives(points)
        self.assertGreaterEqual(len(primitives), 2)
        self.assertTrue(any(p.kind in {"arc", "quadratic", "cubic"} for p in primitives))

    def test_free_curve_can_use_cubic_bezier(self):
        x = np.linspace(0, 60, 64)
        y = 20 + 12 * np.sin(x / 18.0)
        points = np.column_stack([x, y])
        primitives = fit_polyline_primitives(points)
        self.assertTrue(any(p.kind in {"quadratic", "cubic"} for p in primitives))

    def test_vdm_vectorize_primitives_outputs_svg_commands(self):
        image = np.zeros((96, 96), dtype=float)
        yy, xx = np.indices(image.shape)
        circle = (xx - 48) ** 2 + (yy - 48) ** 2 < 24**2
        image[circle] = 1.0
        config = VectorizeConfig(
            sigma=0.5,
            alpha=0.25,
            low=0.35,
            high=0.55,
            min_component_size=8,
            simplify_tolerance=1.2,
        )
        svg, primitive_paths, polylines, mask = vdm_vectorize_primitives(image, config=config)
        self.assertIn("<svg", svg)
        self.assertTrue(("A " in svg) or ("Q " in svg) or ("L " in svg))
        self.assertGreaterEqual(len(primitive_paths), 1)
        self.assertGreaterEqual(len(polylines), 1)
        self.assertEqual(mask.shape, image.shape)

    def test_video_overlay_sequence_and_gif(self):
        frames = []
        for offset in range(3):
            frame = np.zeros((32, 40, 3), dtype=np.uint8)
            frame[8:22, 8 + offset : 20 + offset, :] = (220, 210, 180)
            frames.append(frame)
        config = VideoOverlayConfig(sigma=0.5, alpha=0.3, low=0.35, high=0.55)
        overlays, stats = overlay_frame_sequence(frames, config=config)
        self.assertEqual(len(overlays), 3)
        self.assertEqual(overlays[0].shape, frames[0].shape)
        self.assertEqual(stats.frames, 3)
        self.assertGreater(stats.fps, 0.0)

        with TemporaryDirectory() as tmp:
            path = f"{tmp}/overlay.gif"
            gif_stats = save_overlay_gif(frames, path, fps=8.0, config=config)
            self.assertEqual(gif_stats.frames, 3)

    def test_video_overlay_supports_thin_contours(self):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        frame[:, 24:, :] = 255
        config = VideoOverlayConfig(
            sigma=0.0,
            alpha=0.2,
            low=0.35,
            high=0.55,
            contour_width=0,
            thin=True,
        )
        overlay, response, contour = overlay_video_frame(frame, config=config)
        self.assertEqual(overlay.shape, frame.shape)
        self.assertEqual(response.shape, frame.shape[:2])
        self.assertEqual(len(np.flatnonzero(contour.any(axis=0))), 1)

    def test_video_sequence_optimized_profile_runs(self):
        frames = []
        for offset in range(4):
            frame = np.zeros((40, 52, 3), dtype=np.uint8)
            frame[12:28, 14 + offset : 30 + offset, :] = (230, 220, 190)
            frames.append(frame)
        config = VideoOverlayConfig(
            sigma=0.5,
            alpha=0.3,
            low=0.35,
            high=0.55,
            contour_width=0,
            thin=True,
            link_gaps=True,
            min_component_size=4,
            color_by_confidence=True,
            temporal_smoothing=True,
            adaptive_roi=True,
            roi_padding=4,
        )
        overlays, stats = overlay_frame_sequence(frames, config=config)
        self.assertEqual(len(overlays), 4)
        self.assertEqual(overlays[0].shape, frames[0].shape)
        self.assertEqual(stats.frames, 4)


class RegistrationTests(unittest.TestCase):
    def test_rigid_registration_recovers_translation(self):
        fixed = np.zeros((96, 96), dtype=float)
        fixed[24:70, 30:66] = 0.7
        fixed[34:48, 42:56] = 1.0
        moving = ndi.shift(fixed, shift=(-3, 5), order=1, mode="constant", cval=0.0)
        config = RigidRegistrationConfig(
            angle_range=0.0,
            max_shift=8,
            threshold=0.50,
            sigma=0.7,
            alpha=0.35,
            max_points=1500,
        )
        transform, _, _ = register_rigid_vdm(fixed, moving, config=config)
        self.assertAlmostEqual(transform.tx, -5.0, delta=1.0)
        self.assertAlmostEqual(transform.ty, 3.0, delta=1.0)
        self.assertLess(transform.score, 1.5)

    def test_pyramid_registration_handles_larger_motion(self):
        fixed = np.zeros((96, 96), dtype=float)
        fixed[22:68, 26:62] = 0.65
        fixed[32:45, 36:53] = 1.0
        fixed[58:78, 62:84] = 0.82
        moving = ndi.rotate(fixed, 5.0, reshape=False, order=1, mode="constant", cval=0.0)
        moving = ndi.shift(moving, shift=(-5, 9), order=1, mode="constant", cval=0.0)
        config = RigidRegistrationConfig(
            angle_range=8.0,
            angle_step=1.0,
            max_shift=12,
            threshold=0.52,
            sigma=0.8,
            alpha=0.35,
            max_points=900,
            pyramid_levels=2,
            refine_steps=1,
            robust_quantile=0.85,
        )
        result = register_rigid_vdm_result(fixed, moving, config=config)
        self.assertAlmostEqual(result.transform.angle_deg, 5.0, delta=1.5)
        self.assertAlmostEqual(result.transform.tx, -9.0, delta=2.0)
        self.assertAlmostEqual(result.transform.ty, 5.0, delta=2.0)
        self.assertLess(result.after_error, result.before_error)

    def test_warp_image_rigid_preserves_shape(self):
        image = np.zeros((32, 40), dtype=float)
        image[8:20, 10:26] = 1.0
        warped = warp_image_rigid(image, RigidTransform2D(angle_deg=3.0, tx=2.0, ty=-1.0))
        self.assertEqual(warped.shape, image.shape)


if __name__ == "__main__":
    unittest.main()
