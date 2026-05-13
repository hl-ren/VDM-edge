from .ar import (
    cheap_gradient_overlay,
    edge_gradients,
    mask_contour,
    overlay_contour,
    vdm_contour_mask,
    vdm_contour_mask_roi,
    vdm_contour_overlay,
    vdm_contour_overlay_roi,
)
from .drivers import driving_energy
from .features import registration_features
from .geometry import (
    PathPrimitive,
    PrimitiveFitConfig,
    ShapeFit,
    cleanup_primitives,
    fit_polyline_primitives,
    fit_closed_shape,
    fit_primitives_for_polylines,
    curvature_values,
    primitives_to_svg_path,
)
from .linking import EdgeGapLink, edge_endpoints, link_edge_gaps
from .registration import (
    RigidRegistrationConfig,
    RigidRegistrationResult,
    RigidTransform2D,
    contour_points,
    contour_points_weighted,
    refine_rigid_contours,
    register_rigid_contours,
    register_rigid_contours_pyramid,
    register_rigid_vdm,
    register_rigid_vdm_result,
    transform_points,
    vdm_confidence_map,
    warp_image_rigid,
)
from .segmentation import (
    AdaptiveSegmentConfig,
    MultiscaleEdgeConfig,
    adaptive_vdm_segment,
    barrier_segments,
    multiscale_vdm_edges,
    multiscale_vdm_segment,
)
from .stability import (
    ContourQuality,
    TemporalContourStabilizer,
    adaptive_roi_mask,
    confidence_colored_overlay,
    contour_quality_scores,
    edge_persistence_map,
    filter_edge_components,
    roi_bounds,
)
from .stylize import (
    ColorBlockConfig,
    as_rgb_float,
    label_boundaries,
    labels_to_color_blocks,
    vdm_color_blocks,
)
from .threshold import centerline_suppression, hysteresis_threshold, nonmax_suppression
from .topology import (
    RegionEdge,
    RegionStats,
    ScaleTopology,
    MultiscaleTopology,
    fill_unlabeled_nearest,
    hierarchy_from_levels,
    labels_from_edge_levels,
    merge_with_multiscale_support,
    merge_weak_boundaries,
    multiscale_topology,
    region_adjacency,
    region_stats,
    renumber_labels,
)
from .transform import phase_transform, resolve_scale, vdm_transform
from .vectorize import (
    VectorizeConfig,
    edge_mask_to_polylines,
    primitives_to_svg,
    polylines_to_svg,
    simplify_polyline,
    vdm_edge_mask,
    vdm_vectorize,
    vdm_vectorize_primitives,
)
from .video import (
    VideoOverlayConfig,
    VideoOverlayStats,
    overlay_frame_sequence,
    overlay_video_frame,
    process_video_file_cv2,
    save_overlay_gif,
)


def vdm_edge(
    image,
    driver="scharr",
    *,
    sigma=1.0,
    alpha=0.15,
    tau="p95",
    q=95.0,
    mode="soft",
    normalize=True,
):
    """Compute a VDM-style soft edge-confidence field."""
    energy = driving_energy(image, driver=driver, sigma=sigma, normalize=normalize)
    return vdm_transform(energy, tau=tau, alpha=alpha, q=q, mode=mode)


def vdm_segment(
    image,
    driver="scharr",
    *,
    sigma=1.0,
    alpha=0.15,
    barrier=0.45,
    min_size=12,
):
    """Segment low-boundary-confidence basins separated by VDM edge barriers."""
    edge = vdm_edge(image, driver=driver, sigma=sigma, alpha=alpha)
    return barrier_segments(edge, barrier=barrier, min_size=min_size)


def vdm_registration_features(
    image,
    channels=("intensity", "edge"),
    *,
    driver="scharr",
    sigma=1.0,
    alpha=0.15,
):
    """Build simple intensity/edge feature channels for image registration."""
    edge = vdm_edge(image, driver=driver, sigma=sigma, alpha=alpha)
    return registration_features(image, edge, channels=channels)


__all__ = [
    "AdaptiveSegmentConfig",
    "ColorBlockConfig",
    "EdgeGapLink",
    "MultiscaleEdgeConfig",
    "ContourQuality",
    "PathPrimitive",
    "PrimitiveFitConfig",
    "ShapeFit",
    "RegionEdge",
    "RegionStats",
    "ScaleTopology",
    "MultiscaleTopology",
    "RigidRegistrationConfig",
    "RigidRegistrationResult",
    "RigidTransform2D",
    "VectorizeConfig",
    "VideoOverlayConfig",
    "VideoOverlayStats",
    "TemporalContourStabilizer",
    "adaptive_roi_mask",
    "adaptive_vdm_segment",
    "as_rgb_float",
    "barrier_segments",
    "centerline_suppression",
    "cheap_gradient_overlay",
    "cleanup_primitives",
    "contour_points",
    "contour_points_weighted",
    "contour_quality_scores",
    "confidence_colored_overlay",
    "curvature_values",
    "driving_energy",
    "edge_gradients",
    "edge_endpoints",
    "edge_persistence_map",
    "filter_edge_components",
    "edge_mask_to_polylines",
    "fit_polyline_primitives",
    "fit_closed_shape",
    "fit_primitives_for_polylines",
    "fill_unlabeled_nearest",
    "hysteresis_threshold",
    "hierarchy_from_levels",
    "labels_from_edge_levels",
    "label_boundaries",
    "labels_to_color_blocks",
    "link_edge_gaps",
    "mask_contour",
    "merge_weak_boundaries",
    "merge_with_multiscale_support",
    "multiscale_vdm_edges",
    "multiscale_vdm_segment",
    "multiscale_topology",
    "nonmax_suppression",
    "overlay_contour",
    "overlay_frame_sequence",
    "overlay_video_frame",
    "phase_transform",
    "primitives_to_svg",
    "primitives_to_svg_path",
    "polylines_to_svg",
    "process_video_file_cv2",
    "refine_rigid_contours",
    "register_rigid_contours",
    "register_rigid_contours_pyramid",
    "register_rigid_vdm",
    "register_rigid_vdm_result",
    "registration_features",
    "region_adjacency",
    "region_stats",
    "renumber_labels",
    "resolve_scale",
    "roi_bounds",
    "simplify_polyline",
    "transform_points",
    "vdm_edge",
    "vdm_confidence_map",
    "vdm_contour_mask",
    "vdm_contour_mask_roi",
    "vdm_contour_overlay",
    "vdm_contour_overlay_roi",
    "vdm_color_blocks",
    "vdm_registration_features",
    "vdm_edge_mask",
    "vdm_segment",
    "vdm_transform",
    "vdm_vectorize",
    "vdm_vectorize_primitives",
    "save_overlay_gif",
    "warp_image_rigid",
]
