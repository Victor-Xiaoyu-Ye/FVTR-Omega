"""Sparse GT correspondence checks with explicit target-view occlusion handling.

Only points behind the target's measured surface may be occluded. Points in
front of it contradict measured free space and remain evidence against a pair.
This is an input audit, not a training loss or a change to the GT valid mask.
"""

import math

import numpy as np

PROTOCOL = {
    "version": 2,
    "sample_stride": 16,
    "min_overlap_fraction": 0.05,
    "max_median_relative_z_error": 0.1,
    # Reuse the existing 10% agreement tolerance on both sides of the surface.
    # A smaller visibility tolerance would reject a uniformly +7% noisy pair
    # for having no visible support despite meeting the original error gate.
    "occlusion_relative_z_tolerance": 0.1,
    "max_free_space_violation_fraction": 0.1,
    "directions": "all_12",
    "visibility_policy": "projected_z_le_target_z_times_one_plus_tolerance",
    "target_sampling": "nearest_pixel_with_float_in_image_bounds",
}


def _median(values):
    return float(np.median(values)) if len(values) else None


def failure_reasons(row, protocol):
    reasons = []
    if row["overlap_fraction"] < protocol["min_overlap_fraction"]:
        reasons.append("insufficient_projected_overlap")
    if row["visible_overlap_fraction"] < protocol["min_overlap_fraction"]:
        reasons.append("insufficient_visible_support")
    if row["median_relative_z_error"] is None or (
        row["median_relative_z_error"] > protocol["max_median_relative_z_error"]
    ):
        reasons.append("visible_depth_disagreement")
    if row["free_space_violation_fraction"] is None or (
        row["free_space_violation_fraction"]
        > protocol["max_free_space_violation_fraction"]
    ):
        reasons.append("free_space_violation")
    return reasons


def measure_pair(first, second, protocol):
    """Return raw and visibility-aware evidence even when the audit fails."""
    depth, valid = first["depth"], first["valid"]
    k1, k2 = first["intrinsics"], second["intrinsics"]
    stride = protocol["sample_stride"]
    if type(stride) is not int or stride < 1 or protocol.get("version") != 2:
        raise ValueError("Invalid visibility geometry protocol")
    ys, xs = np.meshgrid(
        np.arange(0, depth.shape[0], stride),
        np.arange(0, depth.shape[1], stride),
        indexing="ij",
    )
    ys, xs = ys.ravel(), xs.ravel()
    keep = valid[ys, xs]
    ys, xs = ys[keep], xs[keep]
    z = depth[ys, xs].astype(np.float64)
    points = np.stack(
        ((xs - k1[0, 2]) * z / k1[0, 0], (ys - k1[1, 2]) * z / k1[1, 1], z)
    )
    transform = (
        np.linalg.inv(second["camera_to_world"].astype(np.float64))
        @ first["camera_to_world"]
    )
    points = transform[:3, :3] @ points + transform[:3, 3:4]
    if not np.isfinite(points).all() or not np.isfinite(z).all() or (z <= 0).any():
        raise ValueError("Nonfinite/nonpositive geometry in valid source points")
    positive = points[2] > 0
    px = k2[0, 0] * points[0] / np.maximum(points[2], 1e-8) + k2[0, 2]
    py = k2[1, 1] * points[1] / np.maximum(points[2], 1e-8) + k2[1, 2]
    h, w = second["depth"].shape
    # Restrict to roundable in-image coordinates before integer conversion.
    inside = positive & (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    px, py = np.rint(px[inside]).astype(np.int64), np.rint(py[inside]).astype(np.int64)
    projected = points[2, inside]
    use = second["valid"][py, px]
    target = second["depth"][py[use], px[use]].astype(np.float64)
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Nonfinite/nonpositive geometry in valid target points")
    signed = (projected[use] - target) / target
    errors = np.abs(signed)
    occluded = signed > protocol["occlusion_relative_z_tolerance"]
    visible = ~occluded
    free_space = signed < -protocol["max_median_relative_z_error"]
    count, overlap, visible_count = len(z), len(errors), int(visible.sum())
    free_count = int(free_space.sum())
    row = {
        "geometry_version": 2,
        "sampled_source_points": count,
        "overlapping_valid_points": overlap,
        "overlap_fraction": overlap / max(1, count),
        "raw_median_relative_z_error": _median(errors),
        "fraction_below_5_percent": float((errors < 0.05).mean()) if overlap else None,
        "occluded_points": int(occluded.sum()),
        "occluded_fraction": float(occluded.mean()) if overlap else 0.0,
        "visible_points": visible_count,
        "visible_overlap_fraction": visible_count / max(1, count),
        "median_relative_z_error": _median(errors[visible]),
        "free_space_violation_points": free_count,
        "free_space_violation_fraction": free_count / visible_count
        if visible_count
        else None,
        "raw_signed_relative_z_quantiles": np.quantile(signed, [0.1, 0.5, 0.9]).tolist()
        if overlap
        else None,
    }
    row["failure_reasons"] = failure_reasons(row, protocol)
    row["passed"] = not row["failure_reasons"]
    return row


def validate_result(row, protocol):
    """Reject stale/forged/incomplete evidence when staging a sealed snapshot."""
    counts = [
        row[k]
        for k in (
            "sampled_source_points",
            "overlapping_valid_points",
            "visible_points",
            "occluded_points",
            "free_space_violation_points",
        )
    ]
    if any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("Invalid visibility geometry counts")
    sampled, overlap, visible, occluded, free_space = counts
    if not (
        0 < visible <= overlap <= sampled
        and visible + occluded == overlap
        and free_space <= visible
    ):
        raise ValueError("Invalid visibility geometry support")
    for key, expected in {
        "overlap_fraction": overlap / sampled,
        "visible_overlap_fraction": visible / sampled,
        "occluded_fraction": occluded / overlap,
        "free_space_violation_fraction": free_space / visible,
    }.items():
        value = row[key]
        if not isinstance(value, (float, int)) or not math.isclose(
            value, expected, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(f"Visibility geometry fraction differs: {key}")
    for key in (
        "raw_median_relative_z_error",
        "median_relative_z_error",
        "fraction_below_5_percent",
    ):
        value = row[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid visibility geometry statistic: {key}")
    if row["fraction_below_5_percent"] > 1 or row.get("geometry_version") != 2:
        raise ValueError("Invalid visibility geometry version/fraction")
    quantiles = row.get("raw_signed_relative_z_quantiles")
    if (
        not isinstance(quantiles, list)
        or len(quantiles) != 3
        or not all(math.isfinite(x) for x in quantiles)
        or quantiles != sorted(quantiles)
    ):
        raise ValueError("Invalid signed geometry quantiles")
    if (
        row.get("passed") is not True
        or row.get("failure_reasons") != []
        or failure_reasons(row, protocol)
    ):
        raise ValueError("Four-view visible geometry evidence failed")


class WindowGeometryError(ValueError):
    def __init__(self, details):
        self.details = details
        failed = [
            {
                "frame_ids": w["frame_ids"],
                "directions": [d for d in w["directions"] if not d["passed"]],
            }
            for w in details["geometry"]
        ]
        failed = [w for w in failed if w["directions"]]
        first = failed[0]
        direction = first["directions"][0]
        super().__init__(
            f"Four-view geometry failed: scene={details['scene_id']}, "
            f"frames={first['frame_ids']}, direction={direction['source']}->{direction['target']}, "
            f"raw_z_error={direction['raw_median_relative_z_error']}, "
            f"occluded_fraction={direction['occluded_fraction']:.4f}, "
            f"visible_overlap={direction['visible_overlap_fraction']:.4f}, "
            f"visible_z_error={direction['median_relative_z_error']}, "
            f"free_space_fraction={direction['free_space_violation_fraction']}, "
            f"reasons={direction['failure_reasons']}; all windows/directions saved in node report"
        )
