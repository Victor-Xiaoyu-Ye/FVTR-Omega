"""DTU surface formulas adapted from vendored DA3 (Apache-2.0).

Accuracy uses observed predicted points; completeness uses all in-bounds
predictions and GT above Plane. Both discard distances >=20 mm, just as the
vendored evaluator. This fixed-view unposed protocol is not the 49-view board.
"""

import sys
import time
from pathlib import Path

import numpy as np

from fvtr.paper_eval.metrics import _poses, pose_metrics

from .surface import greedy_keep, nearest_distances


class SurfaceNotEvaluable(ValueError):
    """Valid prediction with no points/distances allowed by the fixed protocol."""


def surface_metrics(
    points, gt, obs, bb, res, plane, *, density=0.2, patch=60, max_dist=20
):
    points, gt = (np.asarray(x, dtype=np.float64) for x in (points, gt))
    if any(
        x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all()
        for x in (points, gt)
    ):
        raise ValueError("DTU surface clouds must be nonempty finite N,3")
    points = points.copy()
    np.random.default_rng(42).shuffle(points)
    keep = greedy_keep(points, density)
    down = points[keep]
    inbound = ((down >= bb[:1] - patch) & (down < bb[1:] + patch * 2)).all(-1)
    inside = down[inbound]
    grid = np.around((inside - bb[:1]) / res).astype(np.int64)
    valid = ((grid >= 0) & (grid < np.asarray(obs.shape))).all(-1)
    grid = grid[valid]
    observed = inside[valid][obs[grid[:, 0], grid[:, 1], grid[:, 2]].astype(bool)]
    above = gt[gt @ plane[:3] + plane[3] > 0]
    if any(len(x) == 0 for x in (inside, observed, above)):
        raise SurfaceNotEvaluable(
            "No DTU evaluable points after ObsMask/Plane; cannot report NaN"
        )
    # Thresholds are protocol-fixed; smaller custom bounds cannot preserve F5.
    if max_dist <= 5:
        raise ValueError("DTU outlier bound must exceed every F-score threshold")
    accuracy = nearest_distances(gt, observed, max_dist, "accuracy")
    completeness = nearest_distances(inside, above, max_dist, "completeness")
    good_a, good_c = accuracy < max_dist, completeness < max_dist
    if not good_a.any() or not good_c.any():
        raise SurfaceNotEvaluable(
            "All DTU distances exceed outlier threshold; no valid mean"
        )
    acc, comp = float(accuracy[good_a].mean()), float(completeness[good_c].mean())
    result = {
        "surface_accuracy_mm": acc,
        "surface_completeness_mm": comp,
        "surface_overall_mm": (acc + comp) / 2,
        "surface_accuracy_outlier_fraction": float((~good_a).mean()),
        "surface_completeness_outlier_fraction": float((~good_c).mean()),
        "points_fused": len(points),
        "points_downsampled": len(down),
        "points_in_bounds": len(inside),
        "points_observed": len(observed),
        "gt_points_above_plane": len(above),
    }
    # Additional untruncated F-scores expose otherwise hidden outlier mass.
    for threshold in (1, 2, 5):
        p, r = (
            float((accuracy <= threshold).mean()),
            float((completeness <= threshold).mean()),
        )
        result[f"surface_precision_{threshold}mm"] = p
        result[f"surface_recall_{threshold}mm"] = r
        result[f"surface_fscore_{threshold}mm"] = 2 * p * r / (p + r) if p + r else 0.0
    return result


def align_poses(gt_w2c, pred_w2c, vendor_source):
    gt_w2c, pred_w2c = _poses(gt_w2c), _poses(pred_w2c)
    sys.path.insert(0, str(Path(vendor_source)))
    from depth_anything_3.utils.pose_align import align_poses_umeyama

    r, t, scale, aligned = align_poses_umeyama(
        gt_w2c.copy(),
        pred_w2c.copy(),
        ransac=True,
        return_aligned=True,
        random_state=42,
    )
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid DTU camera Sim3 scale")
    _poses(aligned)
    return (
        float(scale),
        aligned,
        {"rotation": r.tolist(), "translation_mm": t.tolist(), "scale": float(scale)},
    )


def fuse(depth, k, w2c, masks, scale, max_points=4_000_000):
    if depth.ndim != 3 or masks.shape != depth.shape or len(k) != len(depth):
        raise ValueError("DTU prediction/mask shape mismatch")
    if not np.isfinite(depth).all() or np.any(depth <= 0) or not np.isfinite(k).all():
        raise ValueError("Invalid DTU predictions; no prediction-driven exclusions")
    c2w = np.linalg.inv(_poses(w2c))
    clouds = []
    for frame in range(len(depth)):
        if k[frame, 0, 0] <= 0 or k[frame, 1, 1] <= 0:
            raise ValueError("Nonpositive predicted focal length")
        y, x = np.nonzero(masks[frame] & (depth[frame] * scale > 0.001))
        z = depth[frame, y, x].astype(np.float64) * scale
        pixels = np.stack([x, y, np.ones_like(x)], axis=-1)
        camera = (pixels @ np.linalg.inv(k[frame]).T) * z[:, None]
        clouds.append(camera @ c2w[frame, :3, :3].T + c2w[frame, :3, 3])
    points = np.concatenate(clouds)
    if len(points) > max_points:
        points = points[
            np.random.default_rng(42).choice(len(points), max_points, replace=False)
        ]
    if not len(points):
        raise ValueError("Empty DTU fused prediction")
    return points


def score(
    prediction,
    record,
    assets,
    vendor_source,
    preview_directory=None,
    progress=None,
    cached_metrics=None,
):
    from .formats import foreground, observation, ply_points

    frame_lookup = {f["camera_index"]: f for f in record["frames"]}
    frames = [frame_lookup[int(i)] for i in prediction["camera_indices"]]
    gt_w2c = np.asarray([f["extrinsics"] for f in frames])
    pred_w2c = _poses(prediction["extrinsics"])
    result = {
        "surface_status": "pending",
        **pose_metrics(np.linalg.inv(pred_w2c), np.linalg.inv(gt_w2c)),
    }
    if cached_metrics is not None:
        if cached_metrics.get("surface_status") not in ("complete", "not_evaluable"):
            raise ValueError("Cannot reuse incomplete DTU surface metrics")
        result.update(cached_metrics)
    if progress is not None:
        progress(result)
    started = time.monotonic()
    timings = {}

    def elapsed(stage):
        nonlocal started
        timings[stage] = time.monotonic() - started
        print(f"DTU score stage={stage} seconds={timings[stage]:.3f}", flush=True)
        started = time.monotonic()

    masks = np.stack(
        [foreground(assets.pinned(f["mask"]), record["native_hw"]) for f in frames]
    )
    elapsed("mask_read")
    scale, aligned, alignment = align_poses(gt_w2c, pred_w2c, vendor_source)
    points = fuse(prediction["depth"], prediction["intrinsics"], aligned, masks, scale)
    result["alignment"] = alignment
    elapsed("alignment_and_fusion")
    gt = ply_points(assets.pinned(record["gt"]))
    elapsed("surface_asset_read")
    if cached_metrics is not None:
        if cached_metrics.get("surface_status") not in ("complete", "not_evaluable"):
            raise ValueError("Cannot reuse incomplete DTU surface metrics")
        result.update(cached_metrics)
        result["reused_surface_metrics"] = True
    else:
        obs, bb, res, plane = observation(
            assets.pinned(record["observation"]), assets.pinned(record["plane"])
        )
        try:
            result.update(
                surface_metrics(points, gt, obs, bb, res, plane),
                surface_status="complete",
            )
        except SurfaceNotEvaluable as exc:
            result.update(surface_status="not_evaluable", surface_error=str(exc))
    elapsed("surface_metrics")
    result["score_stage_seconds"] = timings.copy()
    if progress is not None:
        progress(result)
    if preview_directory is not None:
        from .previews import reference_range, write

        write(
            preview_directory,
            assets.pinned(frames[0]["rgb"]),
            prediction["depth"][0] * scale,
            masks[0],
            points,
            gt,
            alignment,
            reference_range(gt, frames[0], record["native_hw"]),
        )
        elapsed("previews")
    result["score_stage_seconds"] = timings
    return result
