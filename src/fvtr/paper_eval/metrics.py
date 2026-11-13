"""Window-scale-aligned geometry and sampled visible-surface cloud metrics.

This is NOT official ScanNet++ whole-mesh evaluation. Its reference is the union
of valid rendered depths in the fixed input views, in metric first-camera space.
No per-frame scale, ICP, confidence filtering or independent cloud alignment.
"""

import math

import numpy as np
import torch


def _array(value):
    return (
        value.detach().float().cpu().numpy()
        if isinstance(value, torch.Tensor)
        else np.asarray(value)
    )


def _poses(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape[-2:] == (3, 4):
        row = np.zeros((*value.shape[:-2], 1, 4))
        row[..., 0, 3] = 1
        value = np.concatenate([value, row], axis=-2)
    if value.shape[-2:] != (4, 4) or not np.isfinite(value).all():
        raise ValueError("Invalid camera matrices")
    if not np.allclose(value[..., 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError("Invalid homogeneous camera bottom row")
    r = value[..., :3, :3]
    if not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=2e-3, rtol=0):
        raise ValueError("Camera rotations are not orthonormal")
    if np.any(np.linalg.det(r) <= 0):
        raise ValueError("Camera reflection is invalid")
    return value


def _angle(rotation):
    cosine = np.clip((np.trace(rotation) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(cosine)))


def pose_metrics(pred_c2w, gt_c2w):
    rotations, translations, joint = [], [], []
    skipped = 0
    for i in range(len(gt_c2w)):
        for j in range(i + 1, len(gt_c2w)):
            p = np.linalg.inv(pred_c2w[j]) @ pred_c2w[i]
            g = np.linalg.inv(gt_c2w[j]) @ gt_c2w[i]
            r = _angle(p[:3, :3] @ g[:3, :3].T)
            rotations.append(r)
            pn, gn = np.linalg.norm(p[:3, 3]), np.linalg.norm(g[:3, 3])
            if gn < 1e-4:
                skipped += 1
                continue
            # An invalid predicted baseline is a failure, never silently excluded.
            t = (
                180.0
                if pn < 1e-8
                else float(
                    np.degrees(
                        np.arccos(
                            np.clip(np.dot(p[:3, 3], g[:3, 3]) / (pn * gn), -1, 1)
                        )
                    )
                )
            )
            translations.append(t)
            joint.append(max(r, t))
    return dict(
        camera_relative_rotation_deg=float(np.mean(rotations)) if rotations else None,
        camera_translation_direction_deg=float(np.mean(translations))
        if translations
        else None,
        pose_rotation_errors_deg=rotations,
        pose_translation_errors_deg=translations,
        pose_joint_errors_deg=joint,
        pose_pairs=len(rotations),
        pose_static_pairs_excluded=skipped,
        **{
            f"pose_auc_{threshold}": pose_auc(joint, threshold)
            for threshold in (5, 10, 20)
        },
    )


def pose_auc(errors, threshold):
    """Exact integral of the empirical success CDF, normalized to [0,1]."""
    if not errors:
        return None
    errors = np.asarray(errors, dtype=np.float64)
    if not np.isfinite(errors).all() or np.any(errors < 0) or threshold <= 0:
        raise ValueError("Invalid pose AUC inputs")
    return float(np.maximum(threshold - errors, 0).mean() / threshold)


def cloud_metrics(predicted, reference):
    """Symmetric unsquared nearest-neighbour distances, metres, no ICP."""
    from scipy.spatial import cKDTree

    predicted, reference = (
        np.asarray(x, dtype=np.float64) for x in (predicted, reference)
    )
    if any(
        x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all()
        for x in (predicted, reference)
    ):
        raise ValueError("Clouds must be nonempty finite N,3 arrays")
    accuracy = cKDTree(reference).query(predicted, workers=1)[0]
    completeness = cKDTree(predicted).query(reference, workers=1)[0]
    output = {
        "cloud_accuracy_m": float(accuracy.mean()),
        "cloud_completeness_m": float(completeness.mean()),
        "cloud_chamfer_m": float((accuracy.mean() + completeness.mean()) / 2),
        "cloud_predicted_points": len(predicted),
        "cloud_reference_points": len(reference),
    }
    for cm in (1, 2, 5):
        precision = float((accuracy <= cm / 100).mean())
        recall = float((completeness <= cm / 100).mean())
        output.update(
            {
                f"cloud_precision_{cm}cm": precision,
                f"cloud_recall_{cm}cm": recall,
                f"cloud_fscore_{cm}cm": 2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0,
            }
        )
    return output


def _sample_cloud(depth, k, c2w, indices):
    _v, h, w = depth.shape
    frame, rem = np.divmod(indices, h * w)
    y, x = np.divmod(rem, w)
    z = depth[frame, y, x]
    camera = np.stack(
        [
            (x - k[frame, 0, 2]) / k[frame, 0, 0] * z,
            (y - k[frame, 1, 2]) / k[frame, 1, 1] * z,
            z,
        ],
        axis=-1,
    )
    return np.einsum("nij,nj->ni", c2w[frame, :3, :3], camera) + c2w[frame, :3, 3]


def evaluate_geometry(
    prediction, target, *, max_cloud_points=50000, log_edge_threshold=0.05
):
    """Score one B=1 window after cropping network padding; CPU-only metrics."""
    if type(max_cloud_points) is not int or max_cloud_points < 1:
        raise ValueError("max_cloud_points must be positive")
    pred = _array(prediction["depth"])
    gt = _array(target["depth"])
    valid = _array(target["valid"]).astype(bool)
    if (
        pred.shape != gt.shape
        or gt.shape != valid.shape
        or gt.ndim != 4
        or gt.shape[0] != 1
    ):
        raise ValueError("Expected matching B=1,V,H,W depth and validity")
    pred, gt, valid = pred[0], gt[0], valid[0]
    if not valid.any() or not np.isfinite(gt[valid]).all() or np.any(gt[valid] <= 0):
        raise ValueError("Invalid target geometry")
    if not np.isfinite(pred).all() or np.any(pred <= 0):
        raise ValueError(
            "Prediction depth must be finite and positive; no invalid-pixel filtering"
        )
    ratios = gt[valid] / pred[valid]
    scale = float(np.median(ratios, overwrite_input=True))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid shared window scale")
    pred = pred * scale
    k = _array(prediction["intrinsics"])[0].astype(np.float64)
    kg = _array(target["intrinsics"])[0].astype(np.float64)
    if any(
        not np.isfinite(x).all() or np.any(x[:, [0, 1], [0, 1]] <= 0) for x in (k, kg)
    ):
        raise ValueError("Invalid intrinsics")
    pc = np.linalg.inv(_poses(_array(prediction["extrinsics"])[0]))
    gc = _poses(_array(target["camera_to_world"])[0])
    pc = np.linalg.inv(pc[:1]) @ pc
    gc = np.linalg.inv(gc[:1]) @ gc
    pc[:, :3, 3] *= scale
    absrel_sum = delta_sum = edge_sum = edge_count = gradient_sum = gradient_count = 0
    for p, g, m in zip(pred, gt, valid):
        rel = np.abs(p - g) / np.maximum(g, 1e-12)
        absrel_sum += float(rel[m].sum(dtype=np.float64))
        delta_sum += int((np.maximum(p[m] / g[m], g[m] / p[m]) < 1.25).sum())
        edges = np.zeros(m.shape, dtype=bool)
        lp, lg = np.log(p), np.log(np.maximum(g, 1e-12))
        for axis in (0, 1):
            first = (
                (slice(None, -1), slice(None))
                if axis == 0
                else (slice(None), slice(None, -1))
            )
            second = (
                (slice(1, None), slice(None))
                if axis == 0
                else (slice(None), slice(1, None))
            )
            adjacent = m[first] & m[second]
            gradient = lg[second] - lg[first]
            gradient_sum += float(
                np.abs((lp[second] - lp[first]) - gradient)[adjacent].sum(
                    dtype=np.float64
                )
            )
            gradient_count += int(adjacent.sum())
            boundary = adjacent & (np.abs(gradient) >= log_edge_threshold)
            edges[first] |= boundary
            edges[second] |= boundary
        edge_sum += float(rel[edges].sum(dtype=np.float64))
        edge_count += int(edges.sum())
    valid_indices = np.flatnonzero(valid)
    take = np.linspace(
        0,
        len(valid_indices) - 1,
        min(max_cloud_points, len(valid_indices)),
        dtype=np.int64,
    )
    indices = valid_indices[take]
    pp = _sample_cloud(pred, k, pc, indices)
    gp = _sample_cloud(gt, kg, gc, indices)
    output = dict(
        schema="fvtr-paper-geometry-v1",
        scale_policy="one_median_gt_over_prediction_depth_ratio_per_window",
        prediction_to_metric_scale=scale,
        gauge="independent_first_camera_identity_no_ICP",
        valid_pixels=len(valid_indices),
        depth_absrel=absrel_sum / len(valid_indices),
        depth_delta1=delta_sum / len(valid_indices),
        depth_edge_absrel=edge_sum / edge_count if edge_count else None,
        depth_edge_pixels=edge_count,
        depth_log_gradient_mae=gradient_sum / gradient_count
        if gradient_count
        else None,
        camera_center_l2_m=float(
            np.linalg.norm(pc[:, :3, 3] - gc[:, :3, 3], axis=-1).mean()
        ),
        corresponding_point_l1_m=float(np.abs(pp - gp).mean()),
        corresponding_point_l2_m=float(np.linalg.norm(pp - gp, axis=-1).mean()),
        cloud_reference="sampled_valid_rendered_depth_union_not_official_full_mesh",
        cloud_sampling="evenly_spaced_valid_pixel_ordinals_shared_across_prediction_and_GT",
        **pose_metrics(pc, gc),
        **cloud_metrics(pp, gp),
    )
    return output
