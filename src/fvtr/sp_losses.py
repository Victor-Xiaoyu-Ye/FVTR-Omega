"""Exact reconstruction losses for local dense frames, global-world DDP.

Each term is a LOCAL numerator over the original GLOBAL denominator. One final
SUM-forward/SUM-backward collective produces the same scene loss on every SP
rank and the SP-fold local adjoint required by DDP's global-world average.
Do not multiply this returned loss by SP again. Dense GT/predictions stay local.
"""

import torch
from torch.nn import functional as F

from .geometry import count_valid, unproject
from .losses import reconstruction_loss, scene_points
from .parallel import gather_frames, scene_sum, sum_detached
from .sp_geometry import normalize_targets_sp

# Import losses first: it registers the pinned Omega vendor path.
from vggt_omega.utils.pose_enc import extri_intri_to_pose_encoding  # isort: skip


def _normal_contribution(pred, gt, valid, intrinsics, jump, parallel):
    # Preserve quality_losses.surface_normal_loss's GT-only eligibility exactly.
    safe_gt = torch.where(valid, gt, torch.ones_like(gt))
    safe_pred = torch.where(valid, pred, torch.ones_like(pred))
    g = unproject(safe_gt.float(), intrinsics.float())
    p = unproject(safe_pred.float(), intrinsics.float())
    mask = valid[..., :-1, :-1] & valid[..., :-1, 1:] & valid[..., 1:, :-1]
    log = safe_gt.clamp_min(1e-6).log()
    center = log[..., :-1, :-1]
    mask = mask & ((log[..., :-1, 1:] - center).abs() < jump)
    mask = mask & ((log[..., 1:, :-1] - center).abs() < jump)

    def normals(points):
        center = points[..., :-1, :-1, :]
        return torch.linalg.cross(
            points[..., :-1, 1:, :] - center,
            points[..., 1:, :-1, :] - center,
            dim=-1,
        )

    gn, pn = normals(g), normals(p)
    mask = mask & (gn.square().sum(-1) > 1e-24)
    cosine = (
        (F.normalize(pn, dim=-1, eps=1e-12) * F.normalize(gn, dim=-1, eps=1e-12))
        .sum(-1)
        .clamp(-1, 1)
    )
    counts = sum_detached(count_valid(mask, (1, 2, 3)), parallel).clamp_min(1)
    normal = ((1 - cosine).masked_fill(~mask, 0).sum((1, 2, 3)) / counts).mean()
    return normal, mask.float().mean() / parallel.size


def _quality_contribution(prediction, target, config, count, parallel):
    from .quality_losses import CONFIG

    if config != CONFIG:
        raise ValueError("Unsupported quality loss policy")
    coarse = prediction.get("quality_coarse_depth")
    gt, valid = target["depth"], target["valid"]
    if coarse is None or coarse.shape != gt.shape or not torch.isfinite(coarse).all():
        raise ValueError(
            "Quality supervision requires finite full-resolution coarse depth"
        )
    error = coarse.clamp_min(1e-6).log() - gt.clamp_min(1e-6).log()
    coarse_loss = (error.abs().masked_fill(~valid, 0).sum((1, 2, 3)) / count).mean()
    normal, fraction = _normal_contribution(
        prediction["depth"],
        gt,
        valid,
        target["intrinsics"],
        config["normal_log_jump"],
        parallel,
    )
    total = config["coarse_weight"] * coarse_loss + config["normal_weight"] * normal
    with torch.no_grad():
        rel = ((coarse - gt).abs() / gt.clamp_min(1e-6)).masked_fill(~valid, 0)
        absrel = (rel.sum((1, 2, 3)) / count).mean()
    return total, {
        "surface_normal_loss": normal.detach(),
        "surface_normal_valid_fraction": fraction,
        "coarse_depth_log_l1": coarse_loss.detach(),
        "coarse_depth_absrel": absrel,
        "quality_aux_loss": total.detach(),
    }


def reconstruction_loss_sp(
    prediction, batch, weights=None, *, pose_metrics=False, parallel
):
    """Return global scene loss/metrics and LOCAL normalized geometry.

    SP1 dispatches to the unchanged reference implementation. For SP>1 all ranks
    must call together, even ranks with no valid local pixels. Per-scene means
    (depth/point/coarse/normal), global pixel-pair means (gradient), per-image
    balanced means (detail), and edge/valid fractions have distinct denominators.
    """
    if parallel.size == 1:
        return reconstruction_loss(
            prediction, batch, weights, pose_metrics=pose_metrics
        )
    weights = weights or {"depth": 1.0, "camera": 1.0, "gradient": 0.1}
    target = normalize_targets_sp(batch, parallel)
    valid, gt, pred = target["valid"], target["depth"], prediction["depth"].float()
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Nonfinite prediction")
    count = sum_detached(count_valid(valid, (1, 2, 3)), parallel).clamp_min(1)
    log_error = pred.clamp_min(1e-6).log() - gt.clamp_min(1e-6).log()
    depth = ((log_error.abs() * valid).sum((1, 2, 3)) / count).mean()
    gradient = depth * 0
    for axis in (-1, -2):
        mask = valid.narrow(axis, 0, valid.shape[axis] - 1) & valid.narrow(
            axis, 1, valid.shape[axis] - 1
        )
        pairs = sum_detached(count_valid(mask), parallel).clamp_min(1)
        gradient = gradient + (log_error.diff(dim=axis).abs() * mask).sum() / pairs
    gt_pose = extri_intri_to_pose_encoding(
        target["extrinsics"], target["intrinsics"], gt.shape[-2:]
    )
    pp = prediction["pose_enc"].float()
    qt, qp = F.normalize(gt_pose[..., 3:7], dim=-1), F.normalize(pp[..., 3:7], dim=-1)
    # Fixed contiguous equal frame counts make local means / SP exact here.
    rotation = (
        torch.minimum((qp - qt).abs().mean(-1), (qp + qt).abs().mean(-1)).mean()
        / parallel.size
    )
    translation = (pp[..., :3] - gt_pose[..., :3]).abs().mean() / parallel.size
    fov = (pp[..., 7:] - gt_pose[..., 7:]).abs().mean() / parallel.size
    camera = rotation + translation + fov
    local_loss = (
        weights["depth"] * depth
        + weights["camera"] * camera
        + weights.get("gradient", 0) * gradient
    )
    local_metrics = {}
    if "detail" in weights:
        from .detail_losses import detail_loss

        extra, details = detail_loss(log_error, gt, valid, weights["detail"])
        local_loss = local_loss + extra / parallel.size
        for name, value in details.items():
            if name == "detail_edge_fraction":
                # This is a global pixel fraction, NOT an average of fractions.
                local_metrics[name] = value * count_valid(valid) / count.sum()
            else:
                local_metrics[name] = value / parallel.size
    if weights.get("point", 0):
        points = scene_points(pred, prediction["extrinsics"], prediction["intrinsics"])
        if not torch.isfinite(points).all():
            raise FloatingPointError("Nonfinite predicted scene points")
        error = points - target["points"]
        point_l1 = ((error.abs().mean(-1) * valid).sum((1, 2, 3)) / count).mean()
        local_loss = local_loss + weights["point"] * point_l1
        with torch.no_grad():
            point_l2 = ((error.norm(dim=-1) * valid).sum((1, 2, 3)) / count).mean()
        local_metrics.update(scene_point_l1=point_l1.detach(), scene_point_l2=point_l2)
    if "quality" in weights:
        extra, quality = _quality_contribution(
            prediction, target, weights["quality"], count, parallel
        )
        local_loss = local_loss + extra
        local_metrics.update(quality)
    with torch.no_grad():
        rel = (pred - gt).abs() / gt.clamp_min(1e-6)
        ratio = torch.maximum(pred / gt.clamp_min(1e-6), gt / pred.clamp_min(1e-6))
        local_metrics.update(
            depth_log_l1=depth.detach(),
            camera_loss=camera.detach(),
            depth_absrel=((rel * valid).sum((1, 2, 3)) / count).mean(),
            depth_delta1=(
                count_valid((ratio < 1.25) & valid, (1, 2, 3)) / count
            ).mean(),
            valid_fraction=valid.float().mean() / parallel.size,
            camera_translation_l1=translation.detach(),
            camera_rotation_deg=(
                2 * torch.acos((qp * qt).sum(-1).abs().clamp(0, 1)) * 180 / torch.pi
            ).mean()
            / parallel.size,
        )
        names = tuple(local_metrics)
        values = sum_detached(torch.stack([local_metrics[k] for k in names]), parallel)
        metrics = dict(zip(names, values.unbind()))
        if pose_metrics:
            from .pose_metrics import pose_diagnostics

            # Camera diagnostics need global frame-zero interactions, but poses
            # are compact: no full-resolution predictions or labels are gathered.
            metrics.update(
                pose_diagnostics(
                    gather_frames(pp, parallel), gather_frames(gt_pose, parallel)
                )
            )
    loss = scene_sum(local_loss, parallel)
    metrics["loss"] = loss.detach()
    return loss, metrics, target
