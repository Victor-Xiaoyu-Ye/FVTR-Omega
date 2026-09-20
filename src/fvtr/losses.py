"""Explicit pilot supervision; all DL3DV depth metrics refer to pseudo geometry."""

import torch
from torch.nn import functional as F
from .geometry import count_valid, normalize_targets
from .models import vendor  # noqa: F401 - registers pinned Omega import path
from vggt_omega.utils.pose_enc import extri_intri_to_pose_encoding


def reconstruction_loss(prediction, batch, weights=None, *, pose_metrics=False):
    weights = weights or {"depth": 1.0, "camera": 1.0, "gradient": 0.1}
    target = normalize_targets(batch)
    valid = target["valid"]
    gt = target["depth"]
    pred = prediction["depth"].float()
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Nonfinite prediction")
    count = count_valid(valid, dim=(1, 2, 3)).clamp_min(1)
    log_error = pred.clamp_min(1e-6).log() - gt.clamp_min(1e-6).log()
    depth = ((log_error.abs() * valid).sum(dim=(1, 2, 3)) / count).mean()
    gradient = depth * 0
    for axis in (-1, -2):
        d = log_error.diff(dim=axis)
        a = valid.narrow(axis, 0, valid.shape[axis] - 1)
        b = valid.narrow(axis, 1, valid.shape[axis] - 1)
        mask = a & b
        gradient += (d.abs() * mask).sum() / count_valid(mask).clamp_min(1)
    gt_pose = extri_intri_to_pose_encoding(
        target["extrinsics"], target["intrinsics"], gt.shape[-2:]
    )
    pp = prediction["pose_enc"].float()
    qt = F.normalize(gt_pose[..., 3:7], dim=-1)
    qp = F.normalize(pp[..., 3:7], dim=-1)
    rotation = torch.minimum((qp - qt).abs().mean(-1), (qp + qt).abs().mean(-1)).mean()
    translation = (pp[..., :3] - gt_pose[..., :3]).abs().mean()
    fov = (pp[..., 7:] - gt_pose[..., 7:]).abs().mean()
    camera = rotation + translation + fov
    loss = (
        weights["depth"] * depth
        + weights["camera"] * camera
        + weights.get("gradient", 0) * gradient
    )
    with torch.no_grad():
        rel = (pred - gt).abs() / gt.clamp_min(1e-6)
        ratio = torch.maximum(pred / gt.clamp_min(1e-6), gt / pred.clamp_min(1e-6))
        metrics = dict(
            loss=loss.detach(),
            depth_log_l1=depth.detach(),
            camera_loss=camera.detach(),
            depth_absrel=((rel * valid).sum((1, 2, 3)) / count).mean(),
            depth_delta1=(
                count_valid((ratio < 1.25) & valid, (1, 2, 3)) / count
            ).mean(),
            valid_fraction=valid.float().mean(),
            camera_translation_l1=translation.detach(),
            camera_rotation_deg=(
                2 * torch.acos((qp * qt).sum(-1).abs().clamp(0, 1)) * 180 / torch.pi
            ).mean(),
        )
    if pose_metrics:
        from .pose_metrics import pose_diagnostics

        metrics.update(pose_diagnostics(pp, gt_pose))
    return loss, metrics, target
