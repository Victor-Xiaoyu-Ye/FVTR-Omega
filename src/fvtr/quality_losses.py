"""GT-only surface orientation and pre-detail depth supervision."""

import torch
from torch.nn import functional as F
from .geometry import unproject, count_valid

CONFIG = {
    "version": 1,
    "normal_weight": 0.05,
    "coarse_weight": 0.2,
    "normal_log_jump": 0.05,
}
METRICS = (
    "surface_normal_loss",
    "surface_normal_valid_fraction",
    "coarse_depth_log_l1",
    "coarse_depth_absrel",
    "quality_aux_loss",
)


def surface_normal_loss(pred, gt, valid, intrinsics, jump):
    # The target neighborhood alone defines eligibility. Invalid values never
    # participate in tangents, including when their coordinates are NaN.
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
            points[..., :-1, 1:, :] - center, points[..., 1:, :-1, :] - center, dim=-1
        )

    gn, pn = normals(g), normals(p)
    # Exclude degenerate target triangles after the common scene normalization.
    # Native-resolution tangents are small; do not apply a coarse-grid epsilon.
    mask = mask & (gn.square().sum(-1) > 1e-24)
    cosine = (
        (F.normalize(pn, dim=-1, eps=1e-12) * F.normalize(gn, dim=-1, eps=1e-12))
        .sum(-1)
        .clamp(-1, 1)
    )
    counts = count_valid(mask, dim=(1, 2, 3)).clamp_min(1)
    loss = ((1 - cosine).masked_fill(~mask, 0).sum((1, 2, 3)) / counts).mean()
    return loss, mask.float().mean()


def quality_loss(prediction, target, config):
    if config != CONFIG:
        raise ValueError("Unsupported quality loss policy")
    coarse = prediction.get("quality_coarse_depth")
    gt, valid = target["depth"], target["valid"]
    if coarse is None or coarse.shape != gt.shape or not torch.isfinite(coarse).all():
        raise ValueError(
            "Quality supervision requires finite full-resolution coarse depth"
        )
    count = count_valid(valid, (1, 2, 3)).clamp_min(1)
    error = coarse.clamp_min(1e-6).log() - gt.clamp_min(1e-6).log()
    coarse_loss = (error.abs().masked_fill(~valid, 0).sum((1, 2, 3)) / count).mean()
    normal, fraction = surface_normal_loss(
        prediction["depth"], gt, valid, target["intrinsics"], config["normal_log_jump"]
    )
    total = config["coarse_weight"] * coarse_loss + config["normal_weight"] * normal
    with torch.no_grad():
        rel = ((coarse - gt).abs() / gt.clamp_min(1e-6)).masked_fill(~valid, 0)
        absrel = (rel.sum((1, 2, 3)) / count).mean()
    return total, dict(
        zip(
            METRICS,
            (
                normal.detach(),
                fraction.detach(),
                coarse_loss.detach(),
                absrel,
                total.detach(),
            ),
        )
    )
