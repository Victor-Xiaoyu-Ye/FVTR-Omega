"""GT-only edge-balanced supervision on valid geometry; versioned opt-in."""

import torch
from torch.nn import functional as F


CONFIG = {
    "version": 1,
    "scales": [1, 2, 4, 8],
    "log_edge_threshold": 0.05,
    "edge_depth_weight": 0.1,
    "gradient_weight": 0.2,
}


def _balanced_mean(error, valid, edge):
    """Equal edge/interior contribution per image, without halving empty strata."""
    edge = edge & valid
    interior = valid & ~edge
    masks = torch.stack((edge, interior), dim=1).to(torch.float32)
    counts = masks.sum((-2, -1))
    sums = (error[:, None] * masks).sum((-2, -1))
    present = (counts > 0).to(torch.float32)
    per_image = (sums / counts.clamp_min(1)).sum(1) / present.sum(1).clamp_min(1)
    return per_image.mean()


def detail_loss(log_error, gt, valid, config):
    if config != CONFIG:
        raise ValueError("Unsupported detail loss configuration")
    error = log_error.flatten(0, 1)
    mask = valid.flatten(0, 1)
    target = gt.clamp_min(1e-6).log().flatten(0, 1)
    # Invalid depth and padding must never manufacture a depth boundary.
    boundary = torch.zeros_like(mask)
    threshold = config["log_edge_threshold"]
    dx = (target[..., 1:] - target[..., :-1]).abs() >= threshold
    dx = dx & mask[..., 1:] & mask[..., :-1]
    dy = (target[:, 1:, :] - target[:, :-1, :]).abs() >= threshold
    dy = dy & mask[:, 1:, :] & mask[:, :-1, :]
    boundary[..., 1:] |= dx
    boundary[..., :-1] |= dx
    boundary[:, 1:, :] |= dy
    boundary[:, :-1, :] |= dy
    edge_depth = _balanced_mean(error.abs(), mask, boundary)
    gradient = error.sum() * 0
    for scale in config["scales"]:
        if min(error.shape[-2:]) < scale * 2:
            raise ValueError("Image too small for detail supervision scales")
        if scale == 1:
            e, t, m = error, target, mask
        else:
            e = F.avg_pool2d(error[:, None], scale, scale)[:, 0]
            t = F.avg_pool2d(target[:, None], scale, scale)[:, 0]
            m = F.avg_pool2d(mask[:, None].float(), scale, scale)[:, 0] == 1
        for axis in (-1, -2):
            pair = m.narrow(axis, 0, m.shape[axis] - 1) & m.narrow(
                axis, 1, m.shape[axis] - 1
            )
            edge = t.diff(dim=axis).abs() >= threshold
            gradient = gradient + _balanced_mean(e.diff(dim=axis).abs(), pair, edge)
    gradient = gradient / (2 * len(config["scales"]))
    loss = (
        config["edge_depth_weight"] * edge_depth + config["gradient_weight"] * gradient
    )
    return loss, dict(
        detail_edge_log_l1=edge_depth.detach(),
        detail_balanced_gradient=gradient.detach(),
        detail_weighted_loss=loss.detach(),
        detail_edge_fraction=boundary.float().sum() / mask.float().sum().clamp_min(1),
    )
