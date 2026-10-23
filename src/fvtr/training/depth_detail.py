"""Masked pseudo-depth detail diagnostics; never treat mask borders as edges."""

import math

import torch


def detail_policy(config):
    if config is None:
        return None
    if not isinstance(config, dict) or set(config) != {"log_edge_threshold"}:
        raise ValueError("detail_metrics requires log_edge_threshold")
    threshold = config["log_edge_threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (float, int))
        or not math.isfinite(threshold)
        or threshold <= 0
    ):
        raise ValueError("log_edge_threshold must be finite and positive")
    return dict(
        version=1,
        log_edge_threshold=float(threshold),
        mask_policy="both_valid_adjacent_endpoints",
    )


@torch.no_grad()
def detail_sums(prediction, target, policy):
    """Return error sum/pair count and edge AbsRel sum/pixel count."""
    pred, gt, valid = (
        prediction["depth"].float(),
        target["depth"].float(),
        target["valid"],
    )
    lp, lg = pred.clamp_min(1e-6).log(), gt.clamp_min(1e-6).log()
    numerator = pred.new_zeros(())
    count = torch.zeros((), dtype=torch.int64, device=pred.device)
    edges = torch.zeros_like(valid)
    for axis in (-1, -2):
        size = valid.shape[axis] - 1
        mask = valid.narrow(axis, 0, size) & valid.narrow(axis, 1, size)
        gradient = lg.diff(dim=axis)
        error = (lp.diff(dim=axis) - gradient).abs()
        numerator += error.masked_fill(~mask, 0).sum()
        count += mask.to(torch.int32).sum()
        boundary = mask & (gradient.abs() >= policy["log_edge_threshold"])
        edges.narrow(axis, 0, size).logical_or_(boundary)
        edges.narrow(axis, 1, size).logical_or_(boundary)
    relative = (pred - gt).abs() / gt.clamp_min(1e-6)
    return (
        numerator,
        count,
        relative.masked_fill(~edges, 0).sum(),
        edges.to(torch.int32).sum(),
    )


def detail_values(sums):
    gradient, pairs, edge, pixels = map(float, sums)
    return dict(
        depth_log_gradient_mae=gradient / pairs if pairs else None,
        depth_valid_neighbor_pairs=int(pairs),
        depth_edge_absrel=edge / pixels if pixels else None,
        depth_edge_pixels=int(pixels),
    )
