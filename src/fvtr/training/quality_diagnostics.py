"""Preview-only pre-detail comparison using the existing auxiliary decode."""

import torch

from .depth_detail import detail_sums, detail_values


@torch.no_grad()
def detail_contribution(prediction, target, policy):
    coarse = dict(prediction, depth=prediction["quality_coarse_depth"])
    valid = target["valid"]
    delta = (
        prediction["depth"].clamp_min(1e-6).log()
        - coarse["depth"].clamp_min(1e-6).log()
    ).masked_fill(~valid, 0)
    count = valid.to(torch.int32).sum((-2, -1)).clamp_min(1)
    mean = delta.sum((-2, -1)) / count
    rms = (delta.square().sum((-2, -1)) / count).sqrt()
    spatial = (
        (delta - mean[..., None, None]).square().masked_fill(~valid, 0).sum((-2, -1))
        / count
    ).sqrt()
    report = dict(
        protocol="pre_detail_log_depth_residual_v1",
        coarse_metrics=detail_values(detail_sums(coarse, target, policy)),
        per_view_log_mean=mean.cpu().tolist(),
        per_view_log_rms=rms.cpu().tolist(),
        per_view_spatial_log_rms=spatial.cpu().tolist(),
        interpretation="Immediate branch-off prediction with identical coarse path/cameras, not a separately trained ablation or a feature-shuffle dependence test.",
    )
    if not all(torch.isfinite(x).all() for x in (mean, rms, spatial)):
        raise ValueError("Nonfinite detail contribution diagnostics")
    return coarse, report
