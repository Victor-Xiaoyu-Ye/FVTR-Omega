"""Bounded skip-off diagnostics; excluded from training and timed inference."""

import torch

from fvtr.losses import reconstruction_loss
from fvtr.models.depth_skip import skip_placement
from .depth_detail import detail_sums, detail_values

POLICY = {"version": 1, "preview_only": True}


def refinement_policy(config):
    value = config.get("evaluation", {}).get("refinement_diagnostics")
    if value is not None and value != POLICY:
        raise ValueError("Unsupported refinement_diagnostics policy")
    if value is not None and not config["model"].get("depth_skip"):
        raise ValueError("Refinement diagnostics require depth_skip")
    return value


def recovery_contract(config, contract):
    """Explicit opt-in pins science, observations and exact-resume semantics."""
    requested = config["train"].get("recovery_experiment")
    skip = config["model"].get("depth_skip", {})
    evaluation = config.get("evaluation", {})
    diagnostics = refinement_policy(config)
    if requested is None:
        if (
            skip.get("version") == 2
            or diagnostics
            or evaluation.get("consolidate_windows")
        ):
            raise ValueError("Recovery options require recovery_experiment=1")
        return
    if (
        requested != 1
        or contract["schema"] != "fvtr-training-v10"
        or skip.get("version") != 2
        or diagnostics != POLICY
        or evaluation.get("consolidate_windows") is not True
        or not evaluation.get("preview_sample_indices")
        or "detail" in config["train"]["loss_weights"]
    ):
        raise ValueError(
            "Recovery experiment requires pinned v10 data, v2 skip and diagnostics"
        )
    skip_placement(skip)
    contract["schema"] = "fvtr-training-v11"
    contract["recovery_experiment_version"] = 1
    contract["evaluation"].update(
        refinement_diagnostics=dict(POLICY), consolidate_windows=True
    )


def consolidate_rows(shards, expected_count):
    rows = sorted(
        (row for shard in shards for row in shard), key=lambda r: r["sample_index"]
    )
    if [row["sample_index"] for row in rows] != list(range(expected_count)):
        raise ValueError("Consolidated evaluation windows are missing or duplicated")
    return rows


@torch.no_grad()
def diagnose(prediction, batch, target, config, detail):
    branch = prediction["refinement"]
    off = {k: v for k, v in prediction.items() if k != "refinement"}
    off["depth"] = branch["depth_skip_off"]
    _, metrics, _ = reconstruction_loss(
        off,
        batch,
        config["train"]["loss_weights"],
        pose_metrics=config["train"].get("pose_metrics", False),
    )
    if any(not bool(torch.isfinite(v).all()) for v in metrics.values()) or any(
        not bool(torch.isfinite(v).all())
        for k, v in branch.items()
        if k != "depth_skip_off"
    ):
        raise ValueError("Nonfinite refinement counterfactual diagnostics")
    valid = target["valid"]
    delta = (
        prediction["depth"].float().clamp_min(1e-6).log()
        - off["depth"].float().clamp_min(1e-6).log()
    ).abs()
    edges = torch.zeros_like(valid)
    gt = target["depth"].float().clamp_min(1e-6).log()
    for axis in (-1, -2):
        size = gt.shape[axis] - 1
        pair = valid.narrow(axis, 0, size) & valid.narrow(axis, 1, size)
        boundary = pair & (gt.diff(dim=axis).abs() >= detail["log_edge_threshold"])
        edges.narrow(axis, 0, size).logical_or_(boundary)
        edges.narrow(axis, 1, size).logical_or_(boundary)

    def masked_mean(mask):
        count = int(mask.to(torch.int32).sum())
        return float(delta.masked_fill(~mask, 0).sum()) / count if count else None

    report = dict(
        protocol=dict(POLICY),
        skip_off_metrics={
            **{k: float(v) for k, v in metrics.items()},
            **detail_values(detail_sums(off, target, detail)),
        },
        valid_depth_log_change=masked_mean(valid),
        edge_depth_log_change=masked_mean(edges),
        branch_per_view={
            k: v.float().cpu().tolist()
            for k, v in branch.items()
            if k != "depth_skip_off"
        },
    )
    return off, report
