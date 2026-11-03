"""Guard against reference loss pitfalls without importing its implementation."""

import pytest
import torch

from fvtr.detail_losses import CONFIG, detail_loss
from fvtr.training.depth_detail import detail_policy, detail_sums


def losses(pred, target, valid):
    return detail_loss(
        pred.clamp_min(1e-6).log() - target.clamp_min(1e-6).log(),
        target,
        valid,
        CONFIG,
    )


@pytest.mark.parametrize("invalid_value", [0.0, 100.0, 10000.0])
def test_invalid_gt_and_holes_cannot_create_supervision(invalid_value):
    target = torch.full((2, 2, 32, 48), 2.0)
    pred = target.clone().requires_grad_()
    valid = torch.ones_like(target, dtype=torch.bool)
    # Unaligned holes exercise pooled blocks and neighborhoods, not just padding.
    valid[..., 5:12, 9:17] = False
    valid[..., -1] = False
    target[~valid] = invalid_value
    value, metrics = losses(pred, target, valid)
    assert value.item() == 0
    assert metrics["detail_edge_fraction"].item() == 0
    value.backward()
    assert torch.isfinite(pred.grad).all() and torch.count_nonzero(pred.grad) == 0
    sums = detail_sums(
        {"depth": pred},
        {"depth": target, "valid": valid},
        detail_policy({"log_edge_threshold": 0.05}),
    )
    assert sums[0] == 0 and sums[2] == 0 and sums[3] == 0


def test_invalid_predictions_receive_no_detail_gradient():
    target = torch.full((1, 2, 32, 48), 2.0)
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[..., 7:19, 11:25] = False
    pred = target.clone() * 1.1
    pred[~valid] = 100.0
    pred.requires_grad_()
    value, _ = losses(pred, target, valid)
    value.backward()
    assert value > 0 and torch.isfinite(pred.grad).all()
    assert torch.count_nonzero(pred.grad[valid]) > 0
    assert torch.count_nonzero(pred.grad[~valid]) == 0


def test_scalar_depth_transform_not_coupled_to_row_width():
    # A row norm would change these values as width changes, despite identical
    # per-pixel relative depth error and an unchanged geometrically flat scene.
    values = []
    for width in (32, 64, 128):
        target = torch.full((1, 2, 32, width), 2.0)
        pred = target * 1.1
        value, metrics = losses(pred, target, torch.ones_like(target, dtype=torch.bool))
        values.append(value)
        torch.testing.assert_close(
            metrics["detail_edge_log_l1"], torch.log(torch.tensor(1.1))
        )
        assert metrics["detail_balanced_gradient"] == 0
    for value in values[1:]:
        torch.testing.assert_close(value, values[0])
