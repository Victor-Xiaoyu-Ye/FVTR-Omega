"""Sixteen distinct synthetic frames: geometry invariants, not NPU/SP evidence."""

import copy

import pytest
import torch

from fvtr.detail_losses import CONFIG as DETAIL
from fvtr.geometry import normalize_targets
from fvtr.losses import reconstruction_loss
from fvtr.models.hybrid import FastViTHDOmega
from fvtr.quality_losses import CONFIG as QUALITY
from vggt_omega.utils.pose_enc import extri_intri_to_pose_encoding


def fixture():
    views, height, width = 16, 32, 48
    yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    depth = torch.stack(
        [2 + i * 0.013 + xx * 0.001 + yy * 0.002 for i in range(views)]
    )[None]
    valid = torch.ones_like(depth, dtype=torch.bool)
    valid[..., :2, :] = False
    valid[..., -2:, :] = False
    valid[..., :, :2] = False
    valid[..., :, -2:] = False
    # Deliberately unequal valid support. A mean of per-frame scales is wrong.
    valid[:, 7:, 3:22, 4:33] = False
    depth = depth.masked_fill(~valid, 0)
    cameras = torch.eye(4)[None, None].repeat(1, views, 1, 1)
    cameras[0, :, 0, 3] = torch.arange(views) * 0.037
    cameras[0, :, 1, 3] = torch.arange(views) * -0.011
    k = torch.tensor([[40.0, 0.0, 24.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]])[
        None, None
    ].repeat(1, views, 1, 1)
    return dict(
        depth=depth,
        valid=valid,
        camera_to_world=cameras,
        intrinsics=k,
        scene_id=["fixture16"],
        frame_ids=[[f"original_{i:04d}"] for i in range(views)],
    )


def prediction_for(batch):
    target = normalize_targets(batch)
    depth = (target["depth"] * 1.03).clamp_min(1e-5).requires_grad_()
    coarse = (target["depth"] * 1.02).clamp_min(1e-5).requires_grad_()
    return dict(
        depth=depth,
        quality_coarse_depth=coarse,
        pose_enc=extri_intri_to_pose_encoding(
            target["extrinsics"], target["intrinsics"], depth.shape[-2:]
        ),
        extrinsics=target["extrinsics"],
        intrinsics=target["intrinsics"],
        confidence=torch.zeros_like(depth),
    )


def test_sixteen_frame_scale_uses_all_valid_pixels_and_first_reference():
    batch = fixture()
    target = normalize_targets(batch)
    assert len({x[0] for x in batch["frame_ids"]}) == 16
    assert torch.unique(batch["camera_to_world"][0, :, 0, 3]).numel() == 16
    torch.testing.assert_close(target["extrinsics"][:, 0], torch.eye(4)[None, :3])
    distances = target["points"].norm(dim=-1)
    torch.testing.assert_close(distances[batch["valid"]].mean(), torch.tensor(1.0))
    # Permuting non-reference frames cannot change global normalization.
    order = torch.tensor([0, *range(15, 0, -1)])
    shuffled = {
        k: value[:, order] if isinstance(value, torch.Tensor) else value
        for k, value in batch.items()
    }
    other = normalize_targets(shuffled)
    torch.testing.assert_close(other["scale"], target["scale"], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        other["points"], target["points"][:, order], rtol=1e-6, atol=1e-7
    )


def test_sixteen_frame_full_supervision_ignores_confidence_and_invalid_pixels():
    batch = fixture()
    weights = dict(
        depth=1,
        camera=1,
        gradient=0.1,
        point=0.5,
        detail=copy.deepcopy(DETAIL),
        quality=copy.deepcopy(QUALITY),
    )
    prediction = prediction_for(batch)
    loss, metrics, target = reconstruction_loss(
        prediction, batch, weights, pose_metrics=True
    )
    harder = dict(prediction, confidence=torch.full_like(prediction["depth"], 1000.0))
    same, other_metrics, _ = reconstruction_loss(
        harder, batch, weights, pose_metrics=True
    )
    torch.testing.assert_close(same, loss, rtol=0, atol=0)
    assert set(metrics) == set(other_metrics)
    for key in metrics:
        assert torch.isfinite(metrics[key]), key
        torch.testing.assert_close(other_metrics[key], metrics[key], rtol=0, atol=0)
    loss.backward()
    for key in ("depth", "quality_coarse_depth"):
        grad = prediction[key].grad
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad[~target["valid"]]) == 0
        assert torch.count_nonzero(grad[target["valid"]]) > 0
    assert "camera_reference_rotation_deg" in metrics
    assert "camera_nonreference_rotation_deg" in metrics
    assert "scene_point_l1" in metrics and "surface_normal_loss" in metrics
    assert "coarse_depth_absrel" in metrics


@pytest.mark.parametrize("size", [0, 3, 16, True])
def test_invalid_sp_is_rejected_before_loading_weights(size):
    with pytest.raises(ValueError, match="scene_parallel_size"):
        FastViTHDOmega(dict(scene_parallel_size=size))
