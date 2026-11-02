"""Detail attribution, masks, strict weight migration and view layout checks."""

from pathlib import Path

import pytest
import torch
from torch import nn
import yaml

from fvtr.detail_losses import CONFIG as LOSS, detail_loss
from fvtr.models.depth_skip import CONFIG as SKIP, DepthSkip
from fvtr.models.full_initialization import initialize_full_model, full_model_metadata
from fvtr.io.inference_checkpoint import load_inference_weights
from fvtr.models.backend import TokenAggregator
from fvtr.models.vendor import apple_module
from fvtr.models.trainability import configure_joint
from fvtr.training.optimizer import build_optimizer
from vggt_omega.models.heads import DenseHead, CameraHead
import test_full_initialization as init_fixture


def test_gt_edges_not_mask_boundaries_and_exact_prediction_zero():
    gt = torch.ones(1, 2, 32, 48)
    valid = torch.ones_like(gt, dtype=torch.bool)
    valid[..., :8] = False
    gt[..., :8] = 0
    error = torch.zeros_like(gt, requires_grad=True)
    value, stats = detail_loss(error, gt, valid, LOSS)
    assert value == 0 and stats["detail_edge_fraction"] == 0
    value.backward()
    assert torch.isfinite(error.grad).all()
    # Arbitrary errors inside invalid regions cannot influence any scale.
    bad = error.detach().clone()
    bad[..., :8] = 1000
    assert detail_loss(bad, gt, valid, LOSS)[0] == 0
    assert detail_loss(bad, gt, torch.zeros_like(valid), LOSS)[0] == 0


def test_blurred_step_penalized_and_loss_gradient_improves_it():
    gt = torch.ones(1, 1, 32, 64)
    gt[..., 32:] = 2
    pred = torch.nn.functional.avg_pool2d(gt.flatten(0, 1)[:, None], 9, 1, 4)[:, 0][
        None
    ]
    error = (pred.clamp_min(1e-6).log() - gt.log()).detach().requires_grad_()
    mask = torch.ones_like(gt, dtype=torch.bool)
    value, stats = detail_loss(error, gt, mask, LOSS)
    assert value > 0 and stats["detail_balanced_gradient"] > 0
    assert 0 < stats["detail_edge_fraction"] < 0.1
    value.backward()
    assert torch.isfinite(error.grad).all()
    improved = detail_loss(error.detach() - 0.1 * error.grad, gt, mask, LOSS)[0]
    assert improved < value
    with pytest.raises(ValueError):
        detail_loss(error, gt, mask, {**LOSS, "version": 2})


def test_skip_identity_then_gradient_reaches_both_stages():
    torch.manual_seed(13)
    module = DepthSkip(SKIP)
    fused = torch.randn(2, 256, 8, 12)
    inputs = {
        "s2": torch.randn(2, 384, 8, 12, requires_grad=True),
        "s3": torch.randn(2, 768, 4, 6, requires_grad=True),
    }
    torch.testing.assert_close(module(fused, inputs), fused, atol=0, rtol=0)
    optimizer = torch.optim.SGD(module.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        output = module(fused, inputs)
        output.square().mean().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in module.parameters()
        )
        optimizer.step()
    assert all(x.grad.abs().sum() > 0 for x in inputs.values())


def test_real_head_chunking_preserves_each_scene_and_view():
    torch.manual_seed(7)
    head = DenseHead(dim_in=16, features=256, out_channels=[8, 8, 8, 8])
    skip = DepthSkip(SKIP)
    # Nonzero skip outputs expose incorrect chunk/view slicing.
    for block in skip.stages.values():
        nn.init.normal_(block[-1].weight, std=0.001)
    b, v = 2, 3
    features = [
        torch.randn(b, v, 19, 16, requires_grad=True) if i in (4, 11, 17, 23) else None
        for i in range(24)
    ]
    maps = {
        "s2": torch.randn(b, v, 384, 4, 8, requires_grad=True),
        "s3": torch.randn(b, v, 768, 2, 4, requires_grad=True),
    }
    images = torch.zeros(b, v, 3, 64, 128)
    kwargs = dict(grid_hw=(1, 2), depth_feature_refiner=skip, encoder_features=maps)
    full = head(features, images, 17, frames_chunk_size=None, **kwargs)
    chunks = head(features, images, 17, frames_chunk_size=1, **kwargs)
    for a, bv in zip(full, chunks):
        torch.testing.assert_close(a, bv, rtol=2e-5, atol=2e-6)
    for out in [full[0], chunks[0]]:
        grads = torch.autograd.grad(
            out.log().mean(), list(maps.values()), retain_graph=True
        )
        if out is full[0]:
            expected = grads
        else:
            for a, bv in zip(expected, grads):
                torch.testing.assert_close(a, bv, rtol=3e-4, atol=2e-6)


def test_four_configs_share_data_budget_and_real_optimizer_layout():
    root = Path(__file__).resolve().parents[1]
    configs = [
        yaml.safe_load((root / f"configs/scannetpp_detail_v12_{a}.yaml").read_text())
        for a in ("control", "loss", "skip", "combined")
    ]
    for cfg in configs:
        assert cfg["data"] == configs[0]["data"]
        assert cfg["evaluation"] == configs[0]["evaluation"]
        assert cfg["initialization"] == configs[0]["initialization"]
        assert cfg["train"]["steps"] == 1000 and cfg["data"]["views"] == 2
    apple = apple_module()
    with torch.device("meta"):
        model = nn.Module()
        model.encoder = nn.Module()
        model.encoder.body = apple.fastvithd()
        model.encoder.body.conv_exp = nn.Identity()
        model.encoder.body.head = nn.Identity()
        model.adapter = nn.Sequential(
            nn.LayerNorm(1536), nn.Linear(1536, 1024), nn.LayerNorm(1024)
        )
        model.backend = nn.Module()
        model.backend.aggregator = TokenAggregator()
        model.backend.camera_head = CameraHead(dim_in=2048)
        model.backend.dense_head = DenseHead()
        from fvtr.models.depth_upsampler import build_depth_upsampler

        model.backend.depth_upsampler = build_depth_upsampler(
            configs[0]["model"]["depth_upsampler"]
        )
        model.backend.depth_skip = DepthSkip(SKIP)
    model.freeze_encoder = model.freeze_backend = False
    model.partial_unfreeze = None
    configure_joint(model, configs[2]["model"]["joint_finetune"])
    _, audit = build_optimizer(model, configs[2]["train"])
    assert audit["trainable_parameters"] == 964859065 + 432128


def test_only_explicit_new_skip_tensors_may_be_missing_from_source():
    fixture = init_fixture.FullInitializationTest()
    fixture.setUp()
    try:
        path, receipt = fixture.prepare()
        model = init_fixture.full_model()
        model.backend.depth_skip = DepthSkip(SKIP)
        config = {**fixture.config, "depth_skip": SKIP}
        meta, _ = full_model_metadata(path, config)
        report = initialize_full_model(
            model, path, config, {**fixture.hashes, "initialization": meta}
        )
        assert report["verified_source"]["new_initialized_tensors"]
        for name, tensor in fixture.source.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], tensor, atol=0, rtol=0)
        with pytest.raises(ValueError, match="configuration"):
            load_inference_weights(model, config, receipt, fixture.hashes)

        # Missing pretrained buffers must still fail; no blanket strict=False.
        def remove(state):
            del state["model"]["encoder.1.running_mean"]

        path, _ = fixture.prepare(mutate=remove)
        with pytest.raises(ValueError, match="only the complete"):
            initialize_full_model(model, path, config, fixture.hashes)
    finally:
        fixture.doCleanups()


def test_later_stage_preserves_already_trained_skip():
    fixture = init_fixture.FullInitializationTest()
    fixture.setUp()
    try:
        fixture.config["depth_skip"] = SKIP
        source = init_fixture.full_model()
        source.backend.depth_skip = DepthSkip(SKIP)
        with torch.no_grad():
            for p in source.backend.depth_skip.parameters():
                p.fill_(0.15)
        path, _ = fixture.prepare(model=source)
        target = init_fixture.full_model()
        target.backend.depth_skip = DepthSkip(SKIP)
        initialize_full_model(target, path, fixture.config, fixture.hashes)
        torch.testing.assert_close(
            target.state_dict(), source.state_dict(), rtol=0, atol=0
        )
    finally:
        fixture.doCleanups()


def test_branch_construction_preserves_original_training_rng(tmp_path):
    from unittest.mock import patch
    from fvtr.models.backend import GeometryBackend

    source = nn.Module()
    source.aggregator = nn.Linear(2, 2)
    source.camera_head = nn.Linear(2, 2)
    source.dense_head = nn.Linear(2, 2)
    path = tmp_path / "base.pt"
    torch.save(source.state_dict(), path)
    states = []
    with (
        patch(
            "fvtr.models.backend.TokenAggregator",
            side_effect=lambda *a: nn.Linear(2, 2),
        ),
        patch(
            "fvtr.models.backend.CameraHead", side_effect=lambda **kw: nn.Linear(2, 2)
        ),
        patch(
            "fvtr.models.backend.DenseHead", side_effect=lambda **kw: nn.Linear(2, 2)
        ),
    ):
        for cfg in (None, SKIP):
            torch.manual_seed(71)
            GeometryBackend(path, depth_skip=cfg)
            states.append(torch.random.get_rng_state())
    assert torch.equal(*states)
