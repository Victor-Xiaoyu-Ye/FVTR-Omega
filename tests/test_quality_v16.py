"""Native detail restoration, supervision, trainability and strict stage handoffs."""

import copy
from pathlib import Path

import pytest
import torch
from torch import nn
import yaml

import test_full_initialization as source_fixture
from fvtr.models import vendor
from fvtr.models.backend import TokenAggregator
from fvtr.models.depth_skip import DepthSkip
from fvtr.models.depth_upsampler import build_depth_upsampler
from fvtr.models.detail_recovery import CONFIG, DetailRecovery
from fvtr.models.full_initialization import initialize_full_model
from fvtr.models.hybrid import FastViTHDOmega
from fvtr.models.trainability import configure_joint
from fvtr.quality_losses import CONFIG as LOSS, quality_loss, surface_normal_loss
from fvtr.training.optimizer import build_optimizer
from fvtr.training.quality import configure_quality_training, quality_contract
from fvtr.training.quality_diagnostics import detail_contribution
from vggt_omega.models.heads import CameraHead, DenseHead

ROOT = Path(__file__).resolve().parents[1]


def config(phase):
    return yaml.safe_load(
        (ROOT / f"configs/scannetpp_quality_v16_{phase}.yaml").read_text()
    )


def test_real_decoder_identity_spatial_gradient_and_checkpointed_chunks():
    torch.manual_seed(17)
    head = DenseHead(dim_in=16, features=256, out_channels=[8] * 4)
    up = build_depth_upsampler({"type": "pixelshuffle", "scale": 4})
    detail = DetailRecovery(CONFIG)
    skip = DepthSkip(config("joint4")["model"]["depth_skip"])
    for block in skip.stages.values():
        nn.init.normal_(block[-1].weight, std=0.001)
    nn.init.normal_(head.proj_conf.weight, std=0.01)
    b, v = 2, 2
    features = [
        torch.randn(b, v, 19, 16) if i in (4, 11, 17, 23) else None for i in range(24)
    ]
    maps = {
        "s1": torch.randn(b, v, 192, 8, 16, requires_grad=True),
        "s2": torch.randn(b, v, 384, 4, 8, requires_grad=True),
        "s3": torch.randn(b, v, 768, 2, 4, requires_grad=True),
    }
    images = torch.zeros(b, v, 3, 64, 128)
    kwargs = dict(
        grid_hw=(1, 2),
        depth_feature_upsampler=up,
        depth_feature_refiner=skip,
        encoder_features=maps,
    )
    with torch.no_grad():
        base = head(features, images, 17, **kwargs)
        initial = head(
            features, images, 17, detail_recovery=detail, quality_outputs=True, **kwargs
        )
        torch.testing.assert_close(initial[:2], base, atol=0, rtol=0)
        torch.testing.assert_close(initial[2], base[0], atol=0, rtol=0)
        assert initial[0].shape == (b, v, 64, 128, 1)
        nn.init.normal_(detail.output.weight, std=0.01)
        detail_output = head(features, images, 17, detail_recovery=detail, **kwargs)
        assert len(detail_output) == 2  # No auxiliary coarse projection during timing.
        assert not torch.equal(detail_output[0], base[0])
        torch.testing.assert_close(detail_output[1], base[1], atol=0, rtol=0)
        shuffled = dict(maps, s1=maps["s1"].flip(-1))
        changed = head(
            features,
            images,
            17,
            detail_recovery=detail,
            **dict(kwargs, encoder_features=shuffled),
        )
        assert not torch.equal(detail_output[0], changed[0])
    results, gradients = [], []
    for chunk, checkpoint in ((None, False), (1, False), (1, True)):
        result = head(
            features,
            images,
            17,
            detail_recovery=detail,
            quality_outputs=True,
            frames_chunk_size=chunk,
            checkpoint_frames=checkpoint,
            **kwargs,
        )
        grads = torch.autograd.grad(
            result[0].log().square().mean() + result[2].log().square().mean(),
            [*maps.values(), *detail.parameters()],
        )
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
        results.append(tuple(x.detach() for x in result))
        gradients.append(grads)
    for result, grads in zip(results[1:], gradients[1:]):
        torch.testing.assert_close(result, results[0], atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(grads, gradients[0], atol=3e-6, rtol=5e-4)


def test_normals_mask_holes_and_depth_jumps_and_correct_tilt():
    h, w = 16, 24
    gt = torch.ones(1, 2, h, w)
    k = torch.tensor([[24.0, 0, 12], [0, 24.0, 8], [0, 0, 1]]).expand(1, 2, 3, 3)
    valid = torch.ones_like(gt, dtype=torch.bool)
    valid[..., :3] = False
    gt[..., :3] = float("nan")
    pred = torch.nan_to_num(gt).clone().requires_grad_()
    loss, fraction = surface_normal_loss(pred, gt, valid, k, 0.05)
    assert loss.abs() < 1e-6 and 0 < fraction < 1
    loss.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[..., :3].count_nonzero() == 0
    gt = torch.nan_to_num(gt, nan=1.0)
    gt[..., w // 2 :] = 2.0
    prediction = (gt * (1 + torch.arange(w) * 0.015)).requires_grad_()
    loss, _ = surface_normal_loss(prediction, gt, valid, k, 0.05)
    assert loss > 0.01
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    improved, _ = surface_normal_loss(
        prediction.detach() - 0.1 * prediction.grad, gt, valid, k, 0.05
    )
    assert improved < loss
    assert surface_normal_loss(gt, gt, valid, k, 0.05)[0].abs() < 1e-6
    # Shared scale has no normal-orientation penalty, including a native-like tiny scale.
    assert (
        surface_normal_loss(
            gt * 0.01,
            gt * 0.01,
            valid,
            k * torch.tensor([[100, 1, 1], [1, 100, 1], [1, 1, 1]]),
            0.05,
        )[0].abs()
        < 1e-6
    )
    assert surface_normal_loss(prediction, gt, torch.zeros_like(valid), k, 0.05)[0] == 0
    coarse = (gt * 1.2).requires_grad_()
    value, metrics = quality_loss(
        dict(depth=gt, quality_coarse_depth=coarse),
        dict(depth=gt, valid=valid, intrinsics=k),
        LOSS,
    )
    assert metrics["coarse_depth_absrel"].item() == pytest.approx(0.2, abs=1e-6)
    value.backward()
    assert (
        coarse.grad[..., :3].count_nonzero() == 0
        and coarse.grad[..., 3:].abs().sum() > 0
    )


def test_meta_actual_model_parameter_groups_and_frozen_to_joint_policy():
    cfg = config("warm4")
    apple = vendor.apple_module()
    with torch.device("meta"):
        model = FastViTHDOmega.__new__(FastViTHDOmega)
        nn.Module.__init__(model)
        model.encoder = nn.Module()
        model.encoder.body = apple.fastvithd()
        model.encoder.body.conv_exp = model.encoder.body.head = nn.Identity()
        model.adapter = nn.Sequential(
            nn.LayerNorm(1536), nn.Linear(1536, 1024), nn.LayerNorm(1024)
        )
        model.backend = nn.Module()
        model.backend.aggregator = TokenAggregator()
        model.backend.camera_head = CameraHead(dim_in=2048)
        model.backend.dense_head = DenseHead()
        model.backend.depth_upsampler = build_depth_upsampler(
            cfg["model"]["depth_upsampler"]
        )
        model.backend.depth_skip = DepthSkip(cfg["model"]["depth_skip"])
        model.backend.detail_recovery = DetailRecovery(CONFIG)
    model.freeze_encoder = model.freeze_backend = False
    model.partial_unfreeze = None
    model.joint_finetune = cfg["model"]["joint_finetune"]
    configure_joint(model, model.joint_finetune)
    for phase in ("warm4", "joint4", "joint8"):
        cfg = config(phase)
        configure_quality_training(model, cfg["train"])
        optimizer, report = build_optimizer(model, cfg["train"])
        assert report["trainable_parameters"] == (
            11012240 if phase == "warm4" else 966219321
        )
        assert not model.backend.dense_head.proj_conf.weight.requires_grad
        assert model.encoder.training == (phase != "warm4")
        assert all(
            not m.training
            for m in model.encoder.modules()
            if isinstance(m, nn.BatchNorm2d)
        )
        contract = {"schema": "fvtr-training-v10", "evaluation": {}}
        assert (
            quality_contract(cfg, contract)
            and contract["schema"] == "fvtr-training-v12"
        )
        wrong = copy.deepcopy(cfg)
        wrong["train"]["loss_weights"]["quality"]["normal_weight"] = 1.0
        with pytest.raises(ValueError, match="contract"):
            quality_contract(wrong, {"schema": "fvtr-training-v10", "evaluation": {}})
        del optimizer
    assert (
        config("warm4")["model"]
        == config("joint4")["model"]
        == config("joint8")["model"]
    )
    from fvtr.models.hr_memory import HighResMemory
    from fvtr.models.scene_tokens import SceneTokens

    cfg = yaml.safe_load((ROOT / "configs/scannetpp_main16_v17.yaml").read_text())
    with torch.device("meta"):
        model.backend.hr_memory = HighResMemory(cfg["model"]["high_res_memory"])
        model.backend.scene_tokens = SceneTokens(cfg["model"]["scene_tokens"])
    configure_quality_training(model, cfg["train"])
    optimizer, report = build_optimizer(model, cfg["train"])
    assert report["trainable_parameters"] == 967037369
    assert len(optimizer.param_groups) == 10
    assert not model.backend.dense_head.proj_conf.weight.requires_grad
    assert all(p.requires_grad for p in model.backend.hr_memory.parameters())
    assert all(p.requires_grad for p in model.backend.scene_tokens.parameters())


def test_strict_v14_extension_then_complete_quality_stage_inheritance():
    fixture = source_fixture.FullInitializationTest()
    fixture.setUp()
    try:
        parent = source_fixture.full_model()
        parent.backend.depth_skip = DepthSkip(config("joint4")["model"]["depth_skip"])
        fixture.config["depth_skip"] = config("joint4")["model"]["depth_skip"]
        path, _ = fixture.prepare(model=parent)
        current = copy.deepcopy(parent)
        current.backend.detail_recovery = DetailRecovery(CONFIG)
        requested = dict(fixture.config, detail_recovery=CONFIG)
        before = copy.deepcopy(parent.state_dict())
        report = initialize_full_model(current, path, requested, fixture.hashes)
        assert report["verified_source"]["new_initialized_tensors"]
        for name, value in before.items():
            torch.testing.assert_close(
                current.state_dict()[name], value, atol=0, rtol=0
            )
        with torch.no_grad():
            current.backend.detail_recovery.output.weight.fill_(0.123)
        fixture.config = requested
        path, _ = fixture.prepare(model=current)
        fresh = copy.deepcopy(current)
        fresh.backend.detail_recovery.output.weight.data.zero_()
        report = initialize_full_model(fresh, path, requested, fixture.hashes)
        assert "new_initialized_tensors" not in report["verified_source"]
        torch.testing.assert_close(
            current.state_dict(), fresh.state_dict(), atol=0, rtol=0
        )
        path, _ = fixture.prepare(
            model=current,
            mutate=lambda s: s["model"].pop("backend.detail_recovery.s1.bias"),
        )
        with pytest.raises(ValueError, match="Source tensor keys differ"):
            initialize_full_model(fresh, path, requested, fixture.hashes)
    finally:
        fixture.doCleanups()


def test_preview_diagnostic_distinguishes_global_correction_and_spatial_change():
    depth = torch.ones(1, 2, 16, 24)
    target = dict(depth=depth, valid=torch.ones_like(depth, dtype=torch.bool))
    coarse = depth.clone()
    off, stats = detail_contribution(
        dict(depth=depth * 1.1, quality_coarse_depth=coarse),
        target,
        {"log_edge_threshold": 0.05},
    )
    assert stats["per_view_spatial_log_rms"][0][0] < 1e-6
    assert stats["per_view_log_rms"][0][0] > 0.09
    depth[..., 12:] *= 2
    _, stats = detail_contribution(
        dict(depth=depth, quality_coarse_depth=coarse),
        target,
        {"log_edge_threshold": 0.05},
    )
    assert stats["per_view_spatial_log_rms"][0][0] > 0.3
    assert torch.equal(off["depth"], coarse)


def test_official_encoder_exports_native_eighth_grid_only_when_requested():
    from fvtr.models.encoders.fastvithd import FastViTHDEncoder

    encoder = FastViTHDEncoder.__new__(FastViTHDEncoder)
    nn.Module.__init__(encoder)
    encoder.body = vendor.apple_module().fastvithd()
    encoder.body.conv_exp = encoder.body.head = nn.Identity()
    encoder.eval()
    image = torch.rand(1, 2, 3, 64, 128)
    with torch.no_grad():
        old = encoder(image)
        encoder.return_s1 = True
        new = encoder(image)
    assert "s1" not in old["features"]
    assert new["features"]["s1"].shape == (2, 192, 8, 16)
    assert new["features"]["s2"].shape == (2, 384, 4, 8)
    torch.testing.assert_close(old["tokens"], new["tokens"], rtol=0, atol=0)
