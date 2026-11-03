"""Fusion-location attribution: identity, gradients, counterfactuals and contracts."""

import copy
from pathlib import Path

import pytest
import torch
from torch import nn
import yaml

from fvtr.models.depth_skip import CONFIG, DepthSkip
from fvtr.models.full_initialization import full_model_metadata, initialize_full_model
from fvtr.training.refinement import POLICY, consolidate_rows, recovery_contract
from fvtr.models import vendor  # noqa: F401 - make the pinned Omega package importable.
from vggt_omega.models.heads import DenseHead
import test_full_initialization as init_fixture

ROOT = Path(__file__).resolve().parents[1]


def config(placement):
    return {**CONFIG, "version": 2, "placement": placement}


@pytest.mark.parametrize("placement", ["late", "pyramid"])
def test_zero_identity_then_contribution_and_chunk_gradients(placement):
    torch.manual_seed(7)
    head = DenseHead(dim_in=16, features=256, out_channels=[8] * 4).eval()
    # Nonconstant confidence makes accidental rerouting observable.
    nn.init.normal_(head.proj_conf.weight, std=0.01)
    skip = DepthSkip(config(placement))
    b, v = 2, 3
    features = [
        torch.randn(b, v, 19, 16) if i in (4, 11, 17, 23) else None for i in range(24)
    ]
    maps = {
        "s2": torch.randn(b, v, 384, 4, 8, requires_grad=True),
        "s3": torch.randn(b, v, 768, 2, 4, requires_grad=True),
    }
    images = torch.zeros(b, v, 3, 64, 128)
    kwargs = dict(grid_hw=(1, 2), depth_feature_refiner=skip, encoder_features=maps)
    with torch.no_grad():
        base = head(features, images, 17, grid_hw=(1, 2))
        initial = head(features, images, 17, **kwargs)
        for a, z in zip(base, initial):
            torch.testing.assert_close(a, z, atol=0, rtol=0)
        for block in skip.stages.values():
            nn.init.normal_(block[-1].weight, std=0.01)
        full_diag, chunk_diag = {}, {}
        full = head(
            features,
            images,
            17,
            frames_chunk_size=None,
            diagnostics=full_diag,
            **kwargs,
        )
        chunks = head(
            features, images, 17, frames_chunk_size=1, diagnostics=chunk_diag, **kwargs
        )
        assert not torch.equal(base[0], full[0])
        torch.testing.assert_close(base[1], full[1], atol=0, rtol=0)
        torch.testing.assert_close(
            full_diag["depth_skip_off"], base[0][..., 0], atol=0, rtol=0
        )
        torch.testing.assert_close(full, chunks, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(full_diag, chunk_diag, atol=2e-6, rtol=2e-5)
        assert full_diag["s2_relative_rms"].shape == (b, v)
    gradients = []
    for chunk in (None, 1):
        depth, _ = head(features, images, 17, frames_chunk_size=chunk, **kwargs)
        grads = torch.autograd.grad(depth.log().mean(), list(maps.values()))
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
        gradients.append(grads)
    torch.testing.assert_close(*gradients, atol=2e-6, rtol=3e-4)
    with pytest.raises(ValueError, match="no_grad"):
        head(features, images, 17, diagnostics={}, **kwargs)


@pytest.mark.parametrize("placement", ["late", "pyramid"])
def test_strict_parent_migration_and_cross_arm_rejection(placement):
    fixture = init_fixture.FullInitializationTest()
    fixture.setUp()
    try:
        path, _ = fixture.prepare()
        model = init_fixture.full_model()
        model.backend.depth_skip = DepthSkip(config(placement))
        cfg = {**fixture.config, "depth_skip": config(placement)}
        meta, _ = full_model_metadata(path, cfg)
        assert meta["extension"] == "depth_skip_v2_if_missing"
        initialize_full_model(model, path, cfg, fixture.hashes)
        for name, value in fixture.source.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], value, atol=0, rtol=0)
        fixture.config = cfg
        path, _ = fixture.prepare(model=model)
        other = {
            **cfg,
            "depth_skip": config("pyramid" if placement == "late" else "late"),
        }
        with pytest.raises(ValueError, match="configuration"):
            initialize_full_model(model, path, other, fixture.hashes)
    finally:
        fixture.doCleanups()


def test_same_parameters_budget_and_explicit_v11_contract():
    configs = [
        yaml.safe_load((ROOT / f"configs/scannetpp_recovery_v13_{a}.yaml").read_text())
        for a in ("late", "pyramid")
    ]
    left, right = copy.deepcopy(configs)
    assert left["model"].pop("depth_skip")["placement"] == "late"
    assert right["model"].pop("depth_skip")["placement"] == "pyramid"
    assert left == right
    assert left["data"]["seed"] == 3409
    assert left["train"]["steps"] == 1000
    keys = []
    for cfg in configs:
        skip = DepthSkip(cfg["model"]["depth_skip"])
        assert sum(p.numel() for p in skip.parameters()) == 432128
        keys.append({k: v.shape for k, v in skip.state_dict().items()})
        contract = {"schema": "fvtr-training-v10", "evaluation": {}}
        recovery_contract(cfg, contract)
        assert contract["schema"] == "fvtr-training-v11"
        assert contract["evaluation"]["refinement_diagnostics"] == POLICY
        cfg["train"].pop("recovery_experiment")
        with pytest.raises(ValueError, match="require"):
            recovery_contract(cfg, contract)
    assert keys[0] == keys[1]


def test_all_windows_uneven_world_and_duplicates_rejected():
    shards = [[{"sample_index": i} for i in range(r, 48, 7)] for r in range(7)]
    assert [r["sample_index"] for r in consolidate_rows(shards, 48)] == list(range(48))
    with pytest.raises(ValueError, match="missing or duplicated"):
        consolidate_rows(shards + [[{"sample_index": 0}]], 48)
