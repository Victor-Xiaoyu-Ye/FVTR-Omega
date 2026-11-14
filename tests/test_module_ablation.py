"""Retrainable, state-preserving module interventions; no inference-off claims."""

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from module_ablation_fixture import TinyGeometry, assert_gradients, objective

from fvtr.models import hybrid
from fvtr.models.module_ablation import MODES, apply_module_ablation, validate_policy
from fvtr.parallel import create_scene_parallel, scene_sum
from fvtr.training.quality import configure_quality_training


@pytest.fixture(autouse=True)
def small_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(73)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "policy",
    [
        False,
        {},
        {"version": True, "mode": "full"},
        {"version": 2, "mode": "full"},
        {"version": 1, "mode": "hr_only"},
        {"version": 1, "mode": "full", "extra": 1},
    ],
)
def test_invalid_policy_fails(policy):
    with pytest.raises(ValueError, match="policy"):
        validate_policy(policy)


def test_complete_state_required_and_quality_warmup_rejected():
    model = TinyGeometry()
    model.module_ablation = dict(version=1, mode="no_query_context")
    model.backend.hr_memory = None
    with pytest.raises(ValueError, match="complete hr_memory state"):
        apply_module_ablation(model)
    with pytest.raises(ValueError, match="joint"):
        configure_quality_training(
            model, dict(quality_experiment=1, quality_stage="warmup")
        )


@pytest.mark.parametrize("mode", MODES)
def test_constructor_and_joint_reconfiguration_freeze_disabled_groups(
    monkeypatch, mode
):
    backend = TinyGeometry().backend
    monkeypatch.setattr(hybrid, "FastViTHDEncoder", lambda _: torch.nn.Linear(2, 2))
    monkeypatch.setattr(hybrid, "GeometryBackend", lambda *a, **kw: backend)
    config = dict(
        encoder_checkpoint="unused",
        omega_checkpoint="unused",
        freeze_encoder=False,
        freeze_backend=False,
        joint_finetune=dict(encoder_norm="frozen_stats"),
        depth_upsampler=dict(type="pixelshuffle", scale=4),
        depth_skip={"enabled": True},
        detail_recovery={"enabled": True},
        high_res_memory={"enabled": True},
        scene_tokens={"enabled": True},
        module_ablation=dict(version=1, mode=mode),
    )
    model = hybrid.FastViTHDOmega(config)
    before = {name: p.requires_grad for name, p in model.named_parameters()}
    assert before["backend.scene_tokens.tokens"] == (
        mode not in ("no_scene_context", "no_query_context")
    )
    assert before["backend.hr_memory.position"] == (mode != "no_query_context")
    assert before["backend.depth_skip.stages.s2.0.weight"] == (
        mode != "no_spatial_recovery"
    )
    assert before["backend.detail_recovery.output.weight"] == (
        mode != "no_spatial_recovery"
    )
    assert all(
        flag
        for name, flag in before.items()
        if name.startswith("backend.depth_upsampler.")
    )
    configure_quality_training(model, dict(quality_experiment=1, quality_stage="joint"))
    assert before == {name: p.requires_grad for name, p in model.named_parameters()}


def test_full_policy_and_legacy_default_are_exactly_equal():
    legacy = TinyGeometry()
    explicit = copy.deepcopy(legacy)
    explicit.module_ablation = dict(version=1, mode="full")
    apply_module_ablation(explicit)
    inputs = torch.randn(1, 2, 3, 64, 128)
    a, b = legacy(inputs), explicit(inputs)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    objective(a).backward()
    objective(b).backward()
    torch.testing.assert_close(
        assert_gradients(legacy), assert_gradients(explicit), atol=0, rtol=0
    )
    torch.testing.assert_close(
        legacy.state_dict(), explicit.state_dict(), atol=0, rtol=0
    )


@pytest.mark.parametrize("mode", MODES)
def test_all_modes_preserve_inventory_and_only_active_parameters_receive_gradients(
    mode,
):
    model = TinyGeometry()
    before = copy.deepcopy(model.state_dict())
    model.module_ablation = dict(version=1, mode=mode)
    apply_module_ablation(model)
    torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)
    calls = {
        name: 0
        for name in ("hr_memory", "scene_tokens", "depth_skip", "detail_recovery")
    }

    def observe(name):
        def hook(*_):
            calls[name] += 1

        return hook

    handles = [
        getattr(model.backend, name).register_forward_hook(observe(name))
        for name in calls
    ]
    key_counts = []
    handles.append(
        model.backend.hr_memory.attention.register_forward_pre_hook(
            lambda _, args: key_counts.append(args[1].shape[1])
        )
    )
    output = model(torch.randn(1, 2, 3, 64, 128))
    objective(output).backward()
    assert_gradients(model)
    for handle in handles:
        handle.remove()
    disabled = {
        "full": (),
        "no_scene_context": ("scene_tokens",),
        "no_query_context": ("hr_memory", "scene_tokens"),
        "no_spatial_recovery": ("depth_skip", "detail_recovery"),
    }[mode]
    for name, count in calls.items():
        assert (count == 0) == (name in disabled), (name, count)
        assert all(
            p.requires_grad == (name not in disabled)
            for p in getattr(model.backend, name).parameters()
        )
    if mode == "no_scene_context":
        assert set(key_counts) == {64}
    elif mode != "no_query_context":
        assert set(key_counts) == {72}
    if mode == "no_spatial_recovery":
        torch.testing.assert_close(
            output["quality_coarse_depth"], output["depth"], rtol=0, atol=0
        )


def _sp_worker(rank, init_url, output_dir):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_url,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=240),
    )
    try:
        parallel = create_scene_parallel(2, local_world_size=2)
        for mode in MODES:
            torch.manual_seed(2026)
            model = TinyGeometry(mode)
            reference = copy.deepcopy(model)
            ddp = torch.nn.parallel.DistributedDataParallel(
                model, broadcast_buffers=False, gradient_as_bucket_view=True
            )
            generator = torch.Generator().manual_seed(77)
            full = torch.randn(1, 4, 3, 64, 128, generator=generator)
            expected = reference(full)
            target_loss = objective(expected)
            target_loss.backward()
            part = parallel.frame_slice(4)
            actual = ddp(full[:, part], parallel)
            for key in expected:
                torch.testing.assert_close(
                    actual[key], expected[key][:, part], rtol=2e-4, atol=2e-5, msg=key
                )
            loss = scene_sum(objective(actual) / 2, parallel)
            torch.testing.assert_close(loss, target_loss, rtol=2e-5, atol=2e-6)
            loss.backward()
            left, right = assert_gradients(model), assert_gradients(reference)
            assert left.keys() == right.keys()
            for name in left:
                torch.testing.assert_close(
                    left[name], right[name], rtol=3e-4, atol=3e-5, msg=name
                )
            del ddp, model, reference, actual, expected, left, right
        Path(output_dir, f"rank{rank}.passed").write_text(
            "four real backend modes passed"
        )
    finally:
        dist.destroy_process_group()


def test_real_backend_gloo_sp2_all_modes_forward_loss_and_parameter_gradients(tmp_path):
    mp.spawn(
        _sp_worker,
        args=((tmp_path / "rendezvous").resolve().as_uri(), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    assert all((tmp_path / f"rank{rank}.passed").is_file() for rank in range(2))
