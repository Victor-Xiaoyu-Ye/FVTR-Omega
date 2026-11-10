"""Real bounded scene/memory attention without modifying Omega's token sequence."""

import copy

import pytest
import torch
from fvtr.models.hr_memory import CONFIG as MEMORY_CONFIG
from fvtr.models.hr_memory import HighResMemory
from fvtr.models.scene_tokens import CONFIG as SCENE_CONFIG
from fvtr.models.scene_tokens import SceneTokens


@pytest.fixture(autouse=True)
def small_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(123)
    yield
    torch.set_num_threads(previous)


def features(batch=2, views=3, h=12, w=16):
    return {
        "s2": torch.randn(batch, views, 384, h, w),
        "s3": torch.randn(batch, views, 768, h // 2, w // 2),
    }


def frame_scenes(scene, views):
    return scene[:, None].expand(-1, views, -1, -1).reshape(-1, 8, 128)


def activate(memory):
    with torch.no_grad():
        memory.output.weight.normal_(std=0.025)


def test_exact_configs_and_parameter_budgets():
    for cls, config, count in (
        (HighResMemory, MEMORY_CONFIG, 354688),
        (SceneTokens, SCENE_CONFIG, 463360),
    ):
        module = cls(config)
        assert sum(p.numel() for p in module.parameters()) == count
        assert all(p.requires_grad for p in module.parameters())
        assert not list(module.buffers())
        for invalid in (
            {},
            dict(config, version=1),
            dict(config, heads=8),
            dict(config, version=True),
            dict(config, extra=1),
        ):
            with pytest.raises(ValueError):
                cls(invalid)


def test_native_maps_become_only_64_tokens_and_initial_residual_is_exact_zero():
    memory, scene = HighResMemory(MEMORY_CONFIG), SceneTokens(SCENE_CONFIG)
    source = features()
    original = {key: value.clone() for key, value in source.items()}
    tokens = memory.encode(source)
    assert tokens.shape == (2, 3, 64, 128)
    context = scene(tokens)
    assert context.shape == (2, 8, 128)
    assert not torch.equal(context[:, 0], context[:, 1])
    torch.testing.assert_close(scene(tokens.flatten(1, 2)), context, rtol=0, atol=0)
    fused = torch.randn(6, 256, 5, 7)
    result = memory(fused, tokens.flatten(0, 1), frame_scenes(context, 3))
    torch.testing.assert_close(result, fused, rtol=0, atol=0)
    for key in source:
        torch.testing.assert_close(source[key], original[key], rtol=0, atol=0)
    # Token count is independent of the native dense spatial grid.
    assert memory.encode(features(h=24, w=32)).shape == tokens.shape


def test_first_projection_update_unlocks_both_native_stages_and_scene_queries():
    memory, scene = HighResMemory(MEMORY_CONFIG), SceneTokens(SCENE_CONFIG)
    source = {key: value.requires_grad_() for key, value in features().items()}
    fused = torch.randn(6, 256, 3, 5)
    weights = torch.randn_like(fused)
    params = list(memory.parameters()) + [
        p for n, p in scene.named_parameters() if not n.startswith("geometry_")
    ]
    optimizer = torch.optim.SGD(params, lr=0.05)

    def loss():
        tokens = memory.encode(source)
        output = memory(fused, tokens.flatten(0, 1), frame_scenes(scene(tokens), 3))
        return (output * weights).sum() / fused.numel()

    loss().backward()
    assert memory.output.weight.grad.abs().sum() > 0
    assert memory.output.bias.grad.abs().sum() > 0
    for name, param in memory.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        if not name.startswith("output."):
            assert param.grad.count_nonzero() == 0
    for name, param in scene.named_parameters():
        if not name.startswith("geometry_"):
            assert param.grad is not None and param.grad.count_nonzero() == 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss().backward()
    for param in params:
        assert param.grad is not None and torch.isfinite(param.grad).all()
    for param in (
        memory.s2.weight,
        memory.s3.weight,
        memory.query.weight,
        memory.position,
        scene.tokens,
        scene.attention.in_proj_weight,
    ):
        assert param.grad.abs().sum() > 0
    # All eight independent scene queries and all 64 spatial memory positions train.
    assert (scene.tokens.grad.abs().sum(dim=-1) > 0).all()
    assert (memory.position.grad.abs().sum(dim=-1) > 0).all()
    assert all(value.grad.abs().sum() > 0 for value in source.values())


def test_native_memory_and_scene_context_each_change_trained_output():
    memory, scene = HighResMemory(MEMORY_CONFIG), SceneTokens(SCENE_CONFIG)
    activate(memory)
    tokens = memory.encode(features())
    context = frame_scenes(scene(tokens), 3)
    local = tokens.flatten(0, 1)
    fused = torch.randn(6, 256, 4, 5)
    normal = memory(fused, local, context)
    assert not torch.allclose(normal, fused)
    assert not torch.allclose(memory(fused, torch.zeros_like(local), context), normal)
    assert not torch.allclose(memory(fused, local, torch.zeros_like(context)), normal)
    for name in ("s2", "s3"):
        source = features()
        changed = {key: value.clone() for key, value in source.items()}
        changed[name] = torch.zeros_like(changed[name])
        assert not torch.allclose(memory.encode(source), memory.encode(changed))


def test_global_scene_context_links_remote_frames_but_isolates_other_scenes():
    memory, scene = HighResMemory(MEMORY_CONFIG), SceneTokens(SCENE_CONFIG)
    activate(memory)
    global_tokens = memory.encode(features()).detach().requires_grad_()
    fused = torch.randn(2, 256, 3, 5)
    context = scene(global_tokens)
    # Simulate frame zero owned locally; frames one/two exist only as compact KV.
    baseline = memory(fused, global_tokens[:, 0], context)
    changed = global_tokens.detach().clone()
    changed[0, 2] += torch.randn_like(changed[0, 2]) * 2
    changed_scene = scene(changed)
    result = memory(fused, changed[:, 0], changed_scene)
    assert not torch.allclose(result[0], baseline[0])
    torch.testing.assert_close(result[1], baseline[1], rtol=0, atol=0)
    torch.testing.assert_close(changed_scene[1], context[1], rtol=0, atol=0)
    (baseline[0] * torch.randn_like(baseline[0])).sum().backward()
    assert (global_tokens.grad[0].abs().sum(dim=-1) > 0).all()
    assert global_tokens.grad[1].count_nonzero() == 0


def test_scene_batch_frame_order_and_manual_local_partition_equivalence():
    memory, scene = HighResMemory(MEMORY_CONFIG), SceneTokens(SCENE_CONFIG)
    activate(memory)
    source = features(batch=2, views=4)
    all_tokens = memory.encode(source)
    partitioned = torch.cat(
        [
            memory.encode(
                {key: value[:, start : start + 2] for key, value in source.items()}
            )
            for start in (0, 2)
        ],
        dim=1,
    )
    torch.testing.assert_close(all_tokens, partitioned, rtol=0, atol=0)
    context = scene(all_tokens)
    fused = torch.randn(2, 4, 256, 3, 5)
    full = memory(
        fused.flatten(0, 1), all_tokens.flatten(0, 1), frame_scenes(context, 4)
    )
    chunks = []
    for start in (0, 2):
        chunks.append(
            memory(
                fused[:, start : start + 2].flatten(0, 1),
                partitioned[:, start : start + 2].flatten(0, 1),
                frame_scenes(context, 2),
            ).reshape(2, 2, 256, 3, 5)
        )
    torch.testing.assert_close(torch.cat(chunks, dim=1).flatten(0, 1), full)
    # Scene aggregation is a set operation; local outputs retain original frame order.
    order = torch.tensor([3, 1, 0, 2])
    permuted_context = scene(all_tokens[:, order])
    torch.testing.assert_close(permuted_context, context, rtol=2e-5, atol=2e-6)
    permuted = memory(
        fused[:, order].flatten(0, 1),
        all_tokens[:, order].flatten(0, 1),
        frame_scenes(permuted_context, 4),
    )
    torch.testing.assert_close(
        permuted.reshape(2, 4, 256, 3, 5), full.reshape(2, 4, 256, 3, 5)[:, order]
    )


def test_query_chunking_preserves_forward_and_gradients(monkeypatch):
    memory = HighResMemory(MEMORY_CONFIG)
    activate(memory)
    copy_memory = copy.deepcopy(memory)
    fused = torch.randn(2, 256, 3, 5)
    local = torch.randn(2, 64, 128)
    scene = torch.randn(2, 8, 128)
    whole = memory(fused, local, scene)
    whole.square().mean().backward()
    monkeypatch.setattr("fvtr.models.hr_memory.QUERY_CHUNK_SIZE", 3)
    chunked = copy_memory(fused, local, scene)
    chunked.square().mean().backward()
    torch.testing.assert_close(whole, chunked)
    for a, b in zip(memory.parameters(), copy_memory.parameters()):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=2e-5, atol=2e-8)


def test_head_path_stays_fp32_inside_bfloat16_autocast():
    memory, scene = HighResMemory(MEMORY_CONFIG), SceneTokens(SCENE_CONFIG)
    source = {key: value.bfloat16() for key, value in features(1, 1).items()}
    fused = torch.randn(1, 256, 2, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        tokens = memory.encode(source)
        context = scene(tokens)
        result = memory(fused, tokens[:, 0], context)
    assert tokens.dtype == context.dtype == result.dtype == torch.float32
    torch.testing.assert_close(result, fused, rtol=0, atol=0)


def test_malformed_stage_and_attention_layouts_fail_closed():
    memory, scene = HighResMemory(MEMORY_CONFIG), SceneTokens(SCENE_CONFIG)
    for bad in (
        None,
        {},
        {"s2": torch.empty(1)},
        dict(features(), s3=torch.randn(2, 3, 768, 7, 8)),
        dict(features(), s2=torch.randn(3, 2, 384, 12, 16)),
    ):
        with pytest.raises(ValueError):
            memory.encode(bad)
    for bad in (
        torch.randn(2, 4, 17, 128),
        torch.randn(2, 8, 64),
        torch.empty(1, 0, 128),
        torch.randn(1, 17, 64, 128),
    ):
        with pytest.raises(ValueError):
            scene(bad)
    fused, local, context = (
        torch.randn(2, 256, 3, 5),
        torch.randn(2, 64, 128),
        torch.randn(2, 8, 128),
    )
    for args in (
        (fused[:, :128], local, context),
        (fused, local[:1], context),
        (fused, local, context[:, :7]),
    ):
        with pytest.raises(ValueError):
            memory(*args)


def test_scene_injection_reaches_geometry_and_remote_memory_after_first_update():
    scene = SceneTokens(SCENE_CONFIG)
    memory = torch.randn(1, 4, 64, 128, requires_grad=True)
    tokens = torch.randn(1, 21, 1024)
    weights = torch.randn_like(tokens)
    context = scene(memory)
    torch.testing.assert_close(scene.inject(tokens, context), tokens, rtol=0, atol=0)
    opt = torch.optim.SGD(scene.parameters(), lr=0.1)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        result = scene.inject(tokens, scene(memory))
        (result * weights).mean().backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in scene.parameters()
        )
        if step == 1:
            assert scene.geometry_query.weight.grad.abs().sum() > 0
            assert scene.tokens.grad.abs().sum() > 0
            assert (memory.grad.abs().sum((2, 3)) > 0).all()
        opt.step()
    changed = memory.detach().clone()
    changed[:, 3] += torch.randn_like(changed[:, 3])
    assert not torch.equal(
        scene.inject(tokens, scene(changed)), scene.inject(tokens, scene(memory))
    )


def test_memory_preserves_spatial_information_lost_by_average_pooling():
    memory = HighResMemory(MEMORY_CONFIG)
    source = features(1, 1, h=16, w=16)
    changed = {k: v.clone() for k, v in source.items()}
    # Equal and opposite changes in the same old 8x8 average bin have zero mean.
    changed["s2"][..., 0, 0] += 4
    changed["s2"][..., 0, 1] -= 4
    assert not torch.allclose(memory.encode(source), memory.encode(changed), atol=1e-6)
