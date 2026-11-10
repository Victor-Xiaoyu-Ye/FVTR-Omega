"""Small real Omega blocks: local-query SP versus unsharded DDP mathematics."""

import contextlib
import copy

import torch
from torch import nn

from fvtr.models.backend import TokenAggregator
from vggt_omega.models.aggregator import Aggregator
from .collectives import scene_sum


def check_omega_blocks(parallel, runtime):
    torch.manual_seed(1083)
    model = TokenAggregator.__new__(TokenAggregator)
    Aggregator.__init__(
        model,
        embed_dim=32,
        num_heads=4,
        depth=3,
        register_attention_block_indices=[1],
        cached_layer_indices=(0, 1, 2),
        patch_embed=nn.Identity(),
        use_checkpoint=True,
    )
    model.to(runtime.device).train()
    reference = copy.deepcopy(model)
    kwargs = (
        {} if runtime.device.type == "cpu" else {"device_ids": [runtime.device.index]}
    )
    ddp = nn.parallel.DistributedDataParallel(
        model, broadcast_buffers=False, gradient_as_bucket_view=True, **kwargs
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    refopt = torch.optim.AdamW(reference.parameters(), lr=1e-4)
    views = max(8, parallel.size)
    maximum = 0.0
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        refopt.zero_grad(set_to_none=True)
        for micro in range(2):
            gen = torch.Generator().manual_seed(711 + step * 2 + micro)
            full = torch.randn(parallel.scene_world, views, 6, 32, generator=gen).to(
                runtime.device
            )
            expected, _ = reference(full, (2, 3))
            expected_loss = sum(x.square().mean() for x in expected)
            (expected_loss / 2).backward()
            local = full[
                parallel.scene_rank : parallel.scene_rank + 1,
                parallel.frame_slice(views),
            ]
            sync = ddp.no_sync() if micro == 0 else contextlib.nullcontext()
            with sync:
                result, start = ddp(local, (2, 3), parallel)
                assert start == 17
                for actual, target in zip(result, expected):
                    target = target[
                        parallel.scene_rank : parallel.scene_rank + 1,
                        parallel.frame_slice(views),
                    ]
                    torch.testing.assert_close(actual, target, rtol=1e-4, atol=1e-5)
                    maximum = max(maximum, float((actual - target).abs().max()))
                loss = scene_sum(
                    sum(x.square().mean() for x in result) / parallel.size, parallel
                )
                (loss / 2).backward()
        for (name, p), (_, q) in zip(
            model.named_parameters(), reference.named_parameters()
        ):
            if p.grad is None or q.grad is None:
                raise AssertionError(f"Omega fixture unused parameter: {name}")
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-5, msg=name)
        opt.step()
        refopt.step()
        for p, q in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-5)
    return dict(
        passed=True,
        block_types=["frame", "global", "register"],
        local_query=True,
        prefix_tokens=17,
        steps=2,
        accumulation_steps=2,
        max_output_abs_difference=maximum,
        checkpointing=True,
        ddp_bucket_view=True,
    )
