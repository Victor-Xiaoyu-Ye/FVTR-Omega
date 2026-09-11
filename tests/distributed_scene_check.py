"""Real multi-process Gloo oracle for SP routes, gradient slices and scene losses.

Run explicitly: python tests/distributed_scene_check.py --output /path/report.json
Uses small actual Omega blocks, not 8 copies of the billion-parameter model.
"""

import argparse
import copy
import datetime
import json
from pathlib import Path
import socket
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from fvtr.models import vendor  # noqa: F401
from vggt_omega.models.layers import SelfAttentionBlock
from fvtr.models.extensions.routing import route_block
from fvtr.parallel.layout import SceneLayout, plan_for_rank
from fvtr.parallel.collectives import SceneGroups, average_gradients
from fvtr.geometry import normalize_targets
from fvtr.losses import reconstruction_loss
from fvtr.training.extensions import ExtensionTask


def worker(rank, world, port, output):
    torch.set_num_threads(1)
    store = dist.TCPStore(
        "127.0.0.1",
        port,
        world,
        rank == 0,
        timeout=datetime.timedelta(seconds=180),
        use_libuv=False,
    )
    dist.init_process_group(
        "gloo",
        store=store,
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=180),
    )
    groups = SceneGroups(world, (1, 2, 4, 8))
    checked = []
    try:

        def all_objects(value):
            gathered = [None] * world
            dist.all_gather_object(gathered, value)
            return gathered

        task = ExtensionTask.__new__(ExtensionTask)
        task.sp_enabled = True
        task.runtime = SimpleNamespace(all_objects=all_objects)

        def read_sample():
            if rank == world - 1:
                raise IOError("injected sample read failure")
            return rank

        try:
            task.read(read_sample)
        except RuntimeError as exc:
            assert "injected sample read failure" in str(exc)
        else:
            raise AssertionError(
                "Every rank must observe the failed read before attention"
            )
        checked.append("world/sample_read_failure_handshake")
        for size in (2, 4, 8):
            for layout in (SceneLayout(8, 2, "time"), SceneLayout(2, 8, "camera")):
                plan = plan_for_rank(layout, world, rank, size)
                context = groups.context(plan)
                index = torch.tensor(plan.indices)
                full_metadata = dict(
                    time_ids=torch.arange(layout.times).repeat_interleave(
                        layout.cameras
                    )[None],
                    camera_ids=torch.arange(layout.cameras).repeat(layout.times)[None],
                )
                local_metadata = {k: v[:, index] for k, v in full_metadata.items()}
                for route in ("global", "cross_view", "temporal", "register", "scene"):
                    torch.manual_seed(13)
                    block = SelfAttentionBlock(
                        32, 4, qkv_bias=True, use_qk_norm=True, mask_k_bias=True
                    )
                    reference = copy.deepcopy(block)
                    generator = torch.Generator().manual_seed(100 + rank // size)
                    full = torch.randn(
                        1,
                        layout.frames,
                        21,
                        32,
                        generator=generator,
                        requires_grad=True,
                    )
                    weight = torch.linspace(0.1, 1.9, full.numel()).reshape_as(full)
                    local = full.detach()[:, index].clone().requires_grad_()
                    actual = route_block(
                        block, local, route, 19, local_metadata, context, scene_count=2
                    )
                    expected = route_block(
                        reference, full, route, 19, full_metadata, scene_count=2
                    )
                    torch.testing.assert_close(
                        actual, expected[:, index], atol=2e-6, rtol=2e-5
                    )
                    (
                        size * (actual * weight[:, index]).square().sum() / full.numel()
                    ).backward()
                    (expected * weight).square().mean().backward()
                    torch.testing.assert_close(
                        local.grad / size, full.grad[:, index], atol=2e-7, rtol=3e-4
                    )
                    average_gradients(list(block.parameters()))
                    average_gradients(list(reference.parameters()))
                    for left, right in zip(block.parameters(), reference.parameters()):
                        torch.testing.assert_close(
                            left.grad, right.grad, atol=2e-6, rtol=3e-4
                        )
                    checked.append(f"SP{size}/{layout.axis}/{route}")
                # Canonical frame order and autograd are distinct from rank-major camera shards.
                packed = context.gather_frames(index.float().reshape(1, -1, 1))
                torch.testing.assert_close(
                    packed.flatten(), torch.arange(layout.frames).float()
                )
                # Two independent scene groups must not share the reference or normalization scale.
                depth = torch.linspace(0.5, 3, layout.frames * 16 * 16).reshape(
                    1, layout.frames, 16, 16
                )
                depth *= 1 + rank // size
                valid = torch.ones_like(depth, dtype=torch.bool)
                # Include empty local views without inventing denominator contributions.
                empty_rank = plan_for_rank(layout, world, plan.ranks[-1], size)
                valid[:, list(empty_rank.indices)] = False
                cameras = torch.eye(4).expand(1, layout.frames, 4, 4).clone()
                cameras[..., 0, 3] = (
                    torch.arange(layout.frames) * 0.1 + rank // size * 10
                )
                k = (
                    torch.tensor([[20.0, 0, 8], [0, 20, 8], [0, 0, 1]])
                    .expand(1, layout.frames, 3, 3)
                    .clone()
                )
                batch = dict(
                    depth=depth, valid=valid, camera_to_world=cameras, intrinsics=k
                )
                local_batch = {key: value[:, index] for key, value in batch.items()}
                target = normalize_targets(batch)
                sharded = normalize_targets(local_batch, context)
                for key in ("depth", "extrinsics", "points"):
                    torch.testing.assert_close(
                        sharded[key], target[key][:, index], atol=2e-6, rtol=2e-5
                    )
                torch.testing.assert_close(
                    sharded["scale"], target["scale"], atol=2e-6, rtol=2e-5
                )
                value = torch.nn.Parameter(torch.tensor(0.2))
                original = torch.nn.Parameter(torch.tensor(0.2))

                def prediction(parameter, n):
                    pose = torch.zeros(1, n, 9) + parameter
                    return dict(
                        depth=torch.ones(1, n, 16, 16) * parameter.exp(), pose_enc=pose
                    )

                loss, metrics, _ = reconstruction_loss(
                    prediction(value, len(index)), local_batch, parallel=context
                )
                full_loss, full_metrics, _ = reconstruction_loss(
                    prediction(original, layout.frames), batch
                )
                torch.testing.assert_close(loss, full_loss, atol=2e-6, rtol=2e-5)
                for key in metrics:
                    torch.testing.assert_close(
                        metrics[key], full_metrics[key], atol=3e-5, rtol=2e-5
                    )
                (size * loss).backward()
                full_loss.backward()
                average_gradients([value])
                average_gradients([original])
                torch.testing.assert_close(
                    value.grad, original.grad, atol=2e-5, rtol=2e-5
                )
                checked.append(f"SP{size}/{layout.axis}/geometry_loss")
        if rank == 0:
            Path(output).write_text(
                json.dumps(
                    dict(
                        status="passed",
                        backend="gloo",
                        ranks=world,
                        cases=checked,
                        note="Small actual Omega blocks and synthetic geometry; not full-model NPU/HCCL validation.",
                    ),
                    indent=2,
                )
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
    # No large artifacts; rendezvous is TCP, not a hidden C-drive checkpoint cache.
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    mp.spawn(worker, args=(8, port, args.output), nprocs=8, join=True)
    print(Path(args.output).read_text())
