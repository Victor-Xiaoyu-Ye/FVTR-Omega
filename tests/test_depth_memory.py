"""Depth recomputation preserves real decoder training and saves activations."""

import copy
import hashlib
import json
import socket
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from fvtr.models.backend import DenseHead, GeometryBackend
from fvtr.models.depth_skip import CONFIG, DepthSkip
from fvtr.models.depth_upsampler import DepthFeatureUpsampler
from fvtr.training.memory import configure_memory_policy


@pytest.fixture(autouse=True)
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


class Decoder(nn.Module):
    def __init__(self, placement):
        super().__init__()
        self.head = DenseHead(dim_in=16, features=256, out_channels=[8] * 4)
        self.upsampler = DepthFeatureUpsampler()
        self.skip = DepthSkip({**CONFIG, "version": 2, "placement": placement})
        # Exercise all spatial paths, rather than the zero-residual initial case.
        for block in self.skip.stages.values():
            nn.init.normal_(block[-1].weight, std=0.01)
        nn.init.normal_(self.upsampler.refine[-1].weight, std=0.01)
        nn.init.normal_(self.head.proj_conf.weight, std=0.01)
        self.head.proj_conf.requires_grad_(False)

    def forward(self, inputs, *, checkpointed, diagnostics=None):
        features, images, maps = inputs
        return self.head(
            features,
            images,
            17,
            frames_chunk_size=1 if checkpointed else None,
            grid_hw=(1, 2),
            depth_feature_upsampler=self.upsampler,
            depth_feature_refiner=self.skip,
            encoder_features=maps,
            diagnostics=diagnostics,
            checkpoint_frames=checkpointed,
        )


def fixture(placement):
    torch.manual_seed(174)
    model = Decoder(placement)
    # B > 1 and V > 1 catch wrong flattening order and stale chunk closures.
    features = [
        torch.randn(2, 3, 19, 16, requires_grad=True) if i in (4, 11, 17, 23) else None
        for i in range(24)
    ]
    maps = {
        "s2": torch.randn(2, 3, 384, 4, 8, requires_grad=True),
        "s3": torch.randn(2, 3, 768, 2, 4, requires_grad=True),
    }
    return model, (features, torch.zeros(2, 3, 3, 64, 128), maps)


def input_tensors(inputs):
    features, images, maps = inputs
    return (
        [value for value in features if value is not None]
        + [images]
        + list(maps.values())
    )


@pytest.mark.parametrize("placement", ["late", "pyramid"])
def test_full_decoder_outputs_gradients_and_adam_update_match(placement):
    plain, inputs = fixture(placement)
    recomputed, other_inputs = copy.deepcopy((plain, inputs))
    optimizers = [
        torch.optim.AdamW(model.parameters(), lr=1e-4)
        for model in (plain, recomputed)
    ]
    frozen = copy.deepcopy(plain.head.proj_conf.state_dict())
    outputs = []
    for model, batch, optimizer, enabled in zip(
        (plain, recomputed), (inputs, other_inputs), optimizers, (False, True)
    ):
        optimizer.zero_grad(set_to_none=True)
        depth, confidence = model(batch, checkpointed=enabled)
        outputs.append((depth.detach(), confidence.detach()))
        target = torch.linspace(-0.4, 0.7, depth.numel()).reshape_as(depth)
        (depth.log() - target).square().mean().backward()
        assert all(p.grad is None for p in model.head.proj_conf.parameters())
    torch.testing.assert_close(*outputs, rtol=2e-5, atol=3e-6)
    for left, right in zip(input_tensors(inputs), input_tensors(other_inputs)):
        if left is inputs[1]:  # RGB values provide shape only in this decoder.
            assert left.grad is right.grad is None
        else:
            assert left.grad is not None and torch.isfinite(left.grad).all()
            assert left.grad.abs().sum() > 0
            torch.testing.assert_close(left.grad, right.grad, rtol=5e-4, atol=3e-6)
    for (name, left), (_, right) in zip(
        plain.named_parameters(), recomputed.named_parameters()
    ):
        if left.requires_grad:
            assert left.grad is not None, name
            assert torch.isfinite(left.grad).all(), name
            torch.testing.assert_close(
                left.grad, right.grad, rtol=5e-4, atol=3e-6, msg=name
            )
        else:
            assert left.grad is right.grad is None
    for optimizer in optimizers:
        optimizer.step()
    for name, value in plain.state_dict().items():
        torch.testing.assert_close(
            value, recomputed.state_dict()[name], rtol=2e-5, atol=3e-6, msg=name
        )
    torch.testing.assert_close(
        plain.head.proj_conf.state_dict(), frozen, rtol=0, atol=0
    )
    assert optimizers[0].state and optimizers[1].state


@pytest.mark.parametrize("placement", ["late", "pyramid"])
@pytest.mark.parametrize(
    "training,grad_enabled", [(False, True), (False, False), (True, False)]
)
def test_eval_or_no_grad_bypasses_recomputation_and_preserves_diagnostics(
    placement, training, grad_enabled
):
    model, inputs = fixture(placement)
    model.train(training)
    diagnostics = None if grad_enabled else {}
    other_diagnostics = None if grad_enabled else {}
    context = nullcontext() if grad_enabled else torch.no_grad()
    with (
        context,
        patch(
            "vggt_omega.models.heads.dense_head.checkpoint",
            side_effect=AssertionError("Inference must not checkpoint"),
        ),
    ):
        plain = model(inputs, checkpointed=False, diagnostics=diagnostics)
        chunked = model(inputs, checkpointed=True, diagnostics=other_diagnostics)
    torch.testing.assert_close(plain, chunked, rtol=2e-5, atol=3e-6)
    if diagnostics is not None:
        assert diagnostics and diagnostics["s2_relative_rms"].shape == (2, 3)
        torch.testing.assert_close(diagnostics, other_diagnostics, rtol=2e-5, atol=3e-6)


def storage_key(tensor):
    storage = tensor.untyped_storage()
    return str(tensor.device), storage.data_ptr(), storage.nbytes()


@pytest.mark.parametrize("placement", ["late", "pyramid"])
def test_checkpoint_reduces_unique_saved_activations_excluding_inputs_and_weights(
    placement,
):
    model, inputs = fixture(placement)
    excluded = {
        storage_key(tensor)
        for tensor in list(model.parameters()) + input_tensors(inputs)
    }
    sizes = []
    for enabled in (False, True):
        saved = {}

        def pack(tensor, saved=saved):
            key = storage_key(tensor)
            if key not in excluded:
                saved[key] = tensor.untyped_storage().nbytes()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            output = model(inputs, checkpointed=enabled)
        sizes.append(sum(saved.values()))
        del output
    # Autograd storage evidence, not a claim about NPU allocator peak or capacity.
    assert sizes[0] > 0
    assert sizes[1] < sizes[0] * 0.5, sizes


def test_backend_policy_only_enables_one_frame_checkpoint_during_training():
    decoder, inputs = fixture("late")

    class Aggregator(nn.Module):
        def forward(self, *args):
            return inputs[0], 17

    class Camera(nn.Module):
        def forward(self, *args, **kwargs):
            return torch.zeros(2, 3, 9)

    backend = GeometryBackend.__new__(GeometryBackend)
    nn.Module.__init__(backend)
    backend.aggregator, backend.camera_head = Aggregator(), Camera()
    backend.dense_head = decoder.head
    backend.depth_upsampler, backend.depth_skip = decoder.upsampler, decoder.skip
    model = nn.Module()
    model.backend = backend
    configure_memory_policy(model, {"depth_head_activation_checkpointing": True})
    for training, grad_enabled, expected in (
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ):
        backend.train(training)
        context = nullcontext() if grad_enabled else torch.no_grad()
        with (
            context,
            patch.object(
                backend.dense_head, "forward", wraps=backend.dense_head.forward
            ) as call,
        ):
            output = backend(
                torch.zeros(2, 3, 2, 16), (1, 2), inputs[1], encoder_features=inputs[2]
            )
        assert call.call_args.kwargs["checkpoint_frames"] is expected
        assert call.call_args.kwargs["frames_chunk_size"] == (1 if expected else 8)
        assert output["depth"].shape == (2, 3, 64, 128)
        del output
    with pytest.raises(ValueError, match="boolean"):
        configure_memory_policy(model, {"depth_head_activation_checkpointing": 1})
    with pytest.raises(ValueError, match="GeometryBackend"):
        configure_memory_policy(
            nn.Module(), {"depth_head_activation_checkpointing": True}
        )


def distributed_decoder_worker(rank, directory, port, bucket_view):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=40),
        init_method=f"tcp://127.0.0.1:{port}?use_libuv=0",
    )
    try:
        model, (features, images, maps) = fixture("late")
        # Different local samples require real gradient communication every step.
        features = [
            None if x is None else (x[:, :2].detach() + rank * 0.1).requires_grad_()
            for x in features
        ]
        maps = {
            key: (x[:, :2].detach() + rank * 0.1).requires_grad_()
            for key, x in maps.items()
        }
        inputs = features, images[:, :2], maps
        wrapped = DistributedDataParallel(
            model, gradient_as_bucket_view=bucket_view, broadcast_buffers=False
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        digests = []
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            depth, _ = wrapped(inputs, checkpointed=True)
            (depth.log() - (0.1 + rank * 0.05 + step * 0.01)).square().mean().backward()
            assert all(
                p.grad is not None and torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.requires_grad
            )
            optimizer.step()
            digest = hashlib.sha256()
            for parameter in model.parameters():
                digest.update(parameter.detach().numpy().tobytes())
            peers = [None, None]
            dist.all_gather_object(peers, digest.hexdigest())
            assert peers[0] == peers[1]
            digests.append(peers[0])
        assert len(set(digests)) == 3
        (Path(directory) / f"rank{rank}.json").write_text(
            json.dumps({"updates": 3, "digests": digests})
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("bucket_view", [False, True])
def test_two_rank_gloo_shared_head_checkpoints_three_updates(tmp_path, bucket_view):
    import torch.multiprocessing as mp

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    context = mp.spawn(
        distributed_decoder_worker,
        args=(str(tmp_path), port, bucket_view),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + 60
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                raise TimeoutError("Distributed depth recomputation did not finish")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
    reports = [
        json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(2)
    ]
    assert reports[0] == reports[1]
    assert reports[0]["updates"] == 3
