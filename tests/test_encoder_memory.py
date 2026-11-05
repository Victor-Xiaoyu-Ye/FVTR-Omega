"""Block recomputation preserves the encoder and bounds its backward replay span."""

import copy
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from fvtr.models.encoders.fastvithd import FastViTHDEncoder


class ResidualBlock(nn.Module):
    """Small stochastic residual FFN with the official stage boundaries."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm2d(4),
            nn.Conv2d(4, 16, 1),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv2d(16, 4, 1),
        )

    def forward(self, x):
        return x + 0.1 * self.layers(x)


def encoder_fixture():
    encoder = FastViTHDEncoder.__new__(FastViTHDEncoder)
    nn.Module.__init__(encoder)
    encoder.channels = 4
    encoder.body = nn.Module()
    encoder.body.forward_embeddings = nn.Sequential(
        nn.Conv2d(3, 4, 3, 4, 1), nn.Dropout(0.1)
    )
    stages = [
        nn.Sequential(*(ResidualBlock() for _ in range(n))) for n in (2, 12, 24, 4, 2)
    ]
    encoder.body.network = nn.ModuleList(
        [
            stages[0],
            nn.Conv2d(4, 4, 2, 2),
            stages[1],
            nn.Conv2d(4, 4, 2, 2),
            stages[2],
            nn.Conv2d(4, 4, 2, 2),
            nn.Conv2d(4, 4, 1),
            stages[3],
            nn.Conv2d(4, 4, 2, 2),
            nn.Conv2d(4, 4, 1),
            stages[4],
        ]
    )
    encoder.train()
    for layer in encoder.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()
    return encoder


def loss(output):
    # All three feature maps participate, as they do in the detail recovery path.
    return output["tokens"].square().mean() + sum(
        feature.square().mean() for feature in output["features"].values()
    )


@pytest.mark.parametrize("input_grad", [False, True])
@pytest.mark.parametrize("autocast_enabled", [False, True])
def test_segmented_encoder_preserves_outputs_gradients_rng_and_buffers(
    input_grad, autocast_enabled
):
    torch.manual_seed(3407)
    direct = encoder_fixture()
    segmented = copy.deepcopy(direct)
    segmented.checkpoint_activations = True
    initial = {name: value.clone() for name, value in direct.state_dict().items()}
    images = torch.rand(1, 4, 3, 64, 64)
    results = []
    for model in (direct, segmented):
        local_images = images.clone().requires_grad_(input_grad)
        torch.manual_seed(3409)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_enabled):
            output = model(local_images)
        # Backward runs outside autocast, as it does in the training loop.
        loss(output).backward()
        results.append((output, torch.get_rng_state(), local_images.grad))
    a, b = [result[0] for result in results]
    assert a["grid_hw"] == b["grid_hw"] == (1, 1)
    assert a["features"].keys() == b["features"].keys() == {"s2", "s3", "s4"}
    for x, y in [
        (a["tokens"], b["tokens"]),
        *zip(a["features"].values(), b["features"].values()),
    ]:
        assert x.dtype == (torch.bfloat16 if autocast_enabled else torch.float32)
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert direct.state_dict().keys() == segmented.state_dict().keys()
    for (name, x), y in zip(direct.named_parameters(), segmented.parameters()):
        assert x.grad is not None and y.grad is not None, name
        torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0, msg=name)
    for model in (direct, segmented):
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, initial[name], rtol=0, atol=0, msg=name)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    if input_grad:
        torch.testing.assert_close(results[0][2], results[1][2], rtol=0, atol=0)


def test_segmented_encoder_requires_frozen_bn_and_skips_recompute_in_inference():
    model = encoder_fixture()
    model.checkpoint_activations = True
    images = torch.rand(1, 4, 3, 64, 64)
    with patch("fvtr.models.encoders.fastvithd.checkpoint", side_effect=AssertionError):
        with torch.no_grad():
            model(images)
        model.eval()
        model(images)
    model.train()
    with pytest.raises(ValueError, match="frozen BN"):
        model(images)


def test_segmented_replay_does_not_rebuild_all_44_blocks_before_backward():
    """Replay span is a structural proxy, not measured NPU allocated/reserved bytes."""
    base = encoder_fixture()
    replay_spans = {}
    for mode in ("whole", "segmented"):
        model = copy.deepcopy(base)
        model.checkpoint_activations = mode == "segmented"
        counts = {"backward": False, "consecutive": 0, "peak": 0, "total": 0}

        def before_forward(*_, counts=counts):
            if counts["backward"]:
                counts["consecutive"] += 1
                counts["total"] += 1
                counts["peak"] = max(counts["peak"], counts["consecutive"])

        def before_backward(*_, counts=counts):
            counts["consecutive"] = 0

        handles = []
        for layer in model.modules():
            if isinstance(layer, ResidualBlock):
                handles.append(layer.register_forward_pre_hook(before_forward))
                handles.append(layer.register_full_backward_pre_hook(before_backward))
        images = torch.rand(1, 4, 3, 64, 64)
        output = (
            checkpoint(model._forward, images, use_reentrant=False)
            if mode == "whole"
            else model(images)
        )
        objective = loss(output)
        counts["backward"] = True
        objective.backward()
        for handle in handles:
            handle.remove()
        replay_spans[mode] = counts
    assert replay_spans["whole"]["total"] == 44
    assert replay_spans["segmented"]["total"] == 44
    assert replay_spans["whole"]["peak"] == 44
    assert replay_spans["segmented"]["peak"] == 1
