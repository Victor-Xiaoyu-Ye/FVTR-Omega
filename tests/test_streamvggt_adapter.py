"""Streaming inference preserves causal state, fixed pixels and pinned assets."""

import hashlib
import json
import os

import pytest
import torch
from torch import nn

from fvtr.paper_eval import streamvggt_assets as assets
from fvtr.paper_eval.streamvggt_adapter import StreamVGGTAdapter, import_official_source


class Aggregator(nn.Module):
    depth = 2

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, images, *, past_key_values, use_cache, past_frame_idx):
        assert use_cache and images.shape[0:2] == (1, 1)
        assert past_key_values == [None if past_frame_idx == 0 else past_frame_idx] * 2
        self.calls.append((past_frame_idx, images.detach().clone()))
        tokens = torch.full((1, 1, 9, 8), past_frame_idx, dtype=torch.bfloat16)
        return [None, tokens], 5, [past_frame_idx + 1] * 2


class Camera(nn.Module):
    trunk_depth = 2

    def forward(self, tokens, *, past_key_values_camera, use_cache):
        assert use_cache and tokens[-1].dtype == torch.float32
        assert not torch.is_autocast_enabled("cpu")
        index = int(tokens[-1][0, 0, 0, 0])
        assert past_key_values_camera == [None if index == 0 else index * 4] * 2
        return [torch.ones(1, 1, 9) * index], [(index + 1) * 4] * 2


class Depth(nn.Module):
    def forward(self, tokens, *, images, patch_start_idx):
        assert patch_start_idx == 5 and tokens[-1].dtype == torch.float32
        assert not torch.is_autocast_enabled("cpu")
        return images[:, :, 0, :, :, None] + 1, images[:, :, 0]


class ForbiddenHead(nn.Module):
    def forward(self, *args, **kwargs):
        raise AssertionError("Unrequested point/track task must not be timed")


def decoder(pose, image_size_hw):
    b, v = pose.shape[:2]
    h, w = image_size_hw
    e = torch.eye(4)[:3].expand(b, v, 3, 4).clone()
    e[..., 0, 3] = pose[..., 0]  # w2c; never silently inverted by adapter.
    k = torch.eye(3).expand(b, v, 3, 3).clone()
    k[..., 0, 0], k[..., 1, 1] = w, h
    k[..., 0, 2], k[..., 1, 2] = w / 2, h / 2
    return e, k


def small_network():
    network = nn.Module()
    network.aggregator = Aggregator()
    network.camera_head = Camera()
    network.depth_head = Depth()
    network.point_head = ForbiddenHead()
    network.track_head = ForbiddenHead()
    return network


def test_streaming_preserves_frames_and_restarts_both_caches_under_bf16():
    network = small_network()
    model = StreamVGGTAdapter(network=network, pose_decoder=decoder)
    images = torch.rand(1, 3, 3, 28, 42)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(images)
        repeated = model(images)
    torch.testing.assert_close(output["depth"], images[:, :, 0] + 1)
    torch.testing.assert_close(repeated["depth"], output["depth"])
    assert [call[0] for call in network.aggregator.calls] == [0, 1, 2, 0, 1, 2]
    for index, seen in network.aggregator.calls:
        torch.testing.assert_close(seen, images[:, index : index + 1])
    torch.testing.assert_close(output["extrinsics"][0, :, 0, 3], torch.arange(3.0))
    assert output["intrinsics"][0, 0, 0, 2] == 21
    assert output["patch_tokens_per_view"] == 6
    assert not model.training


@pytest.mark.parametrize(
    "shape", [(2, 2, 3, 28, 42), (1, 2, 3, 29, 42), (2, 3, 28, 42)]
)
def test_invalid_input_cannot_trigger_hidden_resize(shape):
    model = StreamVGGTAdapter(network=small_network(), pose_decoder=decoder)
    with pytest.raises(ValueError, match="patch14"):
        model(torch.zeros(shape))


def test_hidden_output_resize_is_rejected():
    class WrongDepth(Depth):
        def forward(self, *args, **kwargs):
            depth, conf = super().forward(*args, **kwargs)
            return depth[..., ::2, :], conf

    network = small_network()
    network.depth_head = WrongDepth()
    with pytest.raises(ValueError, match="hidden output resizing"):
        StreamVGGTAdapter(network=network, pose_decoder=decoder)(
            torch.zeros(1, 1, 3, 28, 42)
        )


def fixture_bundle(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "streamvggt").mkdir(parents=True)
    (source / "streamvggt/__init__.py").write_text("# source\n")
    receipt = {
        "schema": "fvtr-streamvggt-source-v1",
        "upstream": "https://github.com/wzzheng/StreamVGGT",
        "source_revision": assets.SOURCE_REVISION,
        "files": {
            "streamvggt/__init__.py": assets.file_sha256(
                source / "streamvggt/__init__.py"
            )
        },
    }
    payload = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    (source / "source_inventory.json").write_bytes(payload)
    monkeypatch.setattr(
        assets, "SOURCE_INVENTORY_SHA256", hashlib.sha256(payload).hexdigest()
    )
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "config.json").write_bytes(b"{}")
    monkeypatch.setattr(
        assets, "WEIGHTS_SHA256", assets.file_sha256(tmp_path / "model.safetensors")
    )
    monkeypatch.setattr(assets, "WEIGHTS_BYTES", 7)
    monkeypatch.setattr(
        assets, "CONFIG_SHA256", assets.file_sha256(tmp_path / "config.json")
    )
    return tmp_path


def test_asset_payload_and_source_coverage_are_strict(tmp_path, monkeypatch):
    root = fixture_bundle(tmp_path, monkeypatch)
    sealed = assets.write_bundle(root)
    assert assets.verify_bundle(root) == sealed
    (root / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        assets.verify_bundle(root)
    (root / "model.safetensors").write_bytes(b"weights")
    (root / "source/streamvggt/other.py").write_text("pass\n")
    with pytest.raises(ValueError, match="coverage"):
        assets.verify_bundle(root)


def test_official_tiny_streaming_matches_upstream_inference_and_is_causal():
    """Real upstream operators and schedule, not a pretrained quality result."""
    source = os.environ.get("FVTR_STREAMVGGT_TEST_SOURCE")
    if not source:
        pytest.skip("Set FVTR_STREAMVGGT_TEST_SOURCE to pinned offline source")
    assets.verify_source(source)
    StreamVGGT, pose_encoding_to_extri_intri = import_official_source(source)
    from streamvggt.heads.camera_head import CameraHead
    from streamvggt.heads.dpt_head import DPTHead
    from streamvggt.models.aggregator import Aggregator as OfficialAggregator

    # Allocate only small official components, but call the unchanged inference.
    network = StreamVGGT.__new__(StreamVGGT)
    nn.Module.__init__(network)
    network.aggregator = OfficialAggregator(
        img_size=56, embed_dim=32, num_heads=4, depth=24, patch_embed="conv"
    )
    network.camera_head = CameraHead(dim_in=64, trunk_depth=1, num_heads=4)
    with torch.no_grad():
        network.camera_head.pose_branch.fc2.bias[6:] = 1.0
    network.depth_head = DPTHead(
        dim_in=64, features=8, out_channels=[8, 8, 8, 8], output_dim=2, activation="exp"
    )
    network.point_head = (
        network.depth_head
    )  # unmeasured official wrapper needs a point result.
    network.track_head = None
    model = StreamVGGTAdapter(
        network=network, pose_decoder=pose_encoding_to_extri_intri
    )
    torch.set_num_threads(2)
    images = torch.rand(1, 3, 3, 28, 42)
    with torch.inference_mode():
        actual = model(images)
        expected = network.inference([{"img": images[:, i]} for i in range(3)])
        poses = torch.stack([row["camera_pose"] for row in expected.ress], dim=1)
        e, k = pose_encoding_to_extri_intri(poses, images.shape[-2:])
        torch.testing.assert_close(
            actual["depth"],
            torch.stack([r["depth"][..., 0] for r in expected.ress], dim=1),
        )
        torch.testing.assert_close(actual["extrinsics"], e)
        torch.testing.assert_close(actual["intrinsics"], k)
        altered = images.clone()
        altered[:, -1] = 1 - altered[:, -1]
        future_changed = model(altered)
        for name in ("depth", "extrinsics", "intrinsics"):
            torch.testing.assert_close(actual[name][:, :2], future_changed[name][:, :2])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            bf16 = model(images)
        assert bf16["depth"].shape == (1, 3, 28, 42)
        assert all(
            torch.isfinite(bf16[k]).all() for k in ("depth", "extrinsics", "intrinsics")
        )
