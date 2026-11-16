"""Original VGGT preserves task, image size, gauge and strict offline assets."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from fvtr.paper_eval import vggt_assets as assets
from fvtr.paper_eval.vggt_adapter import VGGTAdapter


class Aggregator(nn.Module):
    def forward(self, images):
        self.seen = images.detach().clone()
        b, v = images.shape[:2]
        return [None, torch.ones(b, v, 9, 8, dtype=torch.bfloat16)], 5


class Camera(nn.Module):
    def forward(self, tokens):
        assert tokens[0] is None and tokens[-1].dtype == torch.float32
        assert not torch.is_autocast_enabled("cpu")
        return [tokens[-1][:, :, 0]]


class Depth(nn.Module):
    def forward(self, tokens, *, images, patch_start_idx):
        assert patch_start_idx == 5 and tokens[-1].dtype == torch.float32
        assert not torch.is_autocast_enabled("cpu")
        return images[:, :, 0, :, :, None] + 1, images[:, :, 0]


class ForbiddenHead(nn.Module):
    def forward(self, *args, **kwargs):
        raise AssertionError("Unrequested point/track output must not be timed")


def decoder(pose, image_size_hw):
    b, v = pose.shape[:2]
    h, w = image_size_hw
    e = torch.eye(4)[:3].expand(b, v, 3, 4).clone()
    e[..., 0, 3] = -2.0  # w2c camera center +2; must not invert twice.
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


def test_geometry_adapter_preserves_pixels_camera_and_task_under_outer_bf16():
    network = small_network()
    model = VGGTAdapter(network=network, pose_decoder=decoder)
    images = torch.rand(2, 3, 3, 28, 42)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(images)
    torch.testing.assert_close(network.aggregator.seen, images)
    torch.testing.assert_close(output["depth"], images[:, :, 0] + 1)
    assert output["depth"].shape == (2, 3, 28, 42)
    assert output["extrinsics"][0, 0, 0, 3] == -2.0
    assert output["intrinsics"][0, 0, 0, 2] == 21
    assert output["intrinsics"][0, 0, 1, 2] == 14
    assert output["patch_tokens_per_view"] == 6
    assert not model.training


@pytest.mark.parametrize(
    "shape", [(1, 2, 3, 29, 42), (1, 2, 1, 28, 42), (2, 3, 28, 42)]
)
def test_invalid_input_cannot_trigger_hidden_resize(shape):
    model = VGGTAdapter(network=small_network(), pose_decoder=decoder)
    with pytest.raises(ValueError, match="patch14"):
        model(torch.zeros(shape))


def test_hidden_output_resize_is_rejected():
    class WrongDepth(Depth):
        def forward(self, *args, **kwargs):
            depth, conf = super().forward(*args, **kwargs)
            return depth[..., ::2, :], conf

    network = small_network()
    network.depth_head = WrongDepth()
    with pytest.raises(ValueError, match="hidden resizing"):
        VGGTAdapter(network=network, pose_decoder=decoder)(torch.zeros(1, 1, 3, 28, 42))


def fixture_bundle(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "vggt").mkdir(parents=True)
    (source / "vggt/__init__.py").write_text("# original\n")
    inventory = {
        "schema": "fvtr-vggt-source-v1",
        "upstream": "https://github.com/facebookresearch/vggt",
        "source_revision": assets.SOURCE_REVISION,
        "files": {"vggt/__init__.py": assets.file_sha256(source / "vggt/__init__.py")},
    }
    data = (json.dumps(inventory, sort_keys=True, indent=2) + "\n").encode()
    (source / "source_inventory.json").write_bytes(data)
    (tmp_path / "model.safetensors").write_bytes(b"fake weights")
    (tmp_path / "config.json").write_bytes(b"{}")
    monkeypatch.setattr(
        assets, "SOURCE_INVENTORY_SHA256", hashlib.sha256(data).hexdigest()
    )
    monkeypatch.setattr(
        assets, "WEIGHTS_SHA256", assets.file_sha256(tmp_path / "model.safetensors")
    )
    monkeypatch.setattr(assets, "WEIGHTS_BYTES", 12)
    monkeypatch.setattr(
        assets, "CONFIG_SHA256", assets.file_sha256(tmp_path / "config.json")
    )
    return tmp_path


def test_bundle_is_offline_and_rechecks_every_payload(tmp_path, monkeypatch):
    root = fixture_bundle(tmp_path, monkeypatch)
    receipt = assets.write_bundle(root)
    assert assets.verify_bundle(root) == receipt
    (root / "model.safetensors").write_bytes(b"bad weights!")
    with pytest.raises(ValueError, match="SHA256"):
        assets.verify_bundle(root)


def test_extra_importable_source_cannot_be_blessed_by_old_inventory(
    tmp_path, monkeypatch
):
    root = fixture_bundle(tmp_path, monkeypatch)
    assets.write_bundle(root)
    (root / "source/vggt/extra.py").write_text("pass\n")
    with pytest.raises(ValueError, match="coverage"):
        assets.verify_bundle(root)


def test_source_revision_cannot_be_changed(tmp_path, monkeypatch):
    root = fixture_bundle(tmp_path, monkeypatch)
    assets.write_bundle(root)
    path = root / "vggt_bundle.json"
    value = json.loads(path.read_text())
    value["source_revision"] = "0" * 40
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="identity"):
        assets.verify_bundle(root)


def test_official_tiny_component_graph_and_pose_decoder_when_source_available():
    """Exercise real upstream operators; this is not a trained model accuracy test."""
    source = os.environ.get("FVTR_VGGT_TEST_SOURCE")
    if not source:
        pytest.skip("Set FVTR_VGGT_TEST_SOURCE to the pinned offline VGGT checkout")
    assets.verify_source(source)
    sys.path.insert(0, str(Path(source)))
    from vggt.heads.camera_head import CameraHead
    from vggt.heads.dpt_head import DPTHead
    from vggt.models.aggregator import Aggregator as OfficialAggregator
    from vggt.utils.pose_enc import (
        extri_intri_to_pose_encoding,
        pose_encoding_to_extri_intri,
    )

    network = nn.Module()
    network.aggregator = OfficialAggregator(
        img_size=56, embed_dim=32, num_heads=4, depth=24, patch_embed="conv"
    )
    network.camera_head = CameraHead(dim_in=64, trunk_depth=1, num_heads=4)
    # Random camera weights may give ReLU(FOV)=0 and infinite focal lengths.
    # A known finite camera is an interface fixture, never pretrained evidence.
    with torch.no_grad():
        network.camera_head.pose_branch.fc2.weight.zero_()
        network.camera_head.pose_branch.fc2.bias.zero_()
        network.camera_head.pose_branch.fc2.bias[6:] = 1.0
    network.depth_head = DPTHead(
        dim_in=64, features=8, out_channels=[8, 8, 8, 8], output_dim=2, activation="exp"
    )
    model = VGGTAdapter(network=network, pose_decoder=pose_encoding_to_extri_intri)
    torch.set_num_threads(2)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(torch.rand(1, 2, 3, 56, 70))
    assert output["depth"].shape == (1, 2, 56, 70)
    assert all(
        torch.isfinite(value).all()
        for value in output.values()
        if torch.is_tensor(value)
    )
    e, k = decoder(torch.zeros(1, 2, 8), (56, 70))
    encoded = extri_intri_to_pose_encoding(e, k, (56, 70))
    recovered_e, recovered_k = pose_encoding_to_extri_intri(encoded, (56, 70))
    torch.testing.assert_close(recovered_e, e)
    torch.testing.assert_close(recovered_k, k)
