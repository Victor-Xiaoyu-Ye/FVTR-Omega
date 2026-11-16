"""Original Pi3 geometry and device-port contracts, separate from Pi3X."""

import json
import os
import sys
from pathlib import Path

import pytest
import torch

from fvtr.paper_eval.pi3_original_adapter import Pi3Adapter
from fvtr.paper_eval.pi3_original_assets import verify_bundle, verify_source
from fvtr.paper_eval.pi3_original_port import install_device_port


class OriginalStub(torch.nn.Module):
    def forward(self, images):
        self.received = images
        b, v, _, h, w = images.shape
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        z = torch.full((b, v, h, w), 2.0)
        points = torch.stack([(x - (w - 1) / 2) * z / 30,
                              (y - (h - 1) / 2) * z / 40, z], dim=-1)
        poses = torch.eye(4).expand(b, v, 4, 4).clone()
        poses[..., 0, 3] = torch.arange(v) * 0.1 + 1
        return {"local_points": points, "camera_poses": poses,
                "conf": torch.full_like(z, -100)}


@pytest.mark.parametrize("views", [1, 2, 4, 8, 16])
def test_original_pi3_rgb_only_variable_views_and_z_depth(views):
    stub = OriginalStub()
    adapter = Pi3Adapter(network=stub)
    images = torch.rand(1, views, 3, 28, 42)
    prediction = adapter(images)
    assert stub.received is images
    assert prediction["depth"].shape == (1, views, 28, 42)
    assert torch.all(prediction["depth"] == 2)  # No range conversion or confidence masking.
    assert prediction["patch_tokens_per_view"] == 6
    torch.testing.assert_close(prediction["intrinsics"][..., 0, 0], torch.full((1, views), 30.))
    torch.testing.assert_close(prediction["intrinsics"][..., 1, 1], torch.full((1, views), 40.))
    torch.testing.assert_close(prediction["extrinsics"][0, :, 0, 3], -torch.arange(views) * 0.1 - 1)
    assert not adapter.training


def test_original_pi3_rejects_hidden_resize():
    class ResizingStub(OriginalStub):
        def forward(self, images):
            result = super().forward(images)
            result["local_points"] = result["local_points"][..., :14, :, :]
            return result

    with pytest.raises(ValueError, match="hidden resizing"):
        Pi3Adapter(network=ResizingStub())(torch.rand(1, 2, 3, 28, 42))
    with pytest.raises(ValueError, match="patch14"):
        Pi3Adapter(network=OriginalStub())(torch.rand(1, 2, 3, 28, 43))


def test_original_pi3_cannot_accept_pi3x_bundle_identity(tmp_path):
    (tmp_path / "pi3_bundle.json").write_text(json.dumps({"schema": "fvtr-pi3x-geometry-bundle-v1"}))
    with pytest.raises(ValueError, match="identity"):
        verify_bundle(tmp_path)


def test_original_pi3_full_network_port_matches_upstream_cpu():
    root = os.environ.get("FVTR_PI3_SOURCE")
    if not root:
        pytest.skip("Set FVTR_PI3_SOURCE for the official full-network equivalence check")
    verify_source(root)
    sys.path.insert(0, str(Path(root).resolve()))
    from pi3.models.pi3 import Pi3

    torch.manual_seed(92)
    model = Pi3().eval()
    images = torch.rand(1, 2, 3, 28, 28)
    with torch.inference_mode():
        expected = model(images)
        assert install_device_port(model) == {"self_attention": 75, "cross_attention": 0}
        actual = model(images)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], atol=1e-5, rtol=1e-4)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mixed = model(images)
        assert all(value.dtype == torch.float32 for value in mixed.values())
        assert all(torch.isfinite(value).all() for value in mixed.values())
