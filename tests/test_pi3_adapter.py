import json
import os
import sys
from pathlib import Path

import pytest
import torch

from fvtr.paper_eval.pi3_adapter import (
    Pi3XAdapter,
    camera_to_world_inverse,
    recover_centered_intrinsics,
)
from fvtr.paper_eval.pi3_assets import verify_bundle, verify_source
from fvtr.paper_eval.pi3_port import (
    camera_forward,
    camera_svd,
    cross_attention,
    forward_head,
    self_attention,
)
from fvtr.paper_eval.transforms import crop_prediction


class GeometryStub(torch.nn.Module):
    use_multimodal = False

    def forward(self, images, **kwargs):
        self.received = images, kwargs
        b, v, _, h, w = images.shape
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        z = torch.full((b, v, h, w), 3.0)
        local = torch.stack([(x - (w - 1) / 2) * z / 30,
                             (y - (h - 1) / 2) * z / 35, z], dim=-1)
        camera = torch.eye(4).expand(b, v, 4, 4).clone()
        camera[..., 0, 3] = torch.arange(v) + 5
        camera[..., :3, :3] = torch.tensor([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
        return {"local_points": local, "camera_poses": camera,
                "metric": torch.tensor([999.]), "conf": torch.full_like(z, -100)}


def test_pi3x_rgb_only_z_depth_and_opencv_pose_without_resize():
    stub = GeometryStub()
    model = Pi3XAdapter(network=stub)
    images = torch.rand(1, 3, 3, 28, 42)
    result = model(images)
    assert stub.received[0] is images  # Upstream, not adapter, normalizes RGB.
    assert stub.received[1] == {"with_prior": False}
    assert result["depth"].shape == (1, 3, 28, 42)
    assert torch.all(result["depth"] == 3)  # z, not range; metric already applied.
    assert result["patch_tokens_per_view"] == 6
    torch.testing.assert_close(result["intrinsics"][..., 0, 0], torch.full((1, 3), 30.))
    torch.testing.assert_close(result["intrinsics"][..., 1, 1], torch.full((1, 3), 35.))
    assert torch.all(result["extrinsics"][..., 0, 3] == 0)
    torch.testing.assert_close(result["extrinsics"][0, :, 1, 3], torch.tensor([5., 6., 7.]))
    assert not model.training


def test_pi3x_padding_crop_adjusts_predicted_intrinsic_only():
    result = Pi3XAdapter(network=GeometryStub())(torch.rand(1, 2, 3, 28, 42))
    cropped = crop_prediction(result, {"network_hw": [28, 42], "content_hw": [24, 34],
                                      "padding_tblr": [2, 2, 4, 4]})
    assert cropped["depth"].shape == (1, 2, 24, 34)
    assert cropped["intrinsics"][0, 0, 0, 2] == 16.5
    assert cropped["intrinsics"][0, 0, 1, 2] == 11.5


def test_pi3x_rejects_shape_and_prior_contract_changes():
    model = Pi3XAdapter(network=GeometryStub())
    for image in (torch.rand(1, 2, 3, 28, 40), torch.ones(1, 2, 3, 28, 42, dtype=torch.int32)):
        with pytest.raises(ValueError, match="patch14"):
            model(image)
    stub = GeometryStub()
    stub.use_multimodal = True
    with pytest.raises(ValueError, match="RGB-only"):
        Pi3XAdapter(network=stub)
    class ResizingStub(GeometryStub):
        def forward(self, images, **kwargs):
            result = super().forward(images, **kwargs)
            result["local_points"] = result["local_points"][..., :14, :, :]
            return result
    with pytest.raises(ValueError, match="hidden resizing"):
        Pi3XAdapter(network=ResizingStub())(torch.rand(1, 2, 3, 28, 42))


def test_pi3x_does_not_repair_degenerate_ray_predictions():
    intrinsic = recover_centered_intrinsics(torch.ones(1, 2, 28, 42, 3) * torch.tensor([0., 0, 1]))
    assert not torch.isfinite(intrinsic[..., 0, 0]).all()
    # Invalid geometry reaches the shared scorer, not a synthetic/default K.


def test_pi3x_rigid_inverse_and_svd_rotation():
    torch.manual_seed(41)
    raw = torch.randn(4, 9)
    rotation = camera_svd(raw)
    torch.testing.assert_close(rotation @ rotation.transpose(-2, -1), torch.eye(3).expand(4, 3, 3), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(torch.det(rotation), torch.ones(4), atol=1e-6, rtol=1e-6)
    camera = torch.eye(4).repeat(4, 1, 1)
    camera[:, :3, :3], camera[:, :3, 3] = rotation, torch.randn(4, 3)
    torch.testing.assert_close(camera_to_world_inverse(camera), torch.linalg.inv(camera)[:, :3], atol=1e-6, rtol=1e-6)


def test_pi3x_unpinned_bundle_is_rejected(tmp_path):
    (tmp_path / "pi3x_bundle.json").write_text(json.dumps({"schema": "unknown"}))
    with pytest.raises(ValueError, match="identity"):
        verify_bundle(tmp_path)


@pytest.fixture(scope="module")
def upstream():
    root = os.environ.get("FVTR_PI3X_SOURCE")
    if not root:
        pytest.skip("Set FVTR_PI3X_SOURCE to the pinned official source for source equivalence")
    verify_source(root)
    sys.path.insert(0, str(Path(root).resolve()))
    from pi3.models.layers import attention, camera_head
    from pi3.utils.geometry import recover_intrinsic_from_rays_d
    return attention, camera_head, recover_intrinsic_from_rays_d


def test_pi3x_intrinsic_fit_matches_official_example(upstream):
    _, _, official_fit = upstream
    torch.manual_seed(5)
    points = torch.randn(1, 2, 28, 42, 3)
    points[..., 2].abs_().add_(1)
    expected = official_fit(torch.nn.functional.normalize(points, dim=-1), force_center_principal_point=True)
    torch.testing.assert_close(recover_centered_intrinsics(points), expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(recover_centered_intrinsics(points * 7), expected, atol=1e-5, rtol=1e-5)


def test_pi3x_device_attention_port_preserves_official_equations(upstream):
    attention, _, _ = upstream
    torch.manual_seed(12)
    x = torch.randn(2, 7, 32)
    local = attention.FlashAttentionRope(32, num_heads=4, qkv_bias=True, qk_norm=True).eval()
    torch.testing.assert_close(self_attention(local, x), local(x), atol=1e-6, rtol=1e-5)
    cross = attention.FlashCrossAttentionRope(32, num_heads=4, qkv_bias=True, qk_norm=True).eval()
    context = torch.randn(2, 11, 32)
    torch.testing.assert_close(cross_attention(cross, x, context, context), cross(x, context, context), atol=1e-6, rtol=1e-5)
    encoder = attention.FlashAttention(32, num_heads=4, qkv_bias=True).eval()
    torch.testing.assert_close(self_attention(encoder, x), encoder(x), atol=1e-6, rtol=1e-5)


def test_pi3x_camera_port_preserves_official_head(upstream):
    _, camera_head, _ = upstream
    torch.manual_seed(22)
    head = camera_head.CameraHead(dim=32).eval()
    features = torch.randn(2, 6, 32)
    torch.testing.assert_close(camera_forward(head, features, 2, 3), head(features, 2, 3), atol=1e-6, rtol=1e-5)


def test_pi3x_head_port_preserves_metric_and_device_fp32_boundary(upstream):
    from types import SimpleNamespace

    from pi3.models.pi3x import Pi3X

    class Decoder(torch.nn.Linear):
        def forward(self, x, *args, **kwargs):
            return super().forward(x)

    class ConvHead(torch.nn.Module):
        def __init__(self, point):
            super().__init__()
            self.point = point
            self.linear = torch.nn.Linear(4, 3 if point else 1)

        def forward(self, x, patch_h, patch_w):
            assert not torch.is_autocast_enabled("cpu")
            assert x.dtype == torch.float32
            result = self.linear(x).mean(dim=1)[..., None, None]
            result = result.expand(-1, -1, patch_h * 14, patch_w * 14)
            return [result[:, :2], result[:, 2:]] if self.point else [result]

    class Camera(torch.nn.Module):
        def forward(self, x, patch_h, patch_w):
            assert not torch.is_autocast_enabled("cpu")
            assert x.dtype == torch.float32
            result = torch.eye(4).repeat(len(x), 1, 1)
            result[:, :3, 3] = x.mean(1)[:, :3]
            return result

    torch.manual_seed(62)
    model = SimpleNamespace(
        patch_start_idx=1,
        point_decoder=Decoder(4, 4), camera_decoder=Decoder(4, 4),
        metric_decoder=Decoder(4, 4), conf_decoder=Decoder(4, 4),
        metric_token=torch.randn(1, 1, 4), metric_head=torch.nn.Linear(4, 1),
        point_head=ConvHead(True), camera_head=Camera(), conf_head=ConvHead(False),
        _chunked_conv_head=lambda head, features, ph, pw: head(features, ph, pw),
    )
    hidden, positions = torch.randn(4, 3, 4), torch.zeros(4, 3, 2)
    args = hidden, positions, 2, 2, 14, 28, 1, 2
    expected = Pi3X.forward_head(model, *args)
    actual = forward_head(model, *args)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = forward_head(model, *args)
    assert all(value.dtype == torch.float32 for value in mixed.values())
