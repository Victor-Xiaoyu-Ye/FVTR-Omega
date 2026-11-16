"""MapAnything offline identity, view ordering and camera/depth conventions."""

import hashlib
import json

import pytest
import torch

from fvtr.paper_eval import mapanything_adapter as adapter


def quaternion_rotation(q):
    # Fixture poses are identity or 180 degrees around z, in upstream XYZW order.
    expected = q.new_tensor([[0, 0, 0, 1], [0, 0, 1, 0]])
    assert torch.equal(q, expected[: q.shape[0]])
    r = torch.eye(3).expand(q.shape[0], 3, 3).clone()
    if len(q) > 1:
        r[1, 0, 0] = r[1, 1, 1] = -1
    return r


def recover_intrinsics(rays):
    assert rays.dtype == torch.float32
    b, h, w, _ = rays.shape
    k = torch.eye(3).repeat(b, 1, 1)
    k[:, 0, 0], k[:, 1, 1] = w, h
    return k


class RawNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.ones(()))

    def forward(self, views, **options):
        self.received = views, options
        result = []
        for i, view in enumerate(views):
            b, _, h, w = view["img"].shape
            points = torch.full((b, h, w, 3), 100.0)
            points[..., 2] = 2 + i
            result.append(
                {
                    "pts3d_cam": points,
                    "ray_directions": torch.ones_like(points),
                    "depth_along_ray": torch.full((b, h, w, 1), 999.0),
                    "cam_trans": torch.tensor([[1.0, 2, 3]]).expand(b, 3),
                    "cam_quats": torch.tensor([[0.0, 0, 0, 1], [0, 0, 1, 0]])[:b],
                    "metric_scaling_factor": torch.full((b, 1), 5.0),
                    "conf": torch.zeros(b, h, w),
                    "non_ambiguous_mask": torch.zeros(b, h, w),
                }
            )
        return result


def model(network=None, **options):
    return adapter.MapAnythingAdapter(
        network=network or RawNetwork(),
        geometry_helpers=(recover_intrinsics, quaternion_rotation),
        **options,
    )


def test_rgb_only_native_shape_view_order_and_fixed_head_batch():
    stub = RawNetwork()
    net = model(stub)
    images = torch.zeros(2, 3, 3, 28, 42)
    images[:, 1] = 0.5
    original = images.clone()
    out = net(images)
    views, options = stub.received
    assert torch.equal(images, original)
    assert not net.training and not stub.training
    assert not any(p.requires_grad for p in net.parameters())
    assert len(views) == 3
    assert all(set(view) == {"img", "data_norm_type"} for view in views)
    assert views[1]["data_norm_type"] == ["dinov2", "dinov2"]
    assert views[0]["img"][0, 0, 0, 0].item() == pytest.approx(-0.485 / 0.229)
    assert views[1]["img"][0, 0, 0, 0].item() == pytest.approx((0.5 - 0.485) / 0.229)
    assert options == {"memory_efficient_inference": True, "minibatch_size": 1}
    assert out["depth"].shape == (2, 3, 28, 42)
    assert out["patch_tokens_per_view"] == 6
    assert torch.equal(out["depth"][0, :, 0, 0], torch.tensor([2.0, 3, 4]))


def test_z_depth_not_range_or_double_metric_scale_and_c2w_is_inverted():
    out = model()(torch.zeros(2, 1, 3, 14, 14))
    assert (out["depth"] == 2).all()  # Neither range=999 nor scale applied twice.
    expected = torch.tensor([[-1.0, -2, -3], [1, 2, -3]])
    assert torch.equal(out["extrinsics"][:, 0, :3, 3], expected)
    assert torch.equal(
        out["extrinsics"][1, 0, :3, :3], torch.diag(torch.tensor([-1.0, -1, 1]))
    )
    # Zero upstream masks/confidences do not remove any predicted geometry.
    assert set(out) == {"depth", "intrinsics", "extrinsics", "patch_tokens_per_view"}


def test_explicit_batched_heads_do_not_trigger_adaptive_memory_queries():
    net = model(head_batch_size=None)
    net(torch.zeros(1, 1, 3, 14, 14))
    assert net.network.received[1] == {
        "memory_efficient_inference": False,
        "minibatch_size": None,
    }


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_dense_head_batch_is_rejected(value):
    with pytest.raises(ValueError, match="head_batch_size"):
        model(head_batch_size=value)


def test_hidden_resize_or_empty_views_are_rejected():
    net = model()
    for shape in [(1, 2, 3, 28, 40), (1, 0, 3, 28, 42), (1, 2, 28, 42)]:
        with pytest.raises(ValueError, match="patch14"):
            net(torch.zeros(shape))

    class ResizingNetwork(RawNetwork):
        def forward(self, *args, **kwargs):
            outputs = super().forward(*args, **kwargs)
            outputs[0]["pts3d_cam"] = outputs[0]["pts3d_cam"][:, :7]
            return outputs

    with pytest.raises(ValueError, match="pts3d_cam shape differs"):
        model(ResizingNetwork())(torch.zeros(1, 1, 3, 14, 14))


def test_local_hub_never_requests_weights_or_remote_source_and_restores(
    monkeypatch, tmp_path
):
    calls = []
    original = lambda *args, **kwargs: calls.append((args, kwargs))
    monkeypatch.setattr(torch.hub, "load", original)
    with adapter._local_dino_hub(tmp_path):
        torch.hub.load("facebookresearch/dinov2", "dinov2_vitg14", pretrained=False)
        with pytest.raises(ValueError, match="Unexpected"):
            torch.hub.load("facebookresearch/dinov2", "dinov2_vitg14", pretrained=True)
        with pytest.raises(ValueError, match="Unexpected"):
            torch.hub.load("other/repo", "dinov2_vitg14", pretrained=False)
    assert torch.hub.load is original
    assert calls == [
        ((str(tmp_path), "dinov2_vitg14"), {"source": "local", "pretrained": False})
    ]


def test_bundle_identity_checks_weights_and_all_python_sources(tmp_path, monkeypatch):
    for filename, constant in (
        ("model.safetensors", "WEIGHTS_SHA256"),
        ("config.json", "CONFIG_SHA256"),
    ):
        payload = b"fixture-only"
        (tmp_path / filename).write_bytes(payload)
        monkeypatch.setattr(adapter, constant, hashlib.sha256(payload).hexdigest())
    source = tmp_path / "source"
    source.mkdir()
    (source / "fixture.py").write_bytes(b"pass\n")
    data = {"fixture.py": hashlib.sha256(b"pass\n").hexdigest()}
    digest = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setattr(adapter, "SOURCE_DIGESTS", {"source": digest})
    assert adapter.verify_bundle(tmp_path)["model_revision"] == adapter.MODEL_REVISION
    (source / "extra.py").write_text("pass")
    with pytest.raises(ValueError, match="source inventory"):
        adapter.verify_bundle(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA256"):
        adapter.verify_bundle(tmp_path)
