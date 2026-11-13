import json

import numpy as np
import pytest
import torch
from PIL import Image

from fvtr.paper_eval.da3_adapter import (
    DA3Adapter,
    load_shared_state_strict,
    verify_bundle,
)
from fvtr.paper_eval.metrics import (
    cloud_metrics,
    evaluate_geometry,
    pose_auc,
    pose_metrics,
)
from fvtr.paper_eval.previews import write_preview
from fvtr.paper_eval.transforms import content_target, crop_prediction, prepare_batch


def fixture(views=2, height=8, width=12):
    k = (
        torch.tensor([[10.0, 0, 5.5], [0, 10.0, 3.5], [0, 0, 1.0]])
        .expand(1, views, 3, 3)
        .clone()
    )
    c2w = torch.eye(4).expand(1, views, 4, 4).clone()
    c2w[0, :, 0, 3] = torch.arange(views) * 0.1
    return {
        "images": torch.full((1, views, 3, height, width), 0.5),
        "depth": torch.ones((1, views, height, width)) * 2,
        "valid": torch.ones((1, views, height, width), dtype=torch.bool),
        "intrinsics": k,
        "camera_to_world": c2w,
        "content_rect": torch.tensor([[0, 0, height, width]]),
    }


def prediction(target, scale=1.0):
    camera = target["camera_to_world"].clone()
    camera[..., :3, 3] /= scale
    return {
        "depth": target["depth"] / scale,
        "intrinsics": target["intrinsics"].clone(),
        "extrinsics": torch.linalg.inv(camera),
    }


def test_resize_padding_intrinsics_and_invalid_nearest():
    batch = fixture()
    batch["valid"][..., 0:2, 0:2] = False
    batch["depth"][..., 0:2, 0:2] = 0
    padded, spec = prepare_batch(batch, [4, 6], 4)
    target = content_target(padded, spec)
    assert padded["images"].shape == (1, 2, 3, 4, 8)
    assert not padded["valid"][..., 0].any()
    assert not target["valid"][..., 0, 0].any()
    assert torch.all(target["depth"][target["valid"]] == 2)
    assert target["intrinsics"][0, 0, 0, 0] == 5
    assert target["intrinsics"][0, 0, 0, 2] == 2.5
    assert target["intrinsics"][0, 0, 1, 2] == 1.5
    # Half-pixel coordinate mapping preserves rays, not integer-centre scaling.
    old_x = (torch.arange(6) + 0.5) * 2 - 0.5
    assert torch.allclose((old_x - 5.5) / 10, (torch.arange(6) - 2.5) / 5)


def test_model_padding_does_not_change_quality_target():
    batch = fixture()
    contents = []
    for multiple in (14, 16, 64):
        padded, spec = prepare_batch(batch, [6, 9], multiple)
        contents.append(content_target(padded, spec))
        pred = crop_prediction(prediction(padded), spec)
        assert torch.equal(pred["intrinsics"], contents[-1]["intrinsics"])
    for key in ("images", "depth", "valid", "intrinsics"):
        assert torch.equal(contents[0][key], contents[1][key])
        assert torch.equal(contents[0][key], contents[2][key])


def test_shared_scale_and_first_camera_gauge(tmp_path):
    batch = fixture()
    pred = prediction(batch, scale=3.0)
    # Rigidly transform the predicted world's gauge. It must not affect scores.
    gauge = torch.eye(4)
    gauge[:3, 3] = torch.tensor([5.0, -2.0, 7.0])
    pred["extrinsics"] = pred["extrinsics"] @ torch.linalg.inv(gauge)
    score = evaluate_geometry(pred, batch)
    assert score["prediction_to_metric_scale"] == pytest.approx(3)
    assert score["depth_absrel"] == pytest.approx(0, abs=1e-6)
    assert score["cloud_chamfer_m"] == pytest.approx(0, abs=2e-6)
    assert score["pose_auc_5"] == pytest.approx(1)
    metadata = write_preview(tmp_path, pred, batch, score)
    assert metadata["points"] > 0
    assert (tmp_path / "depth_comparison.png").stat().st_size > 0
    assert (tmp_path / "prediction.ply").stat().st_size > 100


def test_no_per_frame_scale_or_camera_cheating():
    batch = fixture()
    pred = prediction(batch)
    pred["depth"][:, 0] *= 2
    score = evaluate_geometry(pred, batch)
    assert score["depth_absrel"] > 0.1
    pred = prediction(batch)
    pred["extrinsics"][:, 1, 0, 3] = 0.1  # reversed baseline
    score = evaluate_geometry(pred, batch)
    assert score["camera_translation_direction_deg"] == pytest.approx(180)
    assert score["pose_auc_20"] == 0


def test_invalid_prediction_not_silently_masked():
    batch = fixture()
    pred = prediction(batch)
    pred["depth"][0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite and positive"):
        evaluate_geometry(pred, batch)


def test_cloud_distances_and_thresholds():
    gt = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    score = cloud_metrics(gt + np.array([0, 0.03, 0]), gt)
    assert score["cloud_chamfer_m"] == pytest.approx(0.03)
    assert score["cloud_accuracy_m"] == pytest.approx(0.03)
    assert score["cloud_fscore_1cm"] == 0
    assert score["cloud_fscore_5cm"] == 1


def test_auc_and_degenerate_pose():
    assert pose_auc([0, 5, 10, 20], 10) == pytest.approx(0.375)
    assert pose_auc([], 10) is None
    camera = np.tile(np.eye(4), (2, 1, 1))
    score = pose_metrics(camera, camera)
    assert score["pose_pairs"] == 1
    assert score["pose_static_pairs_excluded"] == 1
    assert score["camera_translation_direction_deg"] is None
    camera[1, 0, 3] = 0.1
    pred = camera.copy()
    pred[1, 0, 3] = 0
    assert pose_metrics(pred, camera)["camera_translation_direction_deg"] == 180


class Stub(torch.nn.Module):
    def forward(self, images, **kwargs):
        self.received = images, kwargs
        b, v, _, h, w = images.shape
        return {
            "depth": torch.ones(b, v, h, w),
            "intrinsics": torch.eye(3).expand(b, v, 3, 3),
            "extrinsics": torch.eye(4).expand(b, v, 4, 4),
        }


def test_da3_no_hidden_resize_pose_conditioning_or_cuda_amp():
    stub = Stub()
    adapter = DA3Adapter(network=stub)
    images = torch.zeros(1, 2, 3, 28, 42)
    out = adapter(images)
    received, kwargs = stub.received
    assert received.shape == images.shape
    assert received[0, 0, 0, 0, 0] == pytest.approx(-0.485 / 0.229)
    assert kwargs["extrinsics"] is None and kwargs["intrinsics"] is None
    assert kwargs["ref_view_strategy"] == "first"
    assert out["depth"].shape == (1, 2, 28, 42)
    assert out["patch_tokens_per_view"] == 6
    with pytest.raises(ValueError, match="patch14"):
        adapter(torch.zeros(1, 2, 3, 28, 40))


def test_unpinned_da3_bundle_rejected(tmp_path):
    (tmp_path / "da3_bundle.json").write_text(json.dumps({"schema": "unknown"}))
    with pytest.raises(ValueError, match="identity"):
        verify_bundle(tmp_path)


def test_shared_safetensors_aliases_are_exact_not_missing_key_exceptions():
    model = torch.nn.Module()
    model.a = torch.nn.LayerNorm(2)
    model.b = model.a
    state = {"a.weight": torch.tensor([2.0, 3.0]), "a.bias": torch.tensor([4.0, 5.0])}
    load_shared_state_strict(model, state)
    assert torch.equal(model.b.weight, state["a.weight"])
    with pytest.raises(ValueError, match="non-shared"):
        load_shared_state_strict(model, {"a.weight": torch.zeros(2)})
    with pytest.raises(RuntimeError, match="Unexpected"):
        load_shared_state_strict(model, dict(state, unrelated=torch.zeros(2)))


def test_prediction_preview_does_not_inherit_gt_validity_boundaries(tmp_path):
    batch = fixture()
    batch["valid"][..., 0, 0] = False
    batch.update(
        scene_id=["scene-a"],
        frame_ids=[("f0",), ("f1",)],
        sample_index=torch.tensor([3]),
    )
    pred = prediction(batch)
    score = evaluate_geometry(pred, batch)
    metadata = write_preview(tmp_path, pred, batch, score)
    montage = np.asarray(Image.open(tmp_path / "depth_comparison.png"))
    assert montage[32, 12].sum() == 0  # GT invalid
    assert montage[32, 24].sum() > 0  # prediction has no GT silhouette
    assert metadata["sample_index"] == [3]
    assert metadata["frame_ids"] == [["f0"], ["f1"]]
