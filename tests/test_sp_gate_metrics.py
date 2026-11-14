"""Stable rotation acceptance must not inherit FP32 acos conditioning."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from fvtr.pose_metrics import pose_diagnostics, rotation_degrees

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sp_gate_metrics import compare_metrics


def angles(reference, nonreference, legacy=9.5):
    return {
        "camera_rotation_deg": torch.tensor(legacy),
        "camera_reference_rotation_deg": torch.tensor(reference),
        "camera_nonreference_rotation_deg": torch.tensor(nonreference),
    }


def pose_angles(prediction, target):
    pred_pose = torch.zeros(*prediction.shape[:-1], 9)
    gt_pose = torch.zeros_like(pred_pose)
    pred_pose[..., 3:7], gt_pose[..., 3:7] = prediction, target
    result = pose_diagnostics(pred_pose, gt_pose)
    qp, qt = F.normalize(prediction, dim=-1), F.normalize(target, dim=-1)
    result["camera_rotation_deg"] = (
        2 * torch.acos((qp * qt).sum(-1).abs().clamp(0, 1)) * 180 / torch.pi
    ).mean()
    return result


def test_near_identity_fp32_acos_false_alarm_uses_stable_pose_evidence():
    # Fixed FP32 vectors: tiny component changes amplify acos rounding error.
    target = [-0.7823039889, 0.1810429841, 0.1288103461, 0.5819207430]
    first = [-0.7819843888, 0.1809872091, 0.1291730553, 0.5822873116]
    second = [-0.7819844484, 0.1809871346, 0.1291732043, 0.5822871923]
    gt = torch.tensor([[target] * 4])
    expected_pose = gt.clone()
    actual_pose = gt.clone()
    expected_pose[:, 0] = torch.tensor(first)
    actual_pose[:, 0] = torch.tensor(second)
    expected, actual = pose_angles(expected_pose, gt), pose_angles(actual_pose, gt)
    assert abs(actual["camera_rotation_deg"] - expected["camera_rotation_deg"]) > 0.001
    rows = {}
    assert not compare_metrics(actual, expected, rows, views=4)
    row = rows["metrics.camera_rotation_deg"]
    assert row["passed"] and not row["legacy_acos"]["passed"]
    assert row["aggregation_views"] == 4
    direct = rotation_degrees(actual_pose, gt).mean().item()
    assert row["actual_value"] == pytest.approx(direct, abs=1e-9)
    assert abs(row["actual_value"] - row["expected_value"]) < 1e-5


@pytest.mark.parametrize("views", [2, 4, 8, 16])
def test_reference_and_nonreference_weights_reproduce_full_window_mean(views):
    torch.manual_seed(237)
    predicted = F.normalize(torch.randn(3, views, 4), dim=-1)
    target = F.normalize(torch.randn(3, views, 4), dim=-1)
    values = pose_angles(predicted, target)
    rows = {}
    assert not compare_metrics(values, values, rows, views=views)
    assert rows["metrics.camera_rotation_deg"]["actual_value"] == pytest.approx(
        rotation_degrees(predicted, target).mean().item(), abs=2e-5
    )


def test_unequal_reference_nonreference_means_are_not_averaged_equally():
    values = angles(2.0, 10.0)
    rows = {}
    assert not compare_metrics(values, values, rows, views=4)
    assert rows["metrics.camera_rotation_deg"]["actual_value"] == 8.0
    assert rows["metrics.camera_rotation_deg"]["expected_value"] == 8.0


def test_real_pose_change_fails_even_when_legacy_acos_is_identical():
    rows = {}
    errors = compare_metrics(angles(2.0, 10.01), angles(2.0, 10.0), rows, views=4)
    assert errors
    row = rows["metrics.camera_rotation_deg"]
    assert not row["passed"] and row["legacy_acos"]["passed"]
    assert row["atol"] == 0.001 and row["rtol"] == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("side", ["actual", "expected"])
@pytest.mark.parametrize(
    "name",
    [
        "camera_rotation_deg",
        "camera_reference_rotation_deg",
        "camera_nonreference_rotation_deg",
    ],
)
def test_nonfinite_legacy_or_stable_components_always_reject(value, side, name):
    actual, expected = angles(2.0, 10.0), angles(2.0, 10.0)
    (actual if side == "actual" else expected)[name] = torch.tensor(value)
    rows = {}
    assert compare_metrics(actual, expected, rows, views=4)
    row = rows["metrics.camera_rotation_deg"]
    assert not row["passed"] and row.get("nonfinite", 0) > 0


@pytest.mark.parametrize("views", [None, 0, 1, -1, True, 4.0, "4"])
def test_missing_or_invalid_view_count_rejects(views):
    values, rows = angles(2.0, 10.0), {}
    assert compare_metrics(values, values, rows, views=views)
    assert not rows["metrics.camera_rotation_deg"]["passed"]


@pytest.mark.parametrize("side", ["actual", "expected"])
@pytest.mark.parametrize(
    "name", ["camera_reference_rotation_deg", "camera_nonreference_rotation_deg"]
)
def test_missing_stable_component_is_not_a_fallback_to_legacy(side, name):
    actual, expected = angles(2.0, 10.0), angles(2.0, 10.0)
    del (actual if side == "actual" else expected)[name]
    rows = {}
    assert compare_metrics(actual, expected, rows, views=4)
    assert not rows["metrics.camera_rotation_deg"]["passed"]


def test_antipodal_quaternions_describe_the_same_stable_rotation():
    torch.manual_seed(91)
    target = F.normalize(torch.randn(2, 4, 4), dim=-1)
    positive, negative = pose_angles(target, target), pose_angles(-target, target)
    rows = {}
    assert not compare_metrics(positive, negative, rows, views=4)
    assert rows["metrics.camera_rotation_deg"]["actual_value"] == 0
    assert rows["metrics.camera_rotation_deg"]["expected_value"] == 0


@pytest.mark.parametrize(
    "key",
    [
        "camera_rotation_deg",
        "camera_reference_rotation_deg",
        "camera_nonreference_rotation_deg",
    ],
)
def test_vector_metrics_cannot_masquerade_as_window_means(key):
    actual, expected = angles(2.0, 10.0), angles(2.0, 10.0)
    actual[key] = torch.ones(4)
    rows = {}
    assert compare_metrics(actual, expected, rows, views=4)
    assert not rows["metrics.camera_rotation_deg"]["passed"]
