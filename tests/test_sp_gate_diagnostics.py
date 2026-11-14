"""Gate precision, frame-aligned evidence and legacy checkpoint compatibility."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest
import torch

from fvtr.io.npu_checkpoint import rebuild_cpu
from fvtr.io.artifacts import Publisher
from fvtr.parallel import scene_layout

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from sp_gate_compare import close, strict_fp32, tensor_difference
from sp_gate_trace import ForwardTrace, local_reference


@pytest.fixture(autouse=True)
def restore_math_policy():
    previous = torch.get_float32_matmul_precision()
    yield
    torch.set_float32_matmul_precision(previous)


def test_strict_npu_policy_explicitly_disables_hf32_and_checks_readback(monkeypatch):
    options = {}
    api = SimpleNamespace(
        conv=SimpleNamespace(allow_hf32=True),
        matmul=SimpleNamespace(allow_hf32=True),
        set_option=options.update,
    )
    backend = SimpleNamespace(
        _npu_getOption=lambda name: options.get(name, "").encode()
    )
    monkeypatch.setattr(torch, "npu", api, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(_C=backend))
    policy = strict_fp32(SimpleNamespace(type="npu"))
    assert policy["before"]["conv_allow_hf32"] is True
    assert policy["after"] == dict(
        conv_allow_hf32=False,
        matmul_allow_hf32=False,
        precision_mode="must_keep_origin_dtype",
        matmul_precision="highest",
    )
    api.set_option = lambda value: None
    options.clear()
    with pytest.raises(RuntimeError, match="did not take effect"):
        strict_fp32(SimpleNamespace(type="npu"))


def test_nested_comparison_keeps_original_message_and_failure_statistics():
    expected = dict(values=[torch.tensor([1.0, 2.0, 3.0])])
    actual = dict(values=[torch.tensor([1.0, 2.01, 3.0])])
    report = {}
    with pytest.raises(AssertionError, match="Mismatched elements") as failure:
        close(actual, expected, "outputs", differences=report)
    assert "outputs.values.0" in str(failure.value)
    row = report["outputs.values.0"]
    assert row["mismatched"] == 1 and row["first_flat_index"] == 1
    assert row["max_abs"] == pytest.approx(0.01, abs=1e-6)
    assert row["max_tolerance_ratio"] > 40
    assert not row["passed"]
    close(expected, expected, "outputs", exact=True, differences=report)
    assert report["outputs.values.0"]["passed"]
    close(np.arange(3), np.arange(3), "rng")


def test_nonfinite_and_metadata_failures_remain_failures_with_serializable_evidence():
    row = tensor_difference(torch.tensor([float("nan"), float("inf")]), torch.ones(2))
    assert row["nonfinite"] == row["mismatched"] == 2 and not row["passed"]
    json.dumps(row, allow_nan=False)
    with pytest.raises(AssertionError, match="expected_shape"):
        close(torch.ones(2), torch.ones(3), "shape")
    assert tensor_difference(torch.empty(0), torch.empty(0))["max_abs"] == 0
    assert (
        tensor_difference(torch.tensor([True]), torch.tensor([False]))["mismatched"]
        == 1
    )


def test_trace_selection_keeps_scene_axis_and_every_frame_token_order():
    parallel = scene_layout(2, 1, 2, local_world_size=2)
    full = torch.arange(2 * 4 * 7 * 3).reshape(2, 4, 7, 3)
    selected = full[:, 2:]
    torch.testing.assert_close(local_reference(full, "views", 4, parallel), selected)
    torch.testing.assert_close(
        local_reference(full.flatten(0, 1), "frames", 4, parallel),
        selected.flatten(0, 1),
    )
    torch.testing.assert_close(
        local_reference(full.flatten(1, 2), "sequence", 4, parallel),
        selected.flatten(1, 2),
    )
    assert local_reference(full, "global", 4, parallel) is full
    with pytest.raises(ValueError, match="divide"):
        local_reference(torch.zeros(2, 27, 3), "sequence", 4, parallel)


def test_hooks_capture_once_remove_before_backward_and_identify_first_bad_boundary():
    model = torch.nn.Module()
    model.adapter = torch.nn.Linear(3, 4)
    x = torch.randn(2, 4, 5, 3)
    reference = ForwardTrace(model)
    with reference:
        output = model.adapter(x)
        model.adapter(x + 1)  # A repeated invocation must not replace first evidence.
    torch.testing.assert_close(reference.values["adapter"], output)
    assert not model.adapter._forward_hooks
    parallel = scene_layout(2, 1, 2, local_world_size=2)
    trace = ForwardTrace(model, reference=reference.values, parallel=parallel)
    with trace:
        model.adapter(x[:, 2:] + 0.5)
    report = trace.report()
    assert report["first_outside_tolerance"] == "adapter"
    assert not report["missing_boundaries"] and not report["errors"]
    with ForwardTrace(model):
        model.adapter(x).sum().backward()
    assert not model.adapter._forward_hooks


def test_all_prediction_failures_are_saved_without_claiming_gradient_equivalence(
    tmp_path,
):
    spec = importlib.util.spec_from_file_location(
        "check_sp_gate", SCRIPTS / "check_scene_parallel.py"
    )
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    model = torch.nn.Linear(1, 1)
    parallel = scene_layout(2, 1, 2, local_world_size=2)
    reference = dict(
        prediction=dict(depth=torch.ones(1, 4, 2, 2), pose_enc=torch.ones(1, 4, 9)),
        loss=torch.tensor(1.0),
        metrics={},
        scale=torch.tensor([2.0]),
    )
    actual = dict(
        reference,
        prediction=dict(depth=torch.zeros(1, 2, 2, 2), pose_enc=torch.zeros(1, 2, 9)),
    )
    path = tmp_path / "comparison.json"
    with pytest.raises(AssertionError, match="depth"):
        gate.verify_prediction(
            actual,
            {"result": reference},
            {},
            model,
            parallel,
            path,
            ForwardTrace(model),
        )
    report = json.loads(path.read_text())
    assert report["comparisons"]["depth"]["mismatched"] == 8
    assert report["comparisons"]["pose_enc"]["mismatched"] == 18
    assert report["comparisons"]["loss"]["passed"]
    assert not report["passed"] and not report["gradients_checked"]
    assert report["gradients_check_started"] and report["gradients_completed"]
    assert report["gradients"]["summary"]["tensors_failed"] == 2


@pytest.mark.parametrize(
    "angle",
    [
        "camera_rotation_deg",
        "camera_reference_rotation_deg",
        "camera_nonreference_rotation_deg",
        "camera_relative_rotation_deg",
    ],
)
def test_angle_comparison_has_explicit_degree_units_and_fixed_bound(angle):
    from sp_gate_metrics import compare_metrics

    def angles(value):
        result = {angle: value}
        if angle == "camera_rotation_deg":
            result.update(
                camera_reference_rotation_deg=value,
                camera_nonreference_rotation_deg=value,
            )
        return result

    rows = {}
    assert not compare_metrics(angles(0.1001707673), angles(0.1), rows, views=4)
    assert rows[f"metrics.{angle}"]["unit"] == "degrees"
    assert rows[f"metrics.{angle}"]["atol"] == 0.001
    assert compare_metrics(angles(0.102), angles(0.1), rows, views=4)
    # No suffix-wide relaxation: FOV/quaternion/camera loss remain strict.
    for key in (
        "camera_fov_l1",
        "camera_rotation_quaternion_l1",
        "camera_loss",
        "unknown_deg",
    ):
        assert compare_metrics(
            {key: torch.tensor(0.1001707673)}, {key: torch.tensor(0.1)}, rows
        )
    for value in (float("nan"), float("inf")):
        assert compare_metrics(angles(value), angles(value), rows, views=4)
    assert compare_metrics({angle: 1.0}, {}, rows)


def test_output_failure_does_not_hide_passing_gradients_and_nonfinite_never_defers(
    tmp_path,
):
    spec = importlib.util.spec_from_file_location(
        "metric_gate", SCRIPTS / "check_scene_parallel.py"
    )
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    model = torch.nn.Linear(1, 1)
    gradients = {n: torch.ones_like(p) for n, p in model.named_parameters()}
    for n, p in model.named_parameters():
        p.grad = gradients[n].clone()
    reference = dict(
        prediction={"depth": torch.ones(1, 4, 1, 1), "pose_enc": torch.ones(1, 4, 9)},
        loss=torch.tensor(1.0),
        scale=torch.ones(1),
        metrics={
            name: torch.tensor(0.1)
            for name in (
                "camera_rotation_deg",
                "camera_reference_rotation_deg",
                "camera_nonreference_rotation_deg",
            )
        },
    )
    actual = dict(
        reference,
        prediction={"depth": torch.ones(1, 2, 1, 1), "pose_enc": torch.ones(1, 2, 9)},
        metrics={name: torch.tensor(0.102) for name in reference["metrics"]},
    )

    def run():
        return gate.verify_prediction(
            actual,
            {"result": reference},
            gradients,
            model,
            scene_layout(2, 1, 2, local_world_size=2),
            tmp_path / "report.json",
            ForwardTrace(model),
            defer_failure=True,
        )

    report = run()
    assert (
        not report["passed"]
        and report["gradients_checked"]
        and report["gradients_completed"]
    )
    actual["metrics"]["camera_rotation_deg"].fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="Nonfinite SP"):
        run()


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.int64, torch.bool]
)
def test_legacy_typed_rebuild_is_warning_free_and_preserves_dtype_stride_and_alias(
    dtype,
):
    source = torch.arange(60).to(dtype).reshape(6, 10)[1:5, ::2]
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        rebuilt = rebuild_cpu(
            source._typed_storage(),
            source.storage_offset(),
            source.size(),
            source.stride(),
            False,
            {},
            29,
        )
    assert not [w for w in captured if "TypedStorage" in str(w.message)]
    assert rebuilt.dtype == dtype and rebuilt.stride() == source.stride()
    assert rebuilt.storage_offset() == source.storage_offset()
    assert rebuilt.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
    torch.testing.assert_close(rebuilt, source, rtol=0, atol=0)


def test_legacy_rebuild_still_rejects_unsupported_records():
    source = torch.ones(2)
    with pytest.raises(ValueError, match="CPU-backed"):
        rebuild_cpu(source._typed_storage(), 0, (2,), (1,), False, {}, "bad-format")
    with pytest.raises(ValueError, match="CPU-backed"):
        rebuild_cpu(
            torch.empty(2, device="meta")._typed_storage(), 0, (2,), (1,), False, {}, 29
        )


def test_launcher_publishes_small_gate_evidence_without_disposable_states(tmp_path):
    source = tmp_path / "node0"
    scratch = source / ".checkpoint-cache" / "sp-gate-disposable"
    reports = source / "sp-gate-attempt2"
    scratch.mkdir(parents=True)
    reports.mkdir()
    # The publisher must ignore even an unfinished (unreadable) torch payload.
    (scratch / "reference1.pt").write_bytes(b"still writing model and Adam")
    (reports / "comparison_step1_rank_00000.json").write_text('{"passed": false}')
    destinations = [tmp_path / "primary", tmp_path / "mirror"]
    pub = Publisher(source, [str(path) for path in destinations])
    pub.publish()
    for path in destinations:
        assert (path / reports.name / "comparison_step1_rank_00000.json").is_file()
        assert not list(path.rglob("*.pt"))
