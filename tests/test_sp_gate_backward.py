"""Full-model FP32 acceptance must retain sensitivity to SP algebra mistakes."""

import importlib.util
import json
from pathlib import Path
import sys

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from sp_gate_backward import (
    compare_gradients,
    compare_state_tree,
    require_step_reports,
    require_trajectory_reports,
    require_gate_reports,
)
from sp_gate_compare import close


def model_and_grads(expected, actual):
    model = torch.nn.ParameterDict(
        {name: torch.nn.Parameter(value.clone()) for name, value in expected.items()}
    )
    for name, value in actual.items():
        model[name].grad = value.clone()
    return model


def test_small_fp32_drift_has_bounded_vector_error_beyond_old_elementwise_rule():
    # Same magnitude as the reported stem discrepancy, NOT the unavailable real
    # gradient tensor. Both the RMS and infinity-norm budgets must still pass.
    ref = torch.full((96, 1, 3, 3), -0.9849543571472168)
    actual = ref.clone()
    actual.flatten()[549] = -0.9851312637329102
    with pytest.raises(AssertionError):
        close(actual, ref, "legacy-gradient")
    report = compare_gradients(
        model_and_grads({"stem": ref}, {"stem": actual}), {"stem": ref}
    )
    assert report["passed"]
    assert report["summary"]["max_relative_l2"] < 1e-5
    assert report["tensors"]["stem"]["cosine_similarity"] > 0.999999


@pytest.mark.parametrize(
    "mutation", [lambda g: g * 2, lambda g: g * 0.5, lambda g: -g, lambda g: g.flip(0)]
)
def test_scale_sign_and_frame_order_errors_are_rejected(mutation):
    ref = torch.tensor([0.1, -0.8, 0.2, 1.3])
    report = compare_gradients(
        model_and_grads({"p": ref}, {"p": mutation(ref)}), {"p": ref}
    )
    assert not report["passed"]


def test_relative_norm_catches_small_but_systematically_wrong_gradients():
    ref = torch.full((100,), 1e-6)
    actual = 2 * ref
    # Absolute elementwise tolerance alone would hide a missing SP factor here.
    report = compare_gradients(model_and_grads({"p": ref}, {"p": actual}), {"p": ref})
    assert report["tensors"]["p"]["elementwise_passed"]
    assert not report["passed"] and report["summary"]["max_relative_l2"] == 1


def test_single_corruption_cannot_hide_in_a_large_tensor_norm():
    ref = torch.ones(100_000)
    actual = ref.clone()
    actual[0] += 0.01
    report = compare_gradients(model_and_grads({"p": ref}, {"p": actual}), {"p": ref})
    assert report["tensors"]["p"]["norm_passed"]
    assert not report["tensors"]["p"]["linf_passed"]
    assert not report["passed"]


def test_all_bad_parameters_and_missing_gradients_are_reported_without_short_circuit():
    ref = {name: torch.ones(3) for name in ("a", "b", "c")}
    report = compare_gradients(
        model_and_grads(ref, {"a": ref["a"] * 2, "b": ref["b"] * 3}), ref
    )
    assert report["summary"]["tensors_failed"] == 3
    assert report["summary"]["failed_names"] == ["a", "b", "c"]


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 1e-6])
def test_zero_reference_does_not_accept_meaningful_gradient_or_nonfinite(bad):
    ref = torch.zeros(3)
    actual = torch.full_like(ref, bad)
    report = compare_gradients(model_and_grads({"p": ref}, {"p": actual}), {"p": ref})
    assert not report["passed"]
    json.dumps(report, allow_nan=False)


def test_null_gradient_has_an_absolute_rms_budget():
    ref = torch.zeros(64)
    actual = torch.linspace(-2e-10, 2e-10, 64)
    report = compare_gradients(model_and_grads({"p": ref}, {"p": actual}), {"p": ref})
    assert report["passed"]
    row = report["tensors"]["p"]
    assert row["relative_l2"] is None and row["norm_tolerance_ratio"] < 0.1


def test_cancellation_coordinate_is_scaled_by_reference_tensor_rms():
    ref = torch.full((1_000,), 0.008)
    actual = ref.clone()
    ref[0], actual[0] = -0.00018744170665740967, -0.00017636269330978394
    with pytest.raises(AssertionError):
        close(actual, ref, "old-elementwise")
    report = compare_gradients(model_and_grads({"p": ref}, {"p": actual}), {"p": ref})
    assert report["passed"]
    actual[0] += 1e-3
    assert not compare_gradients(
        model_and_grads({"p": ref}, {"p": actual}), {"p": ref}
    )["passed"]


def test_small_coordinate_outlier_stays_visible_when_both_tensor_norms_pass():
    # Synthetic heterogeneous tensor, not the unavailable full NPU gradient.
    # The two values reproduce the second reported QKV cancellation coordinate.
    ref = torch.full((1024, 32), 0.006)
    ref[0, 0], ref[15, 20] = 0.08, -0.005448684096336365
    actual = ref.clone()
    actual[15, 20] = -0.005478799343109131
    report = compare_gradients(model_and_grads({"p": ref}, {"p": actual}), {"p": ref})
    row = report["tensors"]["p"]
    assert report["passed"] and row["norm_passed"] and row["linf_passed"]
    assert not row["elementwise_passed"] and row["mismatched"] == 1
    assert report["summary"]["elementwise_tensors_outside"] == 1
    assert report["summary"]["tensors_failed"] == 0
    # Same coordinate genuinely corrupted: a large norm cannot hide this spike.
    actual[15, 20] += 1e-3
    assert not compare_gradients(
        model_and_grads({"p": ref}, {"p": actual}), {"p": ref}
    )["passed"]


def test_rms_rejects_distributed_error_even_when_largest_reference_is_large():
    ref = torch.ones(100_000)
    ref[0] = 100
    actual = ref + 0.005
    report = compare_gradients(model_and_grads({"p": ref}, {"p": actual}), {"p": ref})
    row = report["tensors"]["p"]
    assert row["linf_passed"] and not row["norm_passed"] and not report["passed"]


@pytest.mark.parametrize("kind", ["shape", "dtype"])
def test_gradient_norm_policy_rejects_incompatible_tensor(kind):
    ref = torch.ones(4)
    parameter = torch.ones(2, 2) if kind == "shape" else ref.double()
    model = model_and_grads({"p": parameter}, {"p": parameter})
    assert not compare_gradients(model, {"p": ref})["passed"]


def test_real_omega_shared_key_bias_is_a_softmax_null_direction():
    import fvtr.losses  # register the pinned vendor path
    from vggt_omega.models.layers.attention import SelfAttention

    torch.manual_seed(911)
    layer = SelfAttention(32, num_heads=4, use_qk_norm=True).double()
    x = torch.randn(2, 19, 32, dtype=torch.float64)
    output = layer(x, rope=None)
    output.square().mean().backward()
    assert layer.k_norm.bias.grad.abs().max() < 1e-14
    assert layer.q_norm.weight.grad.norm() > 1e-5
    with torch.no_grad():
        layer.k_norm.bias.add_(torch.randn(8, dtype=torch.float64))
    torch.testing.assert_close(output, layer(x, rope=None), atol=1e-14, rtol=1e-14)


def test_equal_infinities_are_not_valid_gradients_or_optimizer_states():
    inf = torch.tensor([float("inf")])
    report = compare_gradients(model_and_grads({"p": inf}, {"p": inf}), {"p": inf})
    assert not report["passed"]
    rows = {}
    compare_state_tree(inf, inf, "moment", rows)
    assert not rows["moment"]["passed"]


def test_optimizer_and_parameter_failures_keep_all_paths_and_exact_scheduler():
    rows = {}
    reference = {"model": torch.ones(2), "optimizer": {"exp_avg": torch.ones(2)}}
    actual = {"model": torch.zeros(2), "optimizer": {"exp_avg": torch.zeros(2)}}
    compare_state_tree(actual, reference, "state", rows)
    assert set(rows) == {"state.model", "state.optimizer.exp_avg"}
    assert all(not row["passed"] for row in rows.values())
    compare_state_tree(
        {"last_epoch": 1}, {"last_epoch": 2}, "scheduler", rows, exact=True
    )
    assert not rows["scheduler.last_epoch"]["passed"]
    with pytest.raises(AssertionError, match="gradient.*Adam"):
        require_step_reports(
            {"passed": False, "error": "gradient"}, {"passed": False, "error": "Adam"}
        )


def test_state_diagnostics_can_be_written_before_collective_rejection(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "backward_gate", SCRIPTS / "check_scene_parallel.py"
    )
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    expected = dict(
        model={n: p.detach().clone() + 1 for n, p in model.named_parameters()},
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
    )
    path = tmp_path / "state.json"
    report = gate.verify_state(
        model, optimizer, scheduler, expected, report_path=path, defer_failure=True
    )
    assert not report["passed"] and report["tensors_failed"] == 2
    assert json.loads(path.read_text())["comparisons"]["model.bias"]["passed"] is False
    with pytest.raises(AssertionError, match="model/Adam/scheduler"):
        require_step_reports({"passed": True}, report)
    gate.require_finite_state(report)  # Finite differences can collect the next step.
    with pytest.raises(FloatingPointError, match="Nonfinite diagnostic update"):
        gate.require_finite_state({"comparisons": {"model.p": {"nonfinite": 1}}})


@pytest.mark.parametrize("bad_step", [0, 1])
def test_complete_trajectory_rejects_either_step_after_collecting_both(bad_step):
    reports = [({"passed": True}, {"passed": True}) for _ in range(2)]
    require_trajectory_reports(reports)
    reports[bad_step][0].update(passed=False, error="injected finite gradient error")
    with pytest.raises(AssertionError, match=f"step{bad_step + 1}: injected"):
        require_trajectory_reports(reports)


def test_different_state_trajectory_keeps_rms_but_records_local_linf_outliers():
    ref = torch.ones(100_000)
    actual = ref.clone()
    actual[0] += 0.01
    model = model_and_grads({"p": ref}, {"p": actual})
    assert not compare_gradients(model, {"p": ref})["passed"]
    report = compare_gradients(model, {"p": ref}, same_state=False)
    assert report["passed"] and report["state_relation"] == "trajectory"
    assert report["summary"]["linf_tensors_outside"] == 1
    assert not report["tensors"]["p"]["same_state_budget_passed"]
    model["p"].grad.mul_(2)
    assert not compare_gradients(model, {"p": ref}, same_state=False)["passed"]


@pytest.mark.parametrize("bad_arm", [0, 1])
def test_both_arms_and_both_steps_are_mandatory(bad_arm):
    arms = [[({"passed": True}, {"passed": True}) for _ in range(2)] for _ in range(2)]
    require_gate_reports(*arms)
    arms[bad_arm][1][0].update(passed=False, error="injected")
    with pytest.raises(AssertionError, match="step2: injected"):
        require_gate_reports(*arms)
    arms[bad_arm].pop()
    with pytest.raises(AssertionError, match="incomplete two-step"):
        require_gate_reports(*arms)
