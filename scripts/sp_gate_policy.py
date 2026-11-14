"""Versioned disposable SP gate policy, safe to import in CPU launch helpers."""

RTOL, ATOL = 1e-4, 1e-5
GATE_SCHEMA = "fvtr-scene-parallel-gate-v6"
COMPARISON_POLICY = {
    "schema": "fvtr-sp-common-state-and-trajectory-v1",
    "common_state_steps": [1, 2],
    "trajectory_steps": [1, 2],
    "common_state_restore": "exact_model_optimizer_scheduler_rng",
    "trajectory_gradients": "per_tensor_rms_required_linf_diagnostic",
    "requires_both_arms": True,
}
ANGLE_POLICY = {
    "schema": "fvtr-sp-angle-metrics-v2",
    "unit": "degrees",
    "rtol": 0.0,
    "atol": 1e-3,
    "window_rotation": "(atan2_reference_mean+(views-1)*atan2_nonreference_mean)/views",
    "legacy_acos": "diagnostic_only_finite_required",
    "metrics": [
        "camera_rotation_deg",
        "camera_reference_rotation_deg",
        "camera_nonreference_rotation_deg",
        "camera_relative_rotation_deg",
    ],
}
GRADIENT_POLICY = {
    "schema": "fvtr-fp32-gradient-comparison-v3",
    "acceptance": "per_tensor_rms_and_linf",
    "rtol": 1e-3,
    "atol": 1e-5,
    "max_relative_l2_per_tensor": 1e-3,
    "rms_atol": 1e-8,
    "linf_reference": "reference_tensor_linf",
    "elementwise_role": "diagnostic_only",
    "elementwise_reference_floor": "reference_tensor_rms",
    "zero_reference": "bounded_absolute_rms",
    "missing_or_nonfinite": "reject",
}
ADAM_POLICY = {
    "schema": "fvtr-adam-epsilon-comparison-v2",
    "max_corrected_rms_gradient_over_epsilon": 1.0,
    "parameter_rtol_l2": 1e-3,
    "parameter_rms_atol": 1e-9,
    "replay_rtol": 1e-6,
    "replay_atol": 1e-10,
    "requires_gradient_pass": True,
    "requires_both_previous_parameter_states": True,
    "inherited_increment_rtol": 1e-4,
    "inherited_increment_atol": 1e-9,
    "requires_accepted_previous_step": True,
}


def complete_comparison_receipt(check):
    """CPU launcher must reject legacy/partial evidence, even if marked passed."""
    arms = check.get("arms", {})
    common, trajectory = arms.get("common_state", {}), arms.get("trajectory", {})
    restores = common.get("exact_predecessor_restores", [])
    return (
        check.get("updates") == 2
        and check.get("gradient_policy") == GRADIENT_POLICY
        and check.get("adam_policy") == ADAM_POLICY
        and check.get("comparison_policy") == COMPARISON_POLICY
        and check.get("angle_policy") == ANGLE_POLICY
        and common.get("passed") is True
        and common.get("steps") == [1, 2]
        and common.get("shared_step1") is True
        and trajectory.get("passed") is True
        and trajectory.get("steps") == [1, 2]
        and trajectory.get("exact_save_restore") is True
        and len(restores) == 2
        and all(
            item.get("passed") is True
            and item.get("exact") is True
            and item.get("components") == ["model", "optimizer", "scheduler", "rng"]
            and isinstance(item.get("sha256"), str)
            and len(item["sha256"]) == 64
            and all(c in "0123456789abcdef" for c in item["sha256"])
            for item in restores
        )
    )
