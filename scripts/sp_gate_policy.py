"""Versioned disposable SP gate policy, safe to import in CPU launch helpers."""

RTOL, ATOL = 1e-4, 1e-5
GATE_SCHEMA = "fvtr-scene-parallel-gate-v4"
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
    "schema": "fvtr-adam-epsilon-comparison-v1",
    "max_corrected_rms_gradient_over_epsilon": 1.0,
    "parameter_rtol_l2": 1e-3,
    "parameter_rms_atol": 1e-9,
    "replay_rtol": 1e-6,
    "replay_atol": 1e-10,
    "requires_gradient_pass": True,
    "requires_both_previous_parameter_states": True,
}
