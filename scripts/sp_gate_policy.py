"""Versioned disposable SP gate policy, safe to import in CPU launch helpers."""

RTOL, ATOL = 1e-4, 1e-5
GATE_SCHEMA = "fvtr-scene-parallel-gate-v2"
GRADIENT_POLICY = {
    "schema": "fvtr-fp32-gradient-comparison-v1",
    "rtol": 1e-3,
    "atol": 1e-5,
    "max_relative_l2_per_tensor": 1e-3,
    "zero_reference": "exact_zero",
    "missing_or_nonfinite": "reject",
}
