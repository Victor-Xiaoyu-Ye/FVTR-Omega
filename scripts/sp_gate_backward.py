"""Bounded full-model backward comparison; never changes training computation.

FP32 batched kernels and distributed reductions need not use the same summation
order. A separate, fixed gradient budget is not a diagnosis of the underlying
error. Every trainable tensor must satisfy BOTH elementwise and relative-L2
limits. Small algebra fixtures, outputs and Adam/state checks retain their old
tolerances. There is no device-specific bypass or threshold fitted at runtime.
"""

import math

import torch

from sp_gate_compare import close, tensor_difference
from sp_gate_policy import GRADIENT_POLICY


def vector_difference(actual, expected):
    """CPU FP64 statistics in bounded chunks, including cancellation directions."""
    actual, expected = actual.reshape(-1), expected.reshape(-1)
    aa = ee = dd = ae = 0.0
    for start in range(0, actual.numel(), 1 << 20):
        a = actual[start : start + (1 << 20)].double()
        e = expected[start : start + (1 << 20)].double()
        d = a - e
        aa += float(torch.dot(a, a))
        ee += float(torch.dot(e, e))
        dd += float(torch.dot(d, d))
        ae += float(torch.dot(a, e))
    an, en, dn = math.sqrt(aa), math.sqrt(ee), math.sqrt(dd)
    return dict(
        actual_l2=an,
        reference_l2=en,
        error_l2=dn,
        relative_l2=dn / en if en else (0.0 if dn == 0 else None),
        cosine_similarity=max(-1.0, min(1.0, ae / (an * en))) if an and en else None,
        norm_passed=dn <= GRADIENT_POLICY["max_relative_l2_per_tensor"] * en,
    )


def compare_gradients(model, expected):
    """Visit every parameter even after a mismatch; keep only JSON statistics."""
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    rows = {}
    for name in sorted(parameters.keys() | expected.keys()):
        parameter, reference = parameters.get(name), expected.get(name)
        if parameter is None or reference is None or parameter.grad is None:
            rows[name] = dict(
                passed=False, error="Missing parameter/reference/gradient"
            )
            continue
        actual, reference = parameter.grad.detach().cpu(), reference.detach().cpu()
        row = tensor_difference(
            actual,
            reference,
            rtol=GRADIENT_POLICY["rtol"],
            atol=GRADIENT_POLICY["atol"],
        )
        row["elementwise_passed"] = row["passed"]
        if row.get("nonfinite"):
            row["passed"] = False
        if "expected_shape" not in row and not row["nonfinite"]:
            row.update(vector_difference(actual, reference))
            row["passed"] = row["passed"] and row["norm_passed"]
        rows[name] = row
    failed = [name for name, row in rows.items() if not row["passed"]]
    relative = [
        r["relative_l2"] for r in rows.values() if r.get("relative_l2") is not None
    ]
    return dict(
        passed=not failed and bool(rows),
        policy=dict(GRADIENT_POLICY),
        tensors=rows,
        summary=dict(
            tensors_checked=len(rows),
            tensors_failed=len(failed),
            failed_names=failed,
            elements=sum(r.get("elements", 0) for r in rows.values()),
            elementwise_mismatched=sum(r.get("mismatched", 0) for r in rows.values()),
            nonfinite=sum(r.get("nonfinite", 0) for r in rows.values()),
            max_relative_l2=max(relative, default=None),
        ),
    )


def compare_state_tree(actual, expected, name, rows, *, exact=False):
    """Collect all state failures instead of stopping at the next Adam tensor."""
    if torch.is_tensor(expected):
        if not torch.is_tensor(actual):
            rows[name] = dict(passed=False, error="Tensor type differs")
        else:
            rows[name] = tensor_difference(actual, expected, exact=exact)
            if rows[name].get("nonfinite"):
                rows[name]["passed"] = False
    elif isinstance(expected, dict) and isinstance(actual, dict):
        if actual.keys() != expected.keys():
            rows[name] = dict(passed=False, error="Dictionary keys differ")
        for key in expected.keys() & actual.keys():
            compare_state_tree(
                actual[key], expected[key], f"{name}.{key}", rows, exact=exact
            )
    elif isinstance(expected, (tuple, list)) and isinstance(actual, (tuple, list)):
        if len(actual) != len(expected):
            rows[name] = dict(passed=False, error="Sequence lengths differ")
        for i, (a, e) in enumerate(zip(actual, expected)):
            compare_state_tree(a, e, f"{name}.{i}", rows, exact=exact)
    else:
        try:
            close(actual, expected, name, exact=exact)
        except (AssertionError, AttributeError, TypeError) as exc:
            rows[name] = dict(passed=False, error=str(exc))


def require_step_reports(prediction, state):
    """Reject the entire step after its finite backward AND update are observed."""
    errors = []
    if not prediction["passed"]:
        errors.append(prediction.get("error", "Output/gradient comparison failed"))
    if not state["passed"]:
        errors.append(state["error"])
    if errors:
        raise AssertionError("; ".join(errors))
