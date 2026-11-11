"""Bounded full-model backward comparison; never changes training computation.

FP32 batched kernels and distributed reductions need not use the same summation
order. A separate, fixed gradient budget is not a diagnosis of the underlying
error. From a common predecessor every trainable tensor must satisfy BOTH RMS and
infinity-norm budgets. The separate continuous trajectory retains per-tensor RMS;
its Linf is diagnostic because its predecessor parameters may already differ.
Elementwise cancellation outliers remain visible but do not independently veto a
bounded whole-tensor comparison. Outputs, Adam updates and small algebra fixtures
retain their own checks. No threshold is fitted at runtime.
"""

import math

import torch

from sp_gate_compare import close, tensor_difference
from sp_gate_policy import COMPARISON_POLICY, GRADIENT_POLICY


def vector_difference(actual, expected, *, norm_rtol=None, rms_atol=None):
    """CPU FP64 statistics in bounded chunks, including cancellation directions."""
    actual, expected = actual.reshape(-1), expected.reshape(-1)
    aa = ee = dd = ae = 0.0
    reference_linf = error_linf = 0.0
    for start in range(0, actual.numel(), 1 << 20):
        a = actual[start : start + (1 << 20)].double()
        e = expected[start : start + (1 << 20)].double()
        d = a - e
        aa += float(torch.dot(a, a))
        ee += float(torch.dot(e, e))
        dd += float(torch.dot(d, d))
        ae += float(torch.dot(a, e))
        reference_linf = max(reference_linf, float(e.abs().max()))
        error_linf = max(error_linf, float(d.abs().max()))
    an, en, dn = math.sqrt(aa), math.sqrt(ee), math.sqrt(dd)
    size = max(actual.numel(), 1)
    norm_rtol = (
        GRADIENT_POLICY["max_relative_l2_per_tensor"]
        if norm_rtol is None
        else norm_rtol
    )
    rms_atol = GRADIENT_POLICY["rms_atol"] if rms_atol is None else rms_atol
    limit = norm_rtol * en + rms_atol * math.sqrt(size)
    return dict(
        actual_l2=an,
        reference_l2=en,
        error_l2=dn,
        reference_linf=reference_linf,
        error_linf=error_linf,
        relative_l2=dn / en if en else (0.0 if dn == 0 else None),
        cosine_similarity=max(-1.0, min(1.0, ae / (an * en))) if an and en else None,
        reference_rms=en / math.sqrt(size),
        error_rms=dn / math.sqrt(size),
        rms_limit=limit / math.sqrt(size),
        norm_tolerance_ratio=dn / limit if limit else (0.0 if dn == 0 else None),
        norm_passed=dn <= limit,
    )


def compare_gradients(model, expected, *, same_state=True):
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
        vector = {}
        if (
            actual.shape == reference.shape
            and actual.dtype == reference.dtype
            and bool(torch.isfinite(actual).all())
            and bool(torch.isfinite(reference).all())
        ):
            vector = vector_difference(actual, reference)
        row = tensor_difference(
            actual,
            reference,
            rtol=GRADIENT_POLICY["rtol"],
            atol=GRADIENT_POLICY["atol"],
            reference_floor=vector.get("reference_rms", 0.0),
        )
        row["elementwise_passed"] = row["passed"]
        row["passed"] = False  # Shape/dtype/nonfinite or missing evidence rejects.
        if vector:
            row.update(vector)
            linf_limit = (
                GRADIENT_POLICY["atol"]
                + GRADIENT_POLICY["rtol"] * vector["reference_linf"]
            )
            row.update(
                linf_limit=linf_limit,
                linf_tolerance_ratio=vector["error_linf"] / linf_limit,
                linf_passed=vector["error_linf"] <= linf_limit,
            )
            row["same_state_budget_passed"] = row["norm_passed"] and row["linf_passed"]
            row["passed"] = row["norm_passed"] and (
                row["linf_passed"] or not same_state
            )
        rows[name] = row
    failed = [name for name, row in rows.items() if not row["passed"]]
    relative = [
        r["relative_l2"] for r in rows.values() if r.get("relative_l2") is not None
    ]
    return dict(
        passed=not failed and bool(rows),
        policy=dict(GRADIENT_POLICY),
        state_relation="common_state" if same_state else "trajectory",
        trajectory_policy=None if same_state else dict(COMPARISON_POLICY),
        tensors=rows,
        summary=dict(
            tensors_checked=len(rows),
            tensors_failed=len(failed),
            failed_names=failed,
            elements=sum(r.get("elements", 0) for r in rows.values()),
            elementwise_mismatched=sum(r.get("mismatched", 0) for r in rows.values()),
            elementwise_tensors_outside=sum(
                not r.get("elementwise_passed", False) for r in rows.values()
            ),
            linf_tensors_outside=sum(
                r.get("linf_passed") is False for r in rows.values()
            ),
            nonfinite=sum(r.get("nonfinite", 0) for r in rows.values()),
            max_relative_l2=max(relative, default=None),
            max_norm_tolerance_ratio=max(
                (
                    r["norm_tolerance_ratio"]
                    for r in rows.values()
                    if r.get("norm_tolerance_ratio") is not None
                ),
                default=None,
            ),
            max_linf_tolerance_ratio=max(
                (
                    r["linf_tolerance_ratio"]
                    for r in rows.values()
                    if "linf_tolerance_ratio" in r
                ),
                default=None,
            ),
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


def require_trajectory_reports(reports):
    """Reject after both disposable finite updates have produced their evidence."""
    errors = []
    for step, (prediction, state) in enumerate(reports, start=1):
        try:
            require_step_reports(prediction, state)
        except AssertionError as exc:
            errors.append(f"step{step}: {exc}")
    if errors:
        raise AssertionError("; ".join(errors))


def require_gate_reports(common_state, trajectory):
    errors = []
    for name, reports in (("common_state", common_state), ("trajectory", trajectory)):
        if len(reports) != 2:
            errors.append(f"{name}: incomplete two-step evidence")
            continue
        try:
            require_trajectory_reports(reports)
        except AssertionError as exc:
            errors.append(f"{name}: {exc}")
    if errors:
        raise AssertionError("; ".join(errors))
