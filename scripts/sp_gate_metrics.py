"""Diagnostic degree units are explicit; losses and pose tensors keep their rules."""

import torch

from sp_gate_compare import close, tensor_difference
from sp_gate_policy import ANGLE_POLICY


def _stable_window_angle(metrics, views):
    # pose_diagnostics already uses sign-aligned atan2 on the same predictions
    # and GT, with global frames gathered for SP. Recombine its two disjoint
    # means rather than evaluate the ill-conditioned FP32 acos a second time.
    if type(views) is not int or views < 2:
        raise AssertionError("Stable window rotation requires an integer views >= 2")
    values = []
    for key in ("camera_reference_rotation_deg", "camera_nonreference_rotation_deg"):
        if key not in metrics:
            raise AssertionError(f"Stable window rotation requires {key}")
        value = torch.as_tensor(metrics[key]).detach().cpu()
        if value.ndim != 0:
            raise AssertionError(f"Stable window rotation requires scalar {key}")
        values.append(value.double())
    return (values[0] + (views - 1) * values[1]) / views


def _angle_comparison(key, actual, expected, views):
    options = dict(rtol=ANGLE_POLICY["rtol"], atol=ANGLE_POLICY["atol"])
    raw_actual, raw_expected = (
        torch.as_tensor(actual[key]),
        torch.as_tensor(expected[key]),
    )
    if raw_actual.ndim != 0 or raw_expected.ndim != 0:
        raise AssertionError(f"Angle metric requires scalars: {key}")
    legacy = tensor_difference(raw_actual, raw_expected, **options)
    if key != "camera_rotation_deg":
        return legacy
    a, b = _stable_window_angle(actual, views), _stable_window_angle(expected, views)
    row = tensor_difference(a, b, **options)
    legacy.update(
        role="diagnostic_only",
        computation="2_acos_abs_dot_fp32",
        actual_value=float(raw_actual) if torch.isfinite(raw_actual) else None,
        expected_value=float(raw_expected) if torch.isfinite(raw_expected) else None,
    )
    row.update(
        legacy_acos=legacy,
        actual_value=float(a) if torch.isfinite(a) else None,
        expected_value=float(b) if torch.isfinite(b) else None,
        aggregation_views=views,
        computation=ANGLE_POLICY["window_rotation"],
    )
    # Nonfinite legacy output remains fatal, even if the stable diagnostic is
    # finite. This changes only conditioning of the angle, never hides NaNs.
    row["nonfinite"] += legacy.get("nonfinite", 0)
    row["passed"] = row["passed"] and not row["nonfinite"]
    if raw_actual.dtype != raw_expected.dtype:
        row.update(passed=False, error="Legacy angle dtypes differ")
    return row


def compare_metrics(actual, expected, rows, *, views=None):
    errors = []
    if actual.keys() != expected.keys():
        errors.append("metrics: keys differ")
    for key in sorted(expected.keys() & actual.keys()):
        name = f"metrics.{key}"
        rows.pop(name, None)
        try:
            if key in ANGLE_POLICY["metrics"]:
                row = _angle_comparison(key, actual, expected, views)
                row.update(unit="degrees", policy=ANGLE_POLICY["schema"])
                row["passed"] = row["passed"] and not row.get("nonfinite")
                rows[name] = row
                if not row["passed"]:
                    raise AssertionError(f"{name}: {row}")
            else:
                close(actual[key], expected[key], name, differences=rows)
                if rows.get(name, {}).get("nonfinite"):
                    raise AssertionError(f"{name}: nonfinite metric")
        except AssertionError as exc:
            rows.setdefault(name, dict(passed=False, error=str(exc)))
            errors.append(str(exc))
    return errors
