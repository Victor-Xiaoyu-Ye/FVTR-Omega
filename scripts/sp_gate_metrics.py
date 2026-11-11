"""Diagnostic degree units are explicit; losses and pose tensors keep their rules."""

import torch

from sp_gate_compare import close, tensor_difference
from sp_gate_policy import ANGLE_POLICY


def compare_metrics(actual, expected, rows):
    errors = []
    if actual.keys() != expected.keys():
        errors.append("metrics: keys differ")
    for key in expected.keys() & actual.keys():
        name = f"metrics.{key}"
        try:
            if key in ANGLE_POLICY["metrics"]:
                row = tensor_difference(
                    torch.as_tensor(actual[key]),
                    torch.as_tensor(expected[key]),
                    rtol=ANGLE_POLICY["rtol"],
                    atol=ANGLE_POLICY["atol"],
                )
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
            errors.append(str(exc))
    return errors
