"""Explain bounded near-epsilon Adam drift without changing any device update.

An isolated coordinate with a gradient on the scale of Adam's epsilon can have a
large relative parameter difference even after gradient equivalence passes. This
is not a general state-tolerance fallback: every old failing coordinate must be
epsilon dominated, both observed updates must replay from their own previous
weights/moments, and the entire parameter tensor must satisfy a norm budget.
"""

import torch

from sp_gate_backward import vector_difference
from sp_gate_compare import tensor_difference
from sp_gate_policy import ADAM_POLICY, ATOL, RTOL


def capture_update(optimizer, norm, clip):
    # Save the LR actually USED, before scheduler.step changes it. Integer param
    # IDs match optimizer.state_dict; no device tensors or gradient copies live here.
    groups = optimizer.state_dict()["param_groups"]
    return dict(
        param_groups=groups, gradient_norm=float(norm), gradient_clip=float(clip)
    )


def _values(tensor, indices):
    return tensor.detach().cpu().reshape(-1)[indices].double()


def _replay(previous, state, group, indices):
    step = int(state["step"])
    if step < 1 or group["amsgrad"] or group["maximize"]:
        raise ValueError("Unsupported Adam replay policy")
    beta1, beta2 = group["betas"]
    first = _values(state["exp_avg"], indices) / (1 - beta1**step)
    rms = (_values(state["exp_avg_sq"], indices) / (1 - beta2**step)).sqrt()
    before = _values(previous, indices)
    after = before * (1 - group["lr"] * group["weight_decay"])
    after = after - group["lr"] * first / (rms + group["eps"])
    return after, rms / group["eps"]


def _explain(actual, reference, actual_state, reference_state, group, previous):
    vector = vector_difference(
        actual,
        reference,
        norm_rtol=ADAM_POLICY["parameter_rtol_l2"],
        rms_atol=ADAM_POLICY["parameter_rms_atol"],
    )
    report = dict(passed=False, parameter_difference=vector)
    if not vector["norm_passed"]:
        return dict(report, reason="Parameter tensor exceeds norm budget")
    indices = (
        (~torch.isclose(actual, reference, rtol=RTOL, atol=ATOL))
        .flatten()
        .nonzero()
        .flatten()
    )
    if int(actual_state["step"]) != int(reference_state["step"]):
        return dict(report, reason="Adam steps differ")
    predictions, ratios = [], []
    for old, state in zip(previous, (actual_state, reference_state)):
        pred, ratio = _replay(old, state, group, indices)
        predictions.append(pred)
        ratios.append(ratio)
    max_ratio = float(torch.maximum(*ratios).max())
    report.update(
        coordinates=indices[:8].tolist(),
        coordinates_checked=indices.numel(),
        max_corrected_rms_gradient_over_epsilon=max_ratio,
        used_lr=group["lr"],
        epsilon=group["eps"],
    )
    if not max_ratio <= ADAM_POLICY["max_corrected_rms_gradient_over_epsilon"]:
        return dict(
            report, reason="At least one failing coordinate is not epsilon dominated"
        )
    checks = []
    for observed, replayed in zip((actual, reference), predictions):
        checks.append(
            tensor_difference(
                _values(observed, indices),
                replayed,
                rtol=ADAM_POLICY["replay_rtol"],
                atol=ADAM_POLICY["replay_atol"],
            )
        )
    report["actual_replay"], report["reference_replay"] = checks
    passed = all(check["passed"] and check["nonfinite"] == 0 for check in checks)
    return dict(
        report,
        passed=passed,
        reason="Bounded epsilon-sensitive update"
        if passed
        else "Adam update replay differs",
    )


def explain_state_differences(
    model, optimizer, expected, update, previous_models, gradients, rows
):
    """Only amend evidenced trainable-parameter rows; never moments/buffers/RNG."""
    if update is None or previous_models is None or gradients is None:
        return
    if update["param_groups"] != expected.get("update", {}).get("param_groups"):
        return
    by_identity = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    states = optimizer.state_dict()["state"]
    parameters = {}
    for current, used in zip(optimizer.param_groups, update["param_groups"]):
        for p, index in zip(current["params"], used["params"]):
            parameters[by_identity[id(p)]] = (p, index, used)
    previous = None
    for name, row in rows.items():
        if row["passed"] or not name.startswith("model.") or row.get("nonfinite"):
            continue
        parameter_name = name.removeprefix("model.")
        if parameter_name not in parameters or "expected_shape" in row:
            continue
        if not gradients.get("tensors", {}).get(parameter_name, {}).get("passed"):
            continue
        if previous is None:
            previous = previous_models()
        p, index, group = parameters[parameter_name]
        try:
            report = _explain(
                p.detach().cpu(),
                expected["model"][parameter_name],
                states[index],
                expected["optimizer"]["state"][index],
                group,
                (
                    previous["actual"][parameter_name],
                    previous["reference"][parameter_name],
                ),
            )
        except (ValueError, KeyError) as exc:
            report = dict(passed=False, reason=str(exc))
        row["adam_epsilon"] = report
        row["strict_passed"] = False
        row["acceptance"] = "bounded_epsilon_replay" if report["passed"] else "rejected"
        row["passed"] = report["passed"]
