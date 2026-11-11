"""Explain bounded near-epsilon Adam drift without changing any device update.

An isolated coordinate with a gradient on the scale of Adam's epsilon can have a
large relative parameter difference even after gradient equivalence passes. This
is not a general state-tolerance fallback: failing coordinates must be epsilon
dominated or inherit an accepted prior explanation with a bounded new increment.
Both observed updates must replay from their own previous weights/moments, and
the entire parameter tensor must satisfy a norm budget.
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


def _inherited(actual, reference, previous, indices, group, history, step):
    proof = (history or {}).get("adam_epsilon", {})
    if not (
        (history or {}).get("passed") is True
        and history.get("acceptance")
        in ("bounded_epsilon_replay", "bounded_inherited_replay")
        and proof.get("passed") is True
        and proof.get("step") == step - 1
    ):
        return torch.zeros(indices.numel(), dtype=torch.bool), {"eligible": False}
    a, r = _values(actual, indices), _values(reference, indices)
    old_a, old_r = (_values(value, indices) for value in previous)
    decay = 1 - group["lr"] * group["weight_decay"]
    inc_a, inc_r = a - decay * old_a, r - decay * old_r
    # Eligibility must match the previous gate's original-dtype comparison;
    # FP64 is only for increment/replay arithmetic, not redefining old outliers.
    prior_outlier = ~torch.isclose(
        old_a.to(previous[0].dtype), old_r.to(previous[1].dtype), rtol=RTOL, atol=ATOL
    )
    bounded = torch.isclose(
        inc_a,
        inc_r,
        rtol=ADAM_POLICY["inherited_increment_rtol"],
        atol=ADAM_POLICY["inherited_increment_atol"],
    )
    return prior_outlier & bounded, dict(
        eligible=True,
        previous_step=proof["step"],
        previous_difference=(old_a - old_r)[:8].tolist(),
        current_difference=(a - r)[:8].tolist(),
        increment_difference=(inc_a - inc_r)[:8].tolist(),
        increment=tensor_difference(
            inc_a,
            inc_r,
            rtol=ADAM_POLICY["inherited_increment_rtol"],
            atol=ADAM_POLICY["inherited_increment_atol"],
        ),
    )


def _explain(
    actual, reference, actual_state, reference_state, group, previous, history=None
):
    vector = vector_difference(
        actual,
        reference,
        norm_rtol=ADAM_POLICY["parameter_rtol_l2"],
        rms_atol=ADAM_POLICY["parameter_rms_atol"],
    )
    step = int(actual_state["step"])
    report = dict(passed=False, step=step, parameter_difference=vector)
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
    ratio = torch.maximum(*ratios)
    max_ratio = float(ratio.max())
    report.update(
        coordinates=indices[:8].tolist(),
        coordinates_checked=indices.numel(),
        max_corrected_rms_gradient_over_epsilon=max_ratio,
        used_lr=group["lr"],
        epsilon=group["eps"],
    )
    near_epsilon = ratio <= ADAM_POLICY["max_corrected_rms_gradient_over_epsilon"]
    inherited, history_report = _inherited(
        actual, reference, previous, indices, group, history, step
    )
    report["history"] = history_report
    report["inherited_coordinates"] = int((inherited & ~near_epsilon).sum())
    if not bool((near_epsilon | inherited).all()):
        return dict(
            report,
            reason="At least one failing coordinate is not epsilon dominated or bounded by accepted history",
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
        reason=(
            "Bounded inherited update"
            if report["inherited_coordinates"]
            else "Bounded epsilon-sensitive update"
        )
        if passed
        else "Adam update replay differs",
    )


def explain_state_differences(
    model, optimizer, expected, update, previous_models, gradients, rows, history=None
):
    """Only amend evidenced trainable-parameter rows; never moments/buffers/RNG."""
    if update is None or previous_models is None or gradients is None:
        return
    if update["param_groups"] != expected.get("update", {}).get("param_groups"):
        return
    accepted_history = (
        history.get("comparisons", {})
        if history
        and history.get("passed") is True
        and history.get("adam_policy") == ADAM_POLICY
        else {}
    )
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
                accepted_history.get(name),
            )
        except (ValueError, KeyError) as exc:
            report = dict(passed=False, reason=str(exc))
        row["adam_epsilon"] = report
        row["strict_passed"] = False
        row["acceptance"] = (
            (
                "bounded_inherited_replay"
                if report.get("inherited_coordinates")
                else "bounded_epsilon_replay"
            )
            if report["passed"]
            else "rejected"
        )
        row["passed"] = report["passed"]
