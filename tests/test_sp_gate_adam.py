"""Near-zero Adam amplification is explained, not ignored or clipped away."""

import copy
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from sp_gate_adam import _inherited, capture_update
from sp_gate_backward import compare_gradients
from sp_gate_policy import ATOL, RTOL

spec = importlib.util.spec_from_file_location(
    "adam_gate", SCRIPTS / "check_scene_parallel.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def pair():
    models = [
        torch.nn.ParameterDict({"p": torch.nn.Parameter(torch.zeros(1024, 128))})
        for _ in range(2)
    ]
    optimizers = [torch.optim.AdamW(model.parameters(), lr=1e-4) for model in models]
    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 / (1 + s * 0.1))
        for opt in optimizers
    ]
    return models, optimizers, schedulers


def update(
    models,
    optimizers,
    schedulers,
    values=(-6.5774181506412544e-9, -3.760544095748958e-9),
):
    previous = {
        name: {k: v.detach().clone() for k, v in model.state_dict().items()}
        for name, model in zip(("actual", "reference"), models)
    }
    raw = []
    for model, value in zip(models, values):
        grad = torch.full_like(model["p"], 0.01)
        grad.flatten()[62767] = value
        model["p"].grad = grad
        raw.append(grad)
    report = compare_gradients(models[0], {"p": raw[1]})
    assert report["passed"]
    used = []
    for model, opt, scheduler in zip(models, optimizers, schedulers):
        used.append(capture_update(opt, model["p"].grad.norm(), 100.0))
        opt.step()
        scheduler.step()
        opt.zero_grad(set_to_none=True)
    expected = dict(
        model=models[1].state_dict(),
        optimizer=optimizers[1].state_dict(),
        scheduler=schedulers[1].state_dict(),
        update=used[1],
    )
    return previous, report, used[0], expected


def verify(
    models, optimizers, schedulers, previous, gradients, used, expected, history=None
):
    return gate.verify_state(
        models[0],
        optimizers[0],
        schedulers[0],
        expected,
        update=used,
        previous=lambda: previous,
        gradients=gradients,
        defer_failure=True,
        history=history,
    )


def test_observed_first_step_values_and_second_step_are_replayed_from_own_history():
    models, optimizers, schedulers = pair()
    for step in (1, 2):
        previous, gradients, used, expected = update(models, optimizers, schedulers)
        if step == 1:
            assert float(models[0]["p"].detach().flatten()[62767]) == pytest.approx(
                3.967697557527572e-5
            )
            assert float(models[1]["p"].detach().flatten()[62767]) == pytest.approx(
                2.7328454962116666e-5
            )
        report = verify(
            models, optimizers, schedulers, previous, gradients, used, expected
        )
        assert report["passed"]
        row = report["comparisons"]["model.p"]
        assert row["strict_passed"] is False
        proof = row["adam_epsilon"]
        assert proof["passed"] and proof["coordinates_checked"] == 1
        assert proof["actual_replay"]["max_abs"] < 1e-10
        assert proof["max_corrected_rms_gradient_over_epsilon"] < 1


@pytest.mark.parametrize(
    "damage",
    ["coordinate", "whole_tensor", "moment", "lr", "failed_gradient", "previous"],
)
def test_update_explanation_cannot_accept_corruption_or_missing_premises(damage):
    models, optimizers, schedulers = pair()
    previous, gradients, used, expected = update(models, optimizers, schedulers)
    if damage == "coordinate":
        with torch.no_grad():
            models[0]["p"].flatten()[62767].add_(2e-5)
    elif damage == "whole_tensor":
        with torch.no_grad():
            models[0]["p"].add_(2e-5)
    elif damage == "moment":
        optimizers[0].state[models[0]["p"]]["exp_avg"].flatten()[62767] += 1e-6
    elif damage == "lr":
        used = copy.deepcopy(used)
        used["param_groups"][0]["lr"] *= 2
    elif damage == "failed_gradient":
        gradients["tensors"]["p"]["passed"] = False
    else:
        previous["actual"]["p"].flatten()[62767] += 1e-4
    assert not verify(
        models, optimizers, schedulers, previous, gradients, used, expected
    )["passed"]


def test_missing_history_keeps_original_strict_failure():
    models, optimizers, schedulers = pair()
    _, gradients, used, expected = update(models, optimizers, schedulers)
    report = gate.verify_state(
        models[0],
        optimizers[0],
        schedulers[0],
        expected,
        update=used,
        gradients=gradients,
        defer_failure=True,
    )
    assert (
        not report["passed"] and "adam_epsilon" not in report["comparisons"]["model.p"]
    )


def test_not_epsilon_dominated_is_rejected_even_with_consistent_adam_and_small_norm():
    models, optimizers, schedulers = pair()
    previous, gradients, used, expected = update(
        models, optimizers, schedulers, (-2e-8, -1e-8)
    )
    report = verify(models, optimizers, schedulers, previous, gradients, used, expected)
    assert not report["passed"]
    proof = report["comparisons"]["model.p"]["adam_epsilon"]
    assert proof["parameter_difference"]["norm_passed"]
    assert "not epsilon dominated" in proof["reason"]


def test_previous_states_are_sha_checked_and_the_shared_initial_file_is_loaded_once(
    tmp_path, monkeypatch
):
    path = tmp_path / "initial.pt"
    torch.save({"p": torch.ones(2)}, path)
    digest = gate.sha256(path)
    original = gate.load_trusted_cpu
    calls = []

    def load(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(gate, "load_trusted_cpu", load)
    sources = {k: (path, digest, False) for k in ("actual", "reference")}
    previous = gate.previous_models(sources)
    assert calls == [path] and previous["actual"] is previous["reference"]
    del previous  # Windows cannot overwrite an mmap-backed file while it is live.
    torch.save({"p": torch.zeros(2)}, path)
    with pytest.raises(ValueError, match="Previous diagnostic state bytes changed"):
        gate.previous_models(sources)


def test_inherited_epsilon_difference_requires_small_new_increment_and_replay():
    models, optimizers, schedulers = pair()
    first = update(models, optimizers, schedulers)
    history = verify(models, optimizers, schedulers, *first)
    assert history["passed"]
    second = update(models, optimizers, schedulers, (-1.4e-4, -1.4e-4))
    assert not verify(models, optimizers, schedulers, *second)["passed"]
    report = verify(models, optimizers, schedulers, *second, history=history)
    assert report["passed"]
    row = report["comparisons"]["model.p"]
    assert row["acceptance"] == "bounded_inherited_replay"
    proof = row["adam_epsilon"]
    assert proof["max_corrected_rms_gradient_over_epsilon"] > 1000
    assert proof["inherited_coordinates"] == 1
    assert proof["history"]["previous_step"] == 1
    assert proof["history"]["increment"]["passed"]
    assert proof["actual_replay"]["passed"] and proof["reference_replay"]["passed"]


@pytest.mark.parametrize(
    "damage",
    [
        "failed_history",
        "stale_history",
        "policy",
        "missing_parameter_history",
        "growing_increment",
        "moment",
        "previous",
        "lr",
        "gradient",
    ],
)
def test_inherited_drift_is_not_a_general_state_exemption(damage):
    models, optimizers, schedulers = pair()
    history = verify(
        models, optimizers, schedulers, *update(models, optimizers, schedulers)
    )
    second = update(models, optimizers, schedulers, (-1.4e-4, -1.4e-4))
    previous, gradients, used, expected = second
    if damage == "failed_history":
        history["passed"] = False
    elif damage == "stale_history":
        history["comparisons"]["model.p"]["adam_epsilon"]["step"] = 0
    elif damage == "policy":
        history["adam_policy"] = {}
    elif damage == "missing_parameter_history":
        history["comparisons"] = {}
    elif damage == "growing_increment":
        with torch.no_grad():
            models[0]["p"].flatten()[62767].add_(1e-7)
    elif damage == "moment":
        optimizers[0].state[models[0]["p"]]["exp_avg"].flatten()[62767] += 1e-6
    elif damage == "previous":
        previous["actual"]["p"].flatten()[62767] += 1e-4
    elif damage == "lr":
        used["param_groups"][0]["lr"] *= 2
    else:
        gradients["tensors"]["p"]["passed"] = False
    assert not verify(models, optimizers, schedulers, *second, history=history)[
        "passed"
    ]


def test_prior_explanation_does_not_cover_a_new_outlier_coordinate():
    # A previously equal coordinate cannot inherit a tensor-level exception.
    old_reference = torch.zeros(2, dtype=torch.float64)
    old_actual = torch.tensor([2e-5, 0.0], dtype=torch.float64)
    reference = torch.full((2,), 0.2, dtype=torch.float64)
    actual = reference + torch.tensor([2e-5, 2e-5], dtype=torch.float64)
    mask, report = _inherited(
        actual,
        reference,
        (old_actual, old_reference),
        torch.arange(2),
        {"lr": 1e-4, "weight_decay": 0.0},
        {
            "passed": True,
            "acceptance": "bounded_epsilon_replay",
            "adam_epsilon": {"passed": True, "step": 1},
        },
        2,
    )
    assert report["increment"]["passed"]
    assert mask.tolist() == [True, False]


def test_history_eligibility_uses_exactly_the_previous_comparison_dtype():
    old_r = torch.logspace(-6, 2, 100)
    old_a = old_r + ATOL + RTOL * old_r
    mask, _ = _inherited(
        old_a.double() + 0.2,
        old_r.double() + 0.2,
        (old_a, old_r),
        torch.arange(100),
        {"lr": 1e-4, "weight_decay": 0.0},
        {
            "passed": True,
            "acceptance": "bounded_epsilon_replay",
            "adam_epsilon": {"passed": True, "step": 1},
        },
        2,
    )
    assert torch.equal(mask, ~torch.isclose(old_a, old_r, rtol=RTOL, atol=ATOL))
