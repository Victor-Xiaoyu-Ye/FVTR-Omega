"""Explicit validation shapes and promotion metrics, preserving legacy protocols."""

import copy

VIEW_COUNTS = (1, 2, 4, 8, 16)


def evaluation_data(data, spec):
    overrides = spec.get("data_override", {})
    if set(overrides) - {"manifest", "window_policy"}:
        raise ValueError(
            "Evaluation overrides may only select a sealed manifest/window policy"
        )
    return dict(data, **overrides, views=spec["views"])


def protocol_version(config):
    version = config.get("evaluation", {}).get("protocol_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("Unsupported evaluation protocol_version")
    return version


def evaluation_at_steps(config):
    """Optional extra validation steps do not alter the periodic cadence."""
    steps = config.get("evaluation", {}).get("at_steps", [])
    if not isinstance(steps, list) or any(
        type(step) is not int or not 0 < step <= config["train"]["steps"]
        for step in steps
    ):
        raise ValueError(
            "evaluation.at_steps must be positive integer steps within the run"
        )
    if len(set(steps)) != len(steps):
        raise ValueError("evaluation.at_steps must contain unique steps")
    return tuple(steps)


def evaluation_specs(config, *, scheduled=True):
    """Resolve validation shapes; only training requires an explicit cadence.

    Independent measurement runs each protocol once. Its historical configurations
    can omit ``every``, while supplied invalid cadences are still rejected.
    """
    evaluation, data = config.get("evaluation", {}), config["data"]
    version = protocol_version(config)
    views = data["views"]
    if version == 2 and (type(views) is not int or views not in VIEW_COUNTS):
        raise ValueError("Evaluation views must be one of 1, 2, 4, 8, 16")
    if views == 1 and (
        config["train"].get("pose_metrics") or evaluation.get("pose_selection")
    ):
        raise ValueError(
            "Single-frame validation cannot use relative pose metrics/selection"
        )
    result = [
        dict(
            name=f"{views}v",
            phase="val",
            views=views,
            windows=evaluation.get("windows"),
            every=config["train"].get("eval_every", 1),
        )
    ]
    seen = {result[0]["name"]}
    for extra in evaluation.get("additional", []):
        name, count = extra.get("name"), extra.get("views")
        every = extra.get("every", None if scheduled else 1)
        if version == 1:
            if name != "8v" or count != 8 or len(result) != 1:
                raise ValueError(
                    "Only one explicitly scheduled 8v evaluation is supported"
                )
        elif type(count) is not int or count not in VIEW_COUNTS or name != f"{count}v":
            raise ValueError("Evaluation name must match a supported view count")
        if (
            name in seen
            or type(every) is not int
            or every < 1
            or not extra.get("windows")
        ):
            raise ValueError("Duplicate or invalid scheduled evaluation protocol")
        seen.add(name)
        result.append(dict(extra, every=every, phase="val_" + name))
    return result


def config_for_evaluation(config, spec, *, primary=False):
    """Single-view probes never manufacture relative-pose measurements."""
    result = copy.deepcopy(config)
    result["data"] = evaluation_data(result["data"], spec)
    if not primary:
        result["evaluation"] = {
            key: value
            for key, value in config.get("evaluation", {}).items()
            if key
            in (
                "protocol_version",
                "detail_metrics",
                "synchronized_errors",
                "preview_sample_indices",
                "refinement_diagnostics",
                "consolidate_windows",
                "at_steps",
            )
        }
        result["evaluation"].update(
            label=spec["name"], preview_views=4, scene_preview=True
        )
    result["evaluation"].pop("additional", None)
    if spec["views"] == 1:
        result["train"]["pose_metrics"] = False
        result["evaluation"].pop("pose_selection", None)
    return result


def quality_metrics(train, views):
    result = ["depth_absrel"]
    if train.get("pose_metrics", False) and views >= 2:
        result.append("camera_relative_rotation_deg")
    if train.get("loss_weights", {}).get("point", 0):
        result.append("scene_point_l1")
    return tuple(result)


def contract_evaluations(contract):
    """v7 retains its historical two-phase gate; v8/v9 declare all phases."""
    if contract.get("schema") not in (
        "fvtr-training-v8",
        "fvtr-training-v9",
        "fvtr-training-v10",
        "fvtr-training-v11",
        "fvtr-training-v12",
    ):
        metrics = ("depth_absrel", "camera_relative_rotation_deg", "scene_point_l1")
        return [("val", metrics), ("val_8v", metrics)]
    evaluation = contract.get("evaluation", {})
    if evaluation.get("protocol_version") != 2:
        raise ValueError("v8/v9 require explicit evaluation protocol version 2")
    views = contract["views"]
    if type(views) is not int or views not in VIEW_COUNTS:
        raise ValueError("Invalid primary evaluation views")
    if views == 1 and contract["train"].get("pose_metrics"):
        raise ValueError("Single-frame contract cannot request relative pose metrics")
    result = [("val", quality_metrics(contract["train"], views))]
    seen = {f"{views}v"}
    for extra in evaluation.get("additional", []):
        count, name = extra["views"], extra["name"]
        if (
            type(count) is not int
            or count not in VIEW_COUNTS
            or name != f"{count}v"
            or name in seen
        ):
            raise ValueError("Invalid additional evaluation contract")
        seen.add(name)
        result.append(("val_" + name, quality_metrics(contract["train"], count)))
    return result
