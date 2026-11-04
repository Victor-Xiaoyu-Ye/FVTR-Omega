"""Independent no-skip control versus the completed v13 recovery experiments."""

import copy
import math
import statistics

from fvtr.training.recovery_comparison import (
    METRICS,
    SOURCE_SHA,
    attach_measurements,
    finite,
    valid_window_metric,
)
from fvtr.training.refinement import consolidate_rows

ARMS = ("no_skip", "late", "pyramid")
SOURCE_FINAL = {
    "late": "c5760cd3fec461e495394136d8fa342045356027f9bd1318c3f945c4172cb916",
    "pyramid": "f710dd7661ca8d5ac7aa903de79c84743712b9d3946128d54bc778b38de0d6f2",
}


def normalize_contract(contract):
    """Remove only architecture/observation differences; retain training policy."""
    result = copy.deepcopy(contract)
    result.pop("schema")
    result.pop("recovery_experiment_version", None)
    result["model"].pop("depth_skip", None)
    result["train"].pop("recovery_experiment", None)
    result["train"]["parameter_groups"] = [
        g for g in result["train"]["parameter_groups"] if g["name"] != "detail_skip"
    ]
    result["evaluation"].pop("refinement_diagnostics", None)
    result["evaluation"].pop("consolidate_windows", None)
    initialization = result["initialization"]
    result["initialization"] = {
        key: initialization[key] for key in ("schema", "source_pointer")
    }
    # Report these differences explicitly instead of disguising code/budget drift.
    result["longrun"].pop("scientific_source", None)
    result.pop("world_size")
    return result


def compare(documents, measurements=None):
    if set(documents) != set(ARMS):
        raise ValueError("No-skip, late and pyramid results are required")
    reference = normalize_contract(documents["no_skip"]["run"]["contract"])
    arms, samples = {}, {}
    for arm in ARMS:
        doc = documents[arm]
        contract, pointer = doc["run"]["contract"], doc["pointer"]
        expected_schema = (
            "fvtr-training-v10" if arm == "no_skip" else "fvtr-training-v11"
        )
        skip = contract["model"].get("depth_skip")
        if (
            contract["schema"] != expected_schema
            or (
                skip is not None
                if arm == "no_skip"
                else not skip
                or skip.get("version") != 2
                or skip.get("placement") != arm
            )
            or contract["initialization"]["source_pointer"]["sha256"] != SOURCE_SHA
            or normalize_contract(contract) != reference
            or contract["views"] != 2
            or contract["train"]["steps"] != 1000
            or pointer["step"] != 1000
            or (arm in SOURCE_FINAL and pointer["sha256"] != SOURCE_FINAL[arm])
        ):
            raise ValueError(f"Unmatched continuation contract/source: {arm}")
        training = [r for r in doc["metrics"] if r.get("phase") == "train"]
        if [r["step"] for r in training] != list(range(1, 1001)):
            raise ValueError(f"Incomplete training history: {arm}")
        if any(
            not finite(r.get(k)) or r[k] <= 0
            for r in training
            for k in ("seconds", "DI_throughput", "peak_memory_bytes")
        ):
            raise ValueError("Invalid continuation training telemetry")
        phases, samples[arm] = {}, {}
        for phase in ("val", "val_1v"):
            names = [
                k
                for k in METRICS
                if phase == "val" or k != "camera_relative_rotation_deg"
            ]
            stages = {}
            for step in (0, 1000):
                selected = [
                    r
                    for r in doc["metrics"]
                    if r.get("phase") == phase and r["step"] == step
                ]
                if len(selected) != 1 or any(
                    not finite(selected[0].get(k)) for k in names
                ):
                    raise ValueError(
                        f"Missing continuation evaluation: {arm}/{phase}/{step}"
                    )
                stages[str(step)] = {k: selected[0][k] for k in names}
            window = doc["windows"][phase]
            expected_sha = (
                contract["evaluation"]["window_sha256"]
                if phase == "val"
                else contract["evaluation"]["additional"][0]["window_sha256"]
            )
            if window["step"] != 1000 or window["window_sha256"] != expected_sha:
                raise ValueError("Continuation window report identity differs")
            rows = consolidate_rows([window["samples"]], 48)
            if any(
                not valid_window_metric(r["metrics"], k) for r in rows for k in names
            ):
                raise ValueError("Nonfinite continuation window metrics")
            phases[phase], samples[arm][phase] = stages, rows
        seconds = sum(r["seconds"] for r in training)
        arms[arm] = {
            "evaluations": phases,
            "training_seconds": seconds,
            "DI_throughput": sum(r["seconds"] * r["DI_throughput"] for r in training)
            / seconds,
            "peak_training_memory_gib": max(r["peak_memory_bytes"] for r in training)
            / 1024**3,
            "new_training_windows": 1000 * contract["world_size"],
            "new_training_images": 2000 * contract["world_size"],
            "world_size": contract["world_size"],
            "scientific_source": contract["longrun"].get("scientific_source"),
            "final_checkpoint": pointer,
            "inference": {"status": "not_measured"},
        }
    paired = {}
    for arm in ("late", "pyramid"):
        paired[arm] = {}
        for phase in ("val", "val_1v"):
            baseline, rows = samples["no_skip"][phase], samples[arm][phase]
            if any(
                any(a[k] != b[k] for k in ("sample_index", "scene_id", "frame_ids"))
                for a, b in zip(baseline, rows)
            ):
                raise ValueError("Continuation paired frames differ")
            paired[arm][phase] = {}
            for metric in arms[arm]["evaluations"][phase]["1000"]:
                deltas, scenes = [], {}
                for a, b in zip(baseline, rows):
                    x, y = a["metrics"][metric], b["metrics"][metric]
                    delta = y - x if finite(x) and finite(y) else None
                    deltas.append(delta)
                    if delta is not None:
                        scenes.setdefault(a["scene_id"], []).append(delta)
                usable = [d for d in deltas if d is not None]
                paired[arm][phase][metric] = {
                    "window_mean_arm_minus_no_skip": statistics.fmean(usable)
                    if usable
                    else None,
                    "scene_mean_arm_minus_no_skip": statistics.fmean(
                        statistics.fmean(v) for v in scenes.values()
                    )
                    if scenes
                    else None,
                    "favorable_windows": sum(
                        d > 0 if metric == "depth_delta1" else d < 0 for d in usable
                    ),
                    "windows": len(usable),
                    "total_windows": len(deltas),
                    "deltas": deltas,
                }
    sources = [arms[a]["scientific_source"] for a in ARMS]
    initial_match = all(
        math.isclose(
            arms[a]["evaluations"][p]["0"][k], value, rel_tol=1e-4, abs_tol=1e-6
        )
        for a in ("late", "pyramid")
        for p in ("val", "val_1v")
        for k, value in arms["no_skip"]["evaluations"][p]["0"].items()
    )
    result = {
        "schema": "fvtr-continuation-comparison-v1",
        "arms": arms,
        "paired": paired,
        "nominal_training_policy_match": True,
        "training_budget_match": len({arms[a]["world_size"] for a in ARMS}) == 1,
        "initial_evaluation_match": initial_match,
        "scientific_source_match": all(sources)
        and all(s == sources[0] for s in sources),
        "automatic_model_promotion": False,
        "interpretation": "Single-seed continuation ablation, not a SOTA result. Source fingerprints and initial predictions are reported independently from nominal policy/budget matching. Edge paired means weight windows equally; main edge metrics weight valid edge pixels. DI is not inference speed.",
    }
    attach_measurements(result, documents, measurements or {}, arms=ARMS)
    for arm, document in (measurements or {}).items():
        for rank in document["all_ranks"]:
            for row in rank["timing"]:
                phase = "val" if row["protocol"] == "2v" else "val_1v"
                sample = samples[arm][phase][row["sample_index"]]
                if any(row[k] != sample[k] for k in ("scene_id", "frame_ids")):
                    raise ValueError("Timing frames differ from fixed quality windows")
    return result
