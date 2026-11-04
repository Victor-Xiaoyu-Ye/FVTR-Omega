"""Matched v13 fusion-location comparison and six-window counterfactual evidence."""

import copy
import math
import statistics

from .refinement import consolidate_rows

ARMS = ("late", "pyramid")
METRICS = (
    "depth_absrel",
    "depth_delta1",
    "depth_edge_absrel",
    "depth_log_gradient_mae",
    "camera_relative_rotation_deg",
    "scene_point_l1",
)
SOURCE_SHA = "a559ef07fefd3669f16e5291c1890730d5e3aa8ba46478428cffdee2df1622cc"


def common_contract(contract):
    result = copy.deepcopy(contract)
    result["model"]["depth_skip"].pop("placement")
    return result


def finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def valid_window_metric(metrics, name):
    return finite(metrics.get(name)) or (
        name == "depth_edge_absrel"
        and metrics.get(name) is None
        and metrics.get("depth_edge_pixels") == 0
    )


def compare(documents):
    if set(documents) != set(ARMS):
        raise ValueError("Both recovery arms are required")
    reference = common_contract(documents["late"]["run"]["contract"])
    arms = {}
    for arm in ARMS:
        document = documents[arm]
        contract = document["run"]["contract"]
        if (
            contract["schema"] != "fvtr-training-v11"
            or contract["model"]["depth_skip"].get("placement") != arm
            or contract["model"]["depth_skip"].get("version") != 2
            or common_contract(contract) != reference
            or contract["initialization"]["source_pointer"]["sha256"] != SOURCE_SHA
        ):
            raise ValueError(f"Unmatched recovery contract/source: {arm}")
        rows = document["metrics"]
        train = [r for r in rows if r.get("phase") == "train"]
        if [r["step"] for r in train] != list(range(1, 1001)):
            raise ValueError(f"Incomplete training history: {arm}")
        if any(
            not finite(row.get(k)) or row[k] <= 0
            for row in train
            for k in ("seconds", "DI_throughput", "peak_memory_bytes")
        ):
            raise ValueError("Invalid training telemetry")
        stages = {}
        for phase in ("val", "val_1v"):
            names = [
                k
                for k in METRICS
                if phase == "val" or k != "camera_relative_rotation_deg"
            ]
            stages[phase] = {}
            for step in (0, 1000):
                selected = [
                    r for r in rows if r.get("phase") == phase and r["step"] == step
                ]
                if len(selected) != 1 or any(
                    not finite(selected[0].get(k)) for k in names
                ):
                    raise ValueError(
                        f"Missing/nonfinite evaluation: {arm}/{phase}/{step}"
                    )
                stages[phase][str(step)] = {k: selected[0][k] for k in names}
            window = document["windows"][phase]
            expected_sha = (
                contract["evaluation"]["window_sha256"]
                if phase == "val"
                else contract["evaluation"]["additional"][0]["window_sha256"]
            )
            if (
                window.get("step") != 1000
                or window.get("window_sha256") != expected_sha
            ):
                raise ValueError("Window report identity differs")
            samples = consolidate_rows([window["samples"]], 48)
            if any(
                not valid_window_metric(r["metrics"], k) for r in samples for k in names
            ):
                raise ValueError("Nonfinite paired window metrics")
            indices = contract["evaluation"]["preview_sample_indices"]
            if [r["sample_index"] for r in samples if "refinement" in r] != indices:
                raise ValueError("Missing or unexpected fixed preview diagnostics")
            for r in samples:
                if "refinement" in r:
                    d = r["refinement"]
                    if any(
                        not valid_window_metric(d["skip_off_metrics"], k) for k in names
                    ):
                        raise ValueError("Nonfinite counterfactual metrics")
                    no_edges = d["skip_off_metrics"].get("depth_edge_pixels") == 0
                    if not finite(d["valid_depth_log_change"]) or not (
                        finite(d["edge_depth_log_change"])
                        or (no_edges and d["edge_depth_log_change"] is None)
                    ):
                        raise ValueError("Nonfinite counterfactual contribution")
        seconds = sum(row["seconds"] for row in train)
        arms[arm] = dict(
            evaluations=stages,
            training_seconds=seconds,
            DI_throughput=sum(r["DI_throughput"] * r["seconds"] for r in train)
            / seconds,
            peak_training_memory_gib=max(r["peak_memory_bytes"] for r in train)
            / 1024**3,
            final_checkpoint=document.get("pointer"),
            inference={"status": "not_measured"},
        )
    paired = {}
    for phase in ("val", "val_1v"):
        initial = [arms[a]["evaluations"][phase]["0"] for a in ARMS]
        if any(
            not math.isclose(initial[0][k], initial[1][k], rel_tol=1e-4, abs_tol=1e-6)
            for k in initial[0]
        ):
            raise ValueError("Initial predictions differ between recovery arms")
        a, b = [
            consolidate_rows([documents[arm]["windows"][phase]["samples"]], 48)
            for arm in ARMS
        ]
        if any(
            any(x[k] != y[k] for k in ("sample_index", "scene_id", "frame_ids"))
            for x, y in zip(a, b)
        ):
            raise ValueError("Paired scene/frame identities differ")
        paired[phase] = {}
        for metric in initial[0]:
            deltas = [
                y["metrics"][metric] - x["metrics"][metric]
                if finite(y["metrics"][metric]) and finite(x["metrics"][metric])
                else None
                for x, y in zip(a, b)
            ]
            usable = [delta for delta in deltas if delta is not None]
            scenes = {}
            for row, delta in zip(a, deltas):
                if delta is not None:
                    scenes.setdefault(row["scene_id"], []).append(delta)
            paired[phase][metric] = dict(
                window_mean_pyramid_minus_late=statistics.fmean(usable)
                if usable
                else None,
                scene_mean_pyramid_minus_late=statistics.fmean(
                    statistics.fmean(v) for v in scenes.values()
                )
                if scenes
                else None,
                favorable_windows=sum(
                    d > 0 if metric == "depth_delta1" else d < 0 for d in usable
                ),
                windows=len(usable),
                total_windows=len(deltas),
                scenes=len(scenes),
                # Retain every pair; edge global metrics remain pixel-weighted in the main table.
                deltas=deltas,
            )
    return dict(
        schema="fvtr-recovery-comparison-v1",
        arms=arms,
        paired=paired,
        automatic_model_promotion=False,
        interpretation="Single-seed, matched final1000. Paired edge means weight windows/scenes equally; main edge metric weights valid edge pixels. Six skip-off previews are counterfactual diagnostics, not an independently trained control. No significance or SOTA claim; DI is not inference speed.",
    )


def attach_measurements(result, documents, measurements, *, arms=ARMS):
    if not measurements:
        return
    if set(measurements) != set(arms):
        raise ValueError("Provide all selected measurements or none")
    reference = None
    for arm in arms:
        doc = measurements[arm]
        pointer = documents[arm]["pointer"]
        identity = doc["model_identity"]
        if (
            doc.get("status") != "complete"
            or identity.get("sha256") != pointer["sha256"]
            or identity.get("contract_sha256") != pointer["contract_sha256"]
        ):
            raise ValueError("Measurement weights differ from final checkpoint")
        rank_records = doc["all_ranks"]
        world = doc["environment"]["world_size"]
        if sorted(r["environment"]["rank"] for r in rank_records) != list(range(world)):
            raise ValueError("Incomplete measurement ranks")
        identity_rows, timing = [], {}
        for rank in sorted(rank_records, key=lambda r: r["environment"]["rank"]):
            env = rank["environment"]
            identity_rows.append({k: v for k, v in env.items() if k != "rank"})
            if sorted((r["protocol"], r["sample_index"]) for r in rank["timing"]) != [
                (protocol, index) for protocol in ("1v", "2v") for index in (0, 23, 47)
            ]:
                raise ValueError(
                    "Measurement requires three fixed windows per protocol/rank"
                )
            for row in rank["timing"]:
                phase = "val" if row["protocol"] == "2v" else "val_1v"
                if (
                    row["window_sha256"]
                    != documents[arm]["windows"][phase]["window_sha256"]
                ):
                    raise ValueError("Measurement windows differ from quality windows")
                keys = (
                    "protocol",
                    "sample_index",
                    "scene_id",
                    "frame_ids",
                    "window_sha256",
                    "precision",
                    "input_shape",
                    "output_tasks",
                    "warmup",
                    "iterations",
                )
                identity_rows.append({k: row[k] for k in keys})
                timing.setdefault(row["protocol"], []).append(row)
        if reference is None:
            reference = identity_rows
        elif reference != identity_rows:
            raise ValueError(
                "Unmatched inference hardware, frames, occupancy or timing policy"
            )
        summary = {}
        for protocol, rows in timing.items():
            for row in rows:
                if any(
                    not finite(row["warm_seconds"].get(k))
                    or row["warm_seconds"][k] <= 0
                    for k in ("p50", "p90")
                ):
                    raise ValueError("Nonfinite inference latency")
                head = row["component_profile"]["median_ms"]["backend.dense_head"]
                if not finite(head) or head <= 0:
                    raise ValueError("Nonfinite component profile")
            summary[protocol] = dict(
                median_of_rank_window_p50_ms=1000
                * statistics.median(r["warm_seconds"]["p50"] for r in rows),
                median_of_rank_window_p90_ms=1000
                * statistics.median(r["warm_seconds"]["p90"] for r in rows),
                rank_window_count=len(rows),
                head_profile_median_ms=statistics.median(
                    r["component_profile"]["median_ms"]["backend.dense_head"]
                    for r in rows
                ),
                profile_note="Instrumented head timing is separate and perturbs overlap; do not sum it or divide it by end-to-end latency as an exact share.",
            )
        result["arms"][arm]["inference"] = dict(status="measured", protocols=summary)
