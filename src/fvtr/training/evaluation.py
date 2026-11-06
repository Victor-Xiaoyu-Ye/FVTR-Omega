"""One sample set across any world size; uneven shards use sum/count reduction."""

import time

import torch

from fvtr.io.artifacts import atomic_json
from fvtr.losses import SCENE_METRICS, reconstruction_loss
from fvtr.pose_metrics import METRICS as POSE_METRICS

from .evaluation_groups import load_groups
from .depth_detail import detail_policy, detail_sums, detail_values
from .evaluation_specs import VIEW_COUNTS, protocol_version
from .observability import preview
from .refinement import refinement_policy, diagnose, consolidate_rows

METRICS = (
    "loss",
    "depth_log_l1",
    "camera_loss",
    "depth_absrel",
    "depth_delta1",
    "valid_fraction",
    "camera_translation_l1",
    "camera_rotation_deg",
)


def evaluation_indices(dataset, rank, world, legacy_per_rank=2):
    total = (
        len(dataset)
        if getattr(dataset, "windows", None) is not None
        else world * legacy_per_rank
    )
    return range(rank, total, world)


def evaluation_rounds(dataset, runtime, legacy_per_rank=2, synchronized_errors=False):
    indices = evaluation_indices(dataset, runtime.rank, runtime.world, legacy_per_rank)
    if not synchronized_errors:
        return indices
    total = (
        len(dataset)
        if getattr(dataset, "windows", None) is not None
        else runtime.world * legacy_per_rank
    )
    return (
        index if index < total else None
        for index in range(
            runtime.rank,
            ((total + runtime.world - 1) // runtime.world) * runtime.world,
            runtime.world,
        )
    )


def synchronized_evaluation_action(runtime, phase, action):
    """Finish rank-local setup or publication before peers enter collectives."""
    result, error = None, None
    try:
        result = action()
    except Exception as exc:  # noqa: BLE001 - propagate every rank-local failure to peers.
        error = f"rank={runtime.rank}: {type(exc).__name__}: {exc}"
    errors = runtime.all_objects(error)
    if any(errors):
        raise RuntimeError(f"Fixed-window evaluation {phase} failed: {errors}")
    return result


def evaluate(
    model, dataset, config, runtime, publisher, step, move, *, preview_writer=None
):
    write_preview = preview if preview_writer is None else preview_writer
    started = time.perf_counter()
    rng = runtime.rng_state()
    was_training = model.training
    pose_metrics = config["train"].get("pose_metrics", False)
    metric_names = METRICS + (POSE_METRICS if pose_metrics else ())
    if config["train"]["loss_weights"].get("point", 0):
        metric_names += SCENE_METRICS
    if "detail" in config["train"]["loss_weights"]:
        metric_names += (
            "detail_edge_log_l1",
            "detail_balanced_gradient",
            "detail_weighted_loss",
            "detail_edge_fraction",
        )
    if "quality" in config["train"]["loss_weights"]:
        from fvtr.quality_losses import METRICS as QUALITY_METRICS

        metric_names += QUALITY_METRICS
    label = config.get("evaluation", {}).get("label")
    labels = (
        (None, "8v")
        if protocol_version(config) == 1
        else (None, *(f"{v}v" for v in VIEW_COUNTS))
    )
    if label not in labels:
        raise ValueError("Unsupported evaluation output label")
    detail = detail_policy(config.get("evaluation", {}).get("detail_metrics"))
    refinement = refinement_policy(config)
    if refinement and not detail:
        raise ValueError("Refinement diagnostics require detail metrics")
    if detail and protocol_version(config) != 2:
        raise ValueError("Detail metrics require evaluation protocol_version=2")
    rows = []
    synchronized_errors = config.get("evaluation", {}).get("synchronized_errors", False)
    preview_indices = config.get("evaluation", {}).get("preview_sample_indices")
    if preview_indices is not None and (
        not isinstance(preview_indices, list)
        or len(set(preview_indices)) != len(preview_indices)
        or any(
            type(i) is not int or i < 0 or i >= len(dataset) for i in preview_indices
        )
    ):
        raise ValueError("Preview indices must be unique fixed-window indices")

    def prepare():
        groups, _ = load_groups(config.get("evaluation", {}), dataset)
        sums = torch.zeros(
            len(groups) + 1, len(metric_names) + 1, device=runtime.device
        )
        # Python counters preserve exact large pixel counts; Runtime.reduce is FP32.
        details = [[0.0, 0, 0.0, 0] for _ in range(len(groups) + 1)] if detail else None
        return groups, sums, details

    # Preserve the legacy exception and collective order unless explicitly opted in.
    if not synchronized_errors:
        groups, sums, details = prepare()
    try:
        if synchronized_errors:
            groups, sums, details = synchronized_evaluation_action(
                runtime, "setup", prepare
            )
        model.eval()
        with torch.no_grad():
            for index in evaluation_rounds(
                dataset,
                runtime,
                config["train"].get("eval_samples_per_rank", 2),
                synchronized_errors,
            ):
                error = None
                try:
                    if index is not None:
                        is_preview = (
                            index in preview_indices
                            if preview_indices is not None
                            else not rows
                        )
                        batch = move(
                            torch.utils.data.default_collate([dataset[index]]),
                            runtime.device,
                        )
                        with torch.autocast(
                            device_type=runtime.device.type,
                            dtype=torch.bfloat16,
                            enabled=config["train"]["bf16"],
                        ):
                            prediction = model(
                                batch["images"],
                                **(
                                    {"quality_auxiliary": True}
                                    if "quality" in config["train"]["loss_weights"]
                                    else {}
                                ),
                                **(
                                    {"refinement_diagnostics": True}
                                    if refinement and is_preview
                                    else {}
                                ),
                            )
                        _, metrics, target = reconstruction_loss(
                            prediction,
                            batch,
                            config["train"]["loss_weights"],
                            pose_metrics=pose_metrics,
                        )
                        values = torch.stack([metrics[k] for k in metric_names])
                        detail_row = (
                            detail_sums(prediction, target, detail) if detail else None
                        )
                        if synchronized_errors and not torch.isfinite(values).all():
                            raise ValueError("Non-finite fixed-window quality metrics")
                        if detail_row is not None and not all(
                            bool(torch.isfinite(x)) for x in detail_row
                        ):
                            raise ValueError(
                                "Non-finite fixed-window detail statistics"
                            )
                        sums[0, :-1] += values
                        sums[0, -1] += 1
                        if details is not None:
                            detail_row = (
                                float(detail_row[0]),
                                int(detail_row[1]),
                                float(detail_row[2]),
                                int(detail_row[3]),
                            )
                            details[0] = [a + b for a, b in zip(details[0], detail_row)]
                        for i, scenes in enumerate(groups.values(), 1):
                            if batch["scene_id"][0] in scenes:
                                sums[i, :-1] += values
                                sums[i, -1] += 1
                                if details is not None:
                                    details[i] = [
                                        a + b for a, b in zip(details[i], detail_row)
                                    ]
                        rows.append(
                            {
                                "sample_index": index,
                                "scene_id": batch["scene_id"][0],
                                "frame_ids": [x[0] for x in batch["frame_ids"]],
                                "metrics": {
                                    **{k: float(metrics[k]) for k in metric_names},
                                    **(detail_values(detail_row) if detail else {}),
                                },
                            }
                        )
                        if (
                            config["train"].get("quality_experiment")
                            and is_preview
                            and detail
                        ):
                            from .quality_diagnostics import detail_contribution

                            coarse, contribution = detail_contribution(
                                prediction, target, detail
                            )
                            rows[-1]["detail_contribution"] = contribution
                            write_preview(
                                publisher,
                                step,
                                batch,
                                coarse,
                                target,
                                max_views=config.get("evaluation", {}).get(
                                    "preview_views", 2
                                ),
                                label=f"{label}_pre_detail" if label else "pre_detail",
                                scene_preview=config.get("evaluation", {}).get(
                                    "scene_preview", False
                                ),
                                sample_index=index,
                            )
                            del coarse
                        if refinement and is_preview:
                            off, diagnostic = diagnose(
                                prediction, batch, target, config, detail
                            )
                            rows[-1]["refinement"] = diagnostic
                            write_preview(
                                publisher,
                                step,
                                batch,
                                off,
                                target,
                                max_views=config.get("evaluation", {}).get(
                                    "preview_views", 2
                                ),
                                label=f"{label}_skip_off" if label else "skip_off",
                                scene_preview=config.get("evaluation", {}).get(
                                    "scene_preview", False
                                ),
                                sample_index=index,
                            )
                            del off
                        if (
                            index in preview_indices
                            if preview_indices is not None
                            else len(rows) == 1
                        ):
                            write_preview(
                                publisher,
                                step,
                                batch,
                                prediction,
                                target,
                                max_views=config.get("evaluation", {}).get(
                                    "preview_views", 2
                                ),
                                label=label,
                                scene_preview=config.get("evaluation", {}).get(
                                    "scene_preview", False
                                ),
                                sample_index=index
                                if preview_indices is not None
                                else None,
                            )
                        del batch, prediction, target, metrics, values
                except Exception as exc:
                    if not synchronized_errors:
                        raise
                    error = f"rank={runtime.rank}, window={index}: {type(exc).__name__}: {exc}"
                if synchronized_errors:
                    errors = runtime.all_objects(error)
                    if any(errors):
                        raise RuntimeError(f"Fixed-window evaluation failed: {errors}")
        totals = runtime.reduce(sums, average=False)
        if (totals[:, -1] <= 0).any():
            raise ValueError("No evaluation samples")
        result = {
            key: float(totals[0, i] / totals[0, -1])
            for i, key in enumerate(metric_names)
        }
        result["eval_samples"] = int(totals[0, -1])
        if details is not None:
            rank_details = runtime.all_objects(details)
            detail_totals = [
                [
                    sum(rank[group][column] for rank in rank_details)
                    for column in range(4)
                ]
                for group in range(len(details))
            ]
            result.update(detail_values(detail_totals[0]))
        if config["train"]["loss_weights"].get("point", 0):
            result["eval_views"] = dataset.views
        for j, name in enumerate(groups, 1):
            result.update(
                {
                    name + "_" + key: float(totals[j, i] / totals[j, -1])
                    for i, key in enumerate(metric_names)
                }
            )
            result[name + "_eval_samples"] = int(totals[j, -1])
            if details is not None:
                result.update(
                    {
                        name + "_" + key: value
                        for key, value in detail_values(detail_totals[j]).items()
                    }
                )

        all_rows = None
        if config.get("evaluation", {}).get("consolidate_windows", False):
            all_rows = consolidate_rows(runtime.all_objects(rows), int(totals[0, -1]))

        def publish_windows():
            with publisher.lock:
                atomic_json(
                    publisher.source
                    / "evaluations"
                    / (label or "")
                    / f"step_{step:08d}.json",
                    {
                        "step": step,
                        "rank": runtime.rank,
                        "window_sha256": getattr(dataset, "window_fingerprint", None),
                        **({"detail_metric_protocol": detail} if detail else {}),
                        "samples": rows,
                    },
                )
                if all_rows is not None and runtime.rank == 0:
                    atomic_json(
                        publisher.source
                        / "evaluations"
                        / (label or "")
                        / f"all_step_{step:08d}.json",
                        {
                            "step": step,
                            "window_sha256": getattr(
                                dataset, "window_fingerprint", None
                            ),
                            "world_size": runtime.world,
                            "samples": all_rows,
                        },
                    )

        if synchronized_errors:
            synchronized_evaluation_action(
                runtime, "report publication", publish_windows
            )
        else:
            publish_windows()
        runtime.sync()
        result["eval_seconds"] = float(
            runtime.reduce(time.perf_counter() - started, maximum=True)
        )
        return result
    finally:
        runtime.restore_rng(rng)
        model.train(was_training)
