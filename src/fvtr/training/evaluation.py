"""One sample set across any world size; uneven shards use sum/count reduction."""

import time
import torch

from fvtr.io.artifacts import atomic_json
from fvtr.losses import reconstruction_loss, SCENE_METRICS
from .observability import preview
from .evaluation_groups import load_groups
from fvtr.pose_metrics import METRICS as POSE_METRICS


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


def evaluate(model, dataset, config, runtime, publisher, step, move):
    started = time.perf_counter()
    rng = runtime.rng_state()
    was_training = model.training
    pose_metrics = config["train"].get("pose_metrics", False)
    metric_names = METRICS + (POSE_METRICS if pose_metrics else ())
    if config["train"]["loss_weights"].get("point", 0):
        metric_names += SCENE_METRICS
    label = config.get("evaluation", {}).get("label")
    if label not in (None, "8v"):
        raise ValueError("Unsupported evaluation output label")
    groups, _ = load_groups(config.get("evaluation", {}), dataset)
    sums = torch.zeros(len(groups) + 1, len(metric_names) + 1, device=runtime.device)
    rows = []
    try:
        model.eval()
        with torch.no_grad():
            for index in evaluation_indices(
                dataset,
                runtime.rank,
                runtime.world,
                config["train"].get("eval_samples_per_rank", 2),
            ):
                batch = move(
                    torch.utils.data.default_collate([dataset[index]]), runtime.device
                )
                with torch.autocast(
                    device_type=runtime.device.type,
                    dtype=torch.bfloat16,
                    enabled=config["train"]["bf16"],
                ):
                    prediction = model(batch["images"])
                _, metrics, target = reconstruction_loss(
                    prediction,
                    batch,
                    config["train"]["loss_weights"],
                    pose_metrics=pose_metrics,
                )
                values = torch.stack([metrics[k] for k in metric_names])
                sums[0, :-1] += values
                sums[0, -1] += 1
                for i, scenes in enumerate(groups.values(), 1):
                    if batch["scene_id"][0] in scenes:
                        sums[i, :-1] += values
                        sums[i, -1] += 1
                rows.append(
                    dict(
                        sample_index=index,
                        scene_id=batch["scene_id"][0],
                        frame_ids=[x[0] for x in batch["frame_ids"]],
                        metrics={k: float(metrics[k]) for k in metric_names},
                    )
                )
                if len(rows) == 1:
                    preview(
                        publisher,
                        step,
                        batch,
                        prediction,
                        target,
                        max_views=config.get("evaluation", {}).get("preview_views", 2),
                        label=label,
                        scene_preview=config.get("evaluation", {}).get(
                            "scene_preview", False
                        ),
                    )
        totals = runtime.reduce(sums, average=False)
        if (totals[:, -1] <= 0).any():
            raise ValueError("No evaluation samples")
        result = {
            key: float(totals[0, i] / totals[0, -1])
            for i, key in enumerate(metric_names)
        }
        result["eval_samples"] = int(totals[0, -1])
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
        with publisher.lock:
            atomic_json(
                publisher.source
                / "evaluations"
                / (label or "")
                / f"step_{step:08d}.json",
                dict(
                    step=step,
                    rank=runtime.rank,
                    window_sha256=getattr(dataset, "window_fingerprint", None),
                    samples=rows,
                ),
            )
        runtime.sync()
        result["eval_seconds"] = float(
            runtime.reduce(time.perf_counter() - started, maximum=True)
        )
        return result
    finally:
        runtime.restore_rng(rng)
        model.train(was_training)
