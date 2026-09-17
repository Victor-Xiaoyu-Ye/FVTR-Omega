"""One sample set across any world size; uneven shards use sum/count reduction."""

import time
import torch

from fvtr.io.artifacts import atomic_json
from fvtr.losses import reconstruction_loss
from .observability import preview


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
    sums = torch.zeros(len(METRICS) + 1, device=runtime.device)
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
                    prediction, batch, config["train"]["loss_weights"]
                )
                sums[:-1] += torch.stack([metrics[k] for k in METRICS])
                sums[-1] += 1
                rows.append(
                    dict(
                        sample_index=index,
                        scene_id=batch["scene_id"][0],
                        frame_ids=[x[0] for x in batch["frame_ids"]],
                        metrics={k: float(metrics[k]) for k in METRICS},
                    )
                )
                if len(rows) == 1:
                    preview(publisher, step, batch, prediction, target)
        totals = runtime.reduce(sums, average=False)
        if totals[-1] <= 0:
            raise ValueError("No evaluation samples")
        result = {key: float(totals[i] / totals[-1]) for i, key in enumerate(METRICS)}
        result["eval_samples"] = int(totals[-1])
        with publisher.lock:
            atomic_json(
                publisher.source / "evaluations" / f"step_{step:08d}.json",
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
