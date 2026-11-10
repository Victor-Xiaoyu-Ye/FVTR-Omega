"""Scene-critical-path SP inference, distinct from DDP throughput and quality."""

import statistics
import time

import torch
import torch.distributed as dist

from fvtr.benchmark import benchmark_model, _percentile, _points_fp32
from fvtr.parallel.collectives import observe_collectives


class SceneClock:
    def __init__(self, runtime, parallel):
        self.runtime, self.parallel = runtime, parallel
        self.device = runtime.device

    def sync(self):
        self.runtime.sync()
        # Align each scene's start and completion. Other DP scenes do not wait.
        dist.barrier(group=self.parallel.group)
        self.runtime.sync()


def scene_statistics(rows, batch_size=1):
    lengths = {len(row["warm_seconds"]["samples"]) for row in rows}
    if len(lengths) != 1 or not rows or not next(iter(lengths)):
        raise ValueError("SP members require matching nonempty timing iterations")
    rounds = list(zip(*(row["warm_seconds"]["samples"] for row in rows)))
    critical = [max(values) for values in rounds]
    card_seconds = [sum(values) / batch_size for values in rounds]
    return dict(
        scene_seconds=dict(
            samples=critical,
            mean=statistics.fmean(critical),
            p50=_percentile(critical, 0.5),
            p90=_percentile(critical, 0.9),
        ),
        card_seconds_per_scene=dict(
            samples=card_seconds,
            mean=statistics.fmean(card_seconds),
            p50=_percentile(card_seconds, 0.5),
            p90=_percentile(card_seconds, 0.9),
        ),
        scenes_per_second=batch_size / statistics.fmean(critical),
        member_memory=[row["memory"] for row in rows],
    )


def benchmark_scene_parallel(
    model,
    images,
    runtime,
    parallel,
    *,
    precision="bf16",
    warmup=10,
    iterations=50,
    output_tasks="depth_camera_points",
):
    if (
        parallel.size not in (2, 4, 8)
        or getattr(model, "scene_parallel", None) != parallel
    ):
        raise ValueError("SP timing requires the trained fixed model context")
    clock = SceneClock(runtime, parallel)
    measured = benchmark_model(
        model,
        images,
        clock,
        precision=precision,
        warmup=warmup,
        iterations=iterations,
        output_tasks=output_tasks,
    )
    members = [None] * parallel.size
    dist.all_gather_object(members, measured, group=parallel.group)
    summary = scene_statistics(members, images.shape[0])
    communication = []

    def observe(name, value, action):
        runtime.sync()
        started = time.perf_counter()
        action()
        runtime.sync()
        communication.append(
            dict(
                operation=name,
                seconds=time.perf_counter() - started,
                local_payload_bytes=value.numel() * value.element_size(),
                gathered_payload_bytes=parallel.size
                * value.numel()
                * value.element_size(),
            )
        )

    # Profiling synchronizes each collective and therefore perturbs scheduling.
    # Keep it separate from the headline warmed end-to-end latency samples.
    with torch.inference_mode(), observe_collectives(observe):
        for _ in range(3):
            clock.sync()
            with torch.autocast(
                device_type=runtime.device.type,
                dtype=torch.bfloat16,
                enabled=precision == "bf16",
            ):
                output = model(images)
            if output_tasks == "depth_camera_points":
                points = _points_fp32(output)
                del points
            runtime.sync()
            del output
    all_communication = [None] * parallel.size
    dist.all_gather_object(all_communication, communication, group=parallel.group)
    return dict(
        measured,
        schema="fvtr-scene-inference-benchmark-v1",
        scene_parallel_size=parallel.size,
        scene_ranks=list(parallel.ranks),
        global_input_views=images.shape[1] * parallel.size,
        **summary,
        images_per_second=summary["scenes_per_second"]
        * images.shape[1]
        * parallel.size,
        communication_profile=dict(
            iterations=3,
            separate_instrumented_pass=True,
            member_calls=all_communication,
            definition="synchronized compact-token all_gather wall time; payload is not physical wire bytes",
        ),
        scope=dict(
            measured["scope"],
            timing="SP-group-aligned scene critical path (max member duration)",
            throughput="one scene per SP group; no DP/world multiplier",
            card_seconds="sum of member wall seconds / scenes_in_batch",
            implementation="local encoder/queries/MLPs/dense heads; gathered K/V and camera prefixes",
            memory="per-member allocator peaks; not total device usage",
        ),
    )
