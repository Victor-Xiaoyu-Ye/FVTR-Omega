"""Separate synchronized module profiling; never substitute for whole-model latency."""

import statistics
import time

import torch


@torch.no_grad()
def profile_components(model, images, runtime, *, bf16=True, iterations=10):
    if iterations < 1 or model.training:
        raise ValueError(
            "Component profiling requires eval mode and positive iterations"
        )
    paths = (
        "encoder",
        "adapter",
        "backend.aggregator",
        "backend.camera_head",
        "backend.dense_head",
    )
    modules = dict(model.named_modules())
    if any(name not in modules for name in paths):
        raise ValueError("Component profiling requires the hybrid reconstruction model")
    records, started, hooks = {name: [] for name in paths}, {}, []

    def pre(name):
        def hook(module, args):
            runtime.sync()
            started[name] = time.perf_counter()

        return hook

    def post(name):
        def hook(module, args, output):
            runtime.sync()
            records[name].append(1000 * (time.perf_counter() - started.pop(name)))

        return hook

    try:
        for name in paths:
            hooks.append(modules[name].register_forward_pre_hook(pre(name)))
            hooks.append(modules[name].register_forward_hook(post(name)))
        for _ in range(iterations):
            with torch.autocast(
                device_type=images.device.type, dtype=torch.bfloat16, enabled=bf16
            ):
                model(images)
            runtime.sync()
    finally:
        for hook in hooks:
            hook.remove()
    if any(len(values) != iterations for values in records.values()):
        raise ValueError("Unexpected component invocation count")
    return dict(
        median_ms={key: statistics.median(values) for key, values in records.items()},
        samples_ms=records,
        interpretation="Separate instrumented forwards after full-model timing. Synchronization per module perturbs overlap; medians are not additive and are not end-to-end latency.",
    )
