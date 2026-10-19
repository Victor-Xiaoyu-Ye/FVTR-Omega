"""Synchronized resident-input inference timing, separate from quality and I/O."""

import math
import statistics
import time
from collections.abc import Mapping

import torch

from .geometry import unproject

_MEMORY_METHODS = (
    "memory_allocated",
    "memory_reserved",
    "max_memory_allocated",
    "max_memory_reserved",
    "reset_peak_memory_stats",
)


def _percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = math.floor(index)
    high = math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def _validate_shapes(output, images):
    if not isinstance(output, Mapping):
        raise TypeError("Benchmark models must return a geometry mapping")
    b, v, _, h, w = images.shape
    expected = {
        "depth": ((b, v, h, w),),
        "intrinsics": ((b, v, 3, 3),),
        "extrinsics": ((b, v, 3, 4), (b, v, 4, 4)),
    }
    for name, shapes in expected.items():
        value = output.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) not in shapes:
            raise ValueError(f"Invalid benchmark output {name}; expected {shapes}")
        if not value.is_floating_point() or value.device != images.device:
            raise ValueError(
                f"Output {name} must be floating point on the input device"
            )


def _finite_tensors(value, path="output"):
    if isinstance(value, torch.Tensor):
        if (value.is_floating_point() or value.is_complex()) and not bool(
            torch.isfinite(value).all()
        ):
            raise FloatingPointError(f"Nonfinite benchmark {path}")
    elif isinstance(value, Mapping):
        for name, item in value.items():
            _finite_tensors(item, f"{path}.{name}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite_tensors(item, f"{path}[{index}]")


def _validate_output(output, images):
    _validate_shapes(output, images)
    _finite_tensors(output)
    if bool((output["depth"] <= 0).any()):
        raise ValueError("Benchmark depth must be strictly positive")
    k = output["intrinsics"]
    if bool((k[..., 0, 0] <= 0).any()) or bool((k[..., 1, 1] <= 0).any()):
        raise ValueError("Benchmark intrinsics must have positive focal lengths")


def _points_fp32(output):
    """Same world-to-camera convention as losses.scene_points, without GT/masks."""
    with torch.autocast(device_type=output["depth"].device.type, enabled=False):
        camera = unproject(output["depth"].float(), output["intrinsics"].float())
        extrinsics = output["extrinsics"].float()
        return torch.einsum(
            "bvji,bvhwj->bvhwi",
            extrinsics[..., :3, :3],
            camera - extrinsics[..., :3, 3][:, :, None, None, :],
        )


def _memory_backend(device, supplied):
    api = supplied
    if api is None and device.type != "cpu":
        api = getattr(torch, device.type)
    if api is not None:
        missing = [
            name for name in _MEMORY_METHODS if not callable(getattr(api, name, None))
        ]
        if missing:
            raise RuntimeError(f"Device allocator statistics unavailable: {missing}")
    return api


def _memory_value(api, name, device):
    value = int(getattr(api, name)(device))
    if value < 0:
        raise ValueError(f"Invalid allocator statistic: {name}={value}")
    return value


def _token_metadata(output, model):
    def count(value, label, minimum=1):
        if value is None:
            return None
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"Invalid benchmark {label}: {value}")
        return value

    patches = count(output.get("patch_tokens_per_view"), "patch_tokens_per_view")
    native = count(
        output.get("native_encoder_patch_tokens_per_view", patches),
        "native_encoder_patch_tokens_per_view",
    )
    aggregator = getattr(model, "aggregator", None)
    if aggregator is None:
        aggregator = getattr(getattr(model, "backend", None), "aggregator", None)
    prefix = count(
        getattr(aggregator, "patch_token_start", None), "prefix_tokens_per_view", 0
    )
    return {
        "patch_tokens_per_view": patches,
        "native_encoder_patch_tokens_per_view": native,
        "prefix_tokens_per_view": prefix,
        "total_tokens_per_view": patches + prefix
        if patches is not None and prefix is not None
        else None,
    }


def benchmark_model(
    model,
    images,
    runtime,
    *,
    precision="bf16",
    warmup=10,
    iterations=50,
    output_tasks="depth_camera",
    clock=None,
    memory_api=None,
):
    """Return JSON-safe per-device timing for a fixed, already-resident RGB batch.

    ``runtime`` supplies ``device`` and ``sync()``. ``clock`` and ``memory_api``
    allow deterministic CPU tests; production uses perf_counter and the device
    allocator. CPU allocator counters are unavailable (None), never zero-filled.
    Each call records one first forward, then ``warmup`` untimed forwards and
    ``iterations`` measured forwards. First-forward time is not process startup.
    This function has no distributed collectives or I/O and restores module modes.
    """
    if precision not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 or fp32")
    if output_tasks not in ("depth_camera", "depth_camera_points"):
        raise ValueError("Unsupported benchmark output_tasks")
    for label, value in (("warmup", warmup), ("iterations", iterations)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{label} must be a positive integer")
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        raise TypeError("Benchmark the unwrapped model; DDP is not inference SP")
    device = torch.device(runtime.device)
    if not isinstance(images, torch.Tensor) or images.ndim != 5:
        raise ValueError("Benchmark input must be [B,V,3,H,W]")
    if images.shape[2] != 3 or min(images.shape) < 1:
        raise ValueError("Benchmark input must have nonempty RGB dimensions")
    if images.device != device or not images.is_floating_point():
        raise ValueError("Input must be floating point and already on runtime.device")
    if images.dtype != torch.float32:
        raise ValueError("Use FP32 resident RGB; precision selects the autocast policy")
    parameter_dtypes = sorted(
        {str(p.dtype) for p in model.parameters() if p.is_floating_point()}
    )
    if any(dtype != "torch.float32" for dtype in parameter_dtypes):
        raise ValueError("Benchmark requires FP32 model parameters before autocast")
    if not bool(torch.isfinite(images).all()) or bool(
        ((images < 0) | (images > 1)).any()
    ):
        raise ValueError("Benchmark RGB must be finite and in [0,1]")
    clock = time.perf_counter if clock is None else clock
    api = _memory_backend(device, memory_api)
    modes = [(module, module.training) for module in model.modules()]

    def forward():
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"
        ):
            output = model(images)
        if output_tasks == "depth_camera_points":
            _validate_shapes(output, images)
            output = dict(output)
            output["scene_points"] = _points_fp32(output)
        return output

    def timed_forward():
        runtime.sync()
        started = clock()
        output = forward()
        runtime.sync()
        seconds = float(clock() - started)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid synchronized inference duration: {seconds}")
        return output, seconds

    try:
        model.eval()
        with torch.inference_mode():
            output, cold = timed_forward()
            _validate_output(output, images)
            tokens = _token_metadata(output, model)
            del output
            for _ in range(warmup):
                output = forward()
                runtime.sync()
                _validate_output(output, images)
                del output
            runtime.sync()
            baseline = {
                name: _memory_value(api, f"memory_{name}", device) if api else None
                for name in ("allocated", "reserved")
            }
            peak = {name: None for name in baseline}
            samples = []
            for _ in range(iterations):
                # Reset each round so untimed finite-value validation does not
                # contaminate the measured allocator allocation peak.
                if api:
                    api.reset_peak_memory_stats(device)
                output, seconds = timed_forward()
                samples.append(seconds)
                if api:
                    for name, previous in peak.items():
                        value = _memory_value(api, f"max_memory_{name}", device)
                        peak[name] = max(previous or 0, value)
                _validate_output(output, images)
                del output
            runtime.sync()
    finally:
        # Calling model.train(old_root_flag) would destroy heterogeneous frozen
        # submodule modes; restore every original flag without recursive changes.
        for module, training in modes:
            module.training = training

    mean = statistics.fmean(samples)
    b, v = images.shape[:2]
    memory = {"available": api is not None, "measurement": "warm_device_allocator"}
    for name, initial in baseline.items():
        memory[f"baseline_{name}_bytes"] = initial
        memory[f"peak_{name}_bytes"] = peak[name]
        memory[f"peak_above_baseline_{name}_bytes"] = (
            max(0, peak[name] - initial) if api else None
        )
    return {
        "schema": "fvtr-inference-benchmark-v1",
        "device": str(device),
        "precision": precision,
        "model_parameter_dtypes": parameter_dtypes,
        "input_dtype": str(images.dtype),
        "input_shape": list(images.shape),
        "output_tasks": output_tasks,
        **tokens,
        "warmup": warmup,
        "iterations": iterations,
        "cold_first_forward_seconds": cold,
        "warm_seconds": {
            "samples": samples,
            "mean": mean,
            "p50": _percentile(samples, 0.5),
            "p90": _percentile(samples, 0.9),
            "minimum": min(samples),
            "maximum": max(samples),
        },
        "scenes_per_second": b / mean,
        "images_per_second": (b * v) / mean,
        "memory": memory,
        "scope": {
            "timing": "synchronized_host_wall_clock_per_device",
            "precision": "autocast_policy; model-specific FP32 head boundaries retained",
            "inputs": "fixed_resident_RGB_batch",
            "includes": ["model_forward"]
            + (
                ["full_resolution_FP32_unprojection"]
                if output_tasks.endswith("points")
                else []
            ),
            "excludes": [
                "weight_loading",
                "data_IO_decode_resize",
                "host_to_device_transfer",
                "quality_metrics",
                "output_validation",
                "serialization_and_publication",
            ],
            "cold": "first_forward_in_this_invocation_not_process_startup",
            "points": "all_pixels_no_GT_mask_no_subsampling"
            if output_tasks.endswith("points")
            else None,
            "memory": "allocator_only_not_total_device_usage; warm_cache_retained",
            "throughput": "per_device_no_world_size_multiplier",
            "training_DI_throughput": False,
        },
    }
