"""Explicit recomputation policy and rank-local evidence for capacity failures."""

import json
import os
import traceback
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel

from fvtr.io.artifacts import atomic_json


EXECUTION_FLAGS = ("ddp_gradient_as_bucket_view", "release_gradients_after_step")


def execution_policy(train_config):
    """Opt-in storage/lifetime changes; absent flags retain the old behavior."""
    result = {name: train_config.get(name, False) for name in EXECUTION_FLAGS}
    for name, value in result.items():
        if type(value) is not bool:
            raise ValueError(f"{name} must be boolean")
    return result


def wrap_distributed(model, runtime, train_config):
    policy = execution_policy(train_config)
    if runtime.world == 1:
        return model
    return DistributedDataParallel(
        model,
        device_ids=None if runtime.device.type == "cpu" else [runtime.local_rank],
        broadcast_buffers=False,
        gradient_as_bucket_view=policy["ddp_gradient_as_bucket_view"],
    )


def release_gradients(optimizer, train_config):
    """Call only AFTER diagnostics, clipping and the complete optimizer update."""
    if execution_policy(train_config)["release_gradients_after_step"]:
        optimizer.zero_grad(set_to_none=True)


def reducer_snapshot(wrapped):
    """Observe actual reducer/gradient storage, not an estimated memory saving."""
    model = wrapped.module if isinstance(wrapped, DistributedDataParallel) else wrapped
    parameters = [p for p in model.parameters() if p.requires_grad]
    gradients = [p.grad for p in parameters if p.grad is not None]
    row = dict(
        ddp=isinstance(wrapped, DistributedDataParallel),
        trainable_parameter_bytes=sum(p.numel() * p.element_size() for p in parameters),
        gradient_bytes=sum(g.numel() * g.element_size() for g in gradients),
        gradient_tensors=len(gradients),
        gradient_view_tensors=sum(g._base is not None for g in gradients),
    )
    if row["ddp"]:
        try:
            data = wrapped._get_ddp_logging_data()
            row["reducer"] = {
                k: data[k]
                for k in (
                    "bucket_sizes", "rebuilt_bucket_sizes", "has_rebuilt_buckets",
                    "bucket_cap_bytes", "gradient_as_bucket_view", "iteration",
                    "total_parameter_size_bytes", "num_parameter_tensors",
                )
                if k in data
            }
        except Exception as exc:
            row["reducer_query_error"] = f"{type(exc).__name__}: {exc}"
    return row


def runtime_memory_policy(runtime, train_config):
    """Report environment and supported runtime queries; never set an allocator."""
    row = dict(
        rank=runtime.rank, local_rank=runtime.local_rank, device=str(runtime.device),
        torch_version=str(torch.__version__), policy=execution_policy(train_config),
        allocator_environment={
            key: os.environ.get(key)
            for key in ("PYTORCH_NPU_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
        },
        allocator_settings_verified=False,
    )
    if runtime.device.type != "cpu":
        api = getattr(torch, runtime.device.type)
        query = getattr(getattr(api, "memory", api), "get_allocator_backend", None)
        if callable(query):
            try:
                row["allocator_backend"] = query()
            except Exception as exc:
                row["allocator_query_error"] = f"{type(exc).__name__}: {exc}"
        else:
            row["allocator_backend"] = "runtime_query_unavailable"
    return row


def record_runtime_failure(runtime, directory, exc, *, phase, step):
    """Best-effort local evidence without collectives or masking the first error."""
    report = dict(
        rank=runtime.rank, local_rank=runtime.local_rank, phase=phase, step=step,
        error=f"{type(exc).__name__}: {exc}",
        traceback="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    )
    try:
        report["failure_memory"] = memory_snapshot(runtime, phase=phase, step=step)
    except Exception as memory_error:
        report["memory_query_error"] = f"{type(memory_error).__name__}: {memory_error}"
    try:
        path = Path(directory) / "runtime_failure.json"
        # A later teardown/communication error must not overwrite the root cause.
        if not path.exists():
            atomic_json(path, report)
    except Exception as write_error:
        report["evidence_write_error"] = f"{type(write_error).__name__}: {write_error}"
    print("[runtime failure] " + json.dumps(report), flush=True)
    return report


def configure_memory_policy(model, train_config):
    execution_policy(train_config)
    enabled = train_config.get("encoder_activation_checkpointing", False)
    if type(enabled) is not bool:
        raise ValueError("encoder_activation_checkpointing must be boolean")
    if enabled:
        from fvtr.models.encoders.fastvithd import FastViTHDEncoder

        if not isinstance(getattr(model, "encoder", None), FastViTHDEncoder):
            raise ValueError("Encoder recomputation requires the official FastViTHD")
        if getattr(model, "joint_finetune", None) != {"encoder_norm": "frozen_stats"}:
            raise ValueError("Encoder recomputation requires frozen_stats joint tuning")
        model.encoder.checkpoint_activations = True
    depth_enabled = train_config.get("depth_head_activation_checkpointing", False)
    if type(depth_enabled) is not bool:
        raise ValueError("depth_head_activation_checkpointing must be boolean")
    if depth_enabled:
        from fvtr.models.backend import GeometryBackend

        if not isinstance(getattr(model, "backend", None), GeometryBackend):
            raise ValueError("Depth recomputation requires GeometryBackend")
        model.backend.depth_head_activation_checkpointing = True


def memory_snapshot(runtime, *, phase, step):
    row = dict(
        rank=runtime.rank,
        local_rank=runtime.local_rank,
        device=str(runtime.device),
        phase=phase,
        step=step,
    )
    if runtime.device.type == "cpu":
        return row
    api = getattr(torch, runtime.device.type)
    free, total = api.mem_get_info()
    row.update(
        allocated_bytes=api.memory_allocated(),
        reserved_bytes=api.memory_reserved(),
        peak_allocated_bytes=api.max_memory_allocated(),
        peak_reserved_bytes=api.max_memory_reserved(),
        free_bytes=int(free),
        total_bytes=int(total),
    )
    row["peak_reserved_fraction"] = row["peak_reserved_bytes"] / total
    return row


def check_memory(runtime, directory, *, phase, step, limit):
    """Write local evidence before collectives; failures include every device."""
    row = memory_snapshot(runtime, phase=phase, step=step)
    row["limit_fraction"] = limit
    atomic_json(directory / "memory_status.json", row)
    with (directory / "memory_stages.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    exceeded = row.get("peak_reserved_fraction", 0) > limit
    if runtime.reduce(int(exceeded), maximum=True).item():
        rows = runtime.all_objects(row)
        report = dict(status="failed", phase=phase, step=step, ranks=rows)
        atomic_json(directory / "memory_failure.json", report)
        raise RuntimeError(
            "Longrun memory safety margin exceeded: " + json.dumps(report)
        )
    return row
