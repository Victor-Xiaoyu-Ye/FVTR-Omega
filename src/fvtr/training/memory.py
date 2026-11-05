"""Explicit recomputation policy and rank-local evidence for capacity failures."""

import json

import torch

from fvtr.io.artifacts import atomic_json


def configure_memory_policy(model, train_config):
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
    exceeded = row.get("peak_reserved_fraction", 0) > limit
    if runtime.reduce(int(exceeded), maximum=True).item():
        rows = runtime.all_objects(row)
        report = dict(status="failed", phase=phase, step=step, ranks=rows)
        atomic_json(directory / "memory_failure.json", report)
        raise RuntimeError(
            "Longrun memory safety margin exceeded: " + json.dumps(report)
        )
    return row
