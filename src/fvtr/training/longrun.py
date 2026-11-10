"""Opt-in safeguards for a long experiment; no change to legacy run contracts."""

import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import threading
import time


def source_fingerprint(project=None, scientific_only=False, *, include_inventory=False):
    project = Path(project or Path(__file__).resolve().parents[3])
    files = []
    for directory in ("src", "scripts", "third_party", "configs"):
        files.extend(
            p
            for p in (project / directory).rglob("*")
            if p.is_file() and p.suffix in (".py", ".sh", ".yaml", ".json")
        )
    files.extend(project / name for name in ("requirements.txt", "pyproject.toml"))
    if scientific_only:
        prefixes = (
            "src/fvtr/models/", "src/fvtr/data/", "src/fvtr/parallel/", "third_party/"
        )
        names = {
            "src/fvtr/geometry.py",
            "src/fvtr/losses.py",
            "src/fvtr/detail_losses.py",
            "src/fvtr/quality_losses.py",
            "src/fvtr/sp_geometry.py",
            "src/fvtr/sp_losses.py",
            "src/fvtr/training/quality.py",
            "src/fvtr/training/quality_diagnostics.py",
            "src/fvtr/pose_metrics.py",
            "src/fvtr/training/optimizer.py",
            "src/fvtr/training/trainer.py",
            "src/fvtr/training/runtime.py",
            "src/fvtr/training/scene_parallel.py",
            "src/fvtr/training/memory.py",
            "src/fvtr/training/evaluation.py",
            "src/fvtr/training/evaluation_groups.py",
            "src/fvtr/training/evaluation_specs.py",
            "src/fvtr/training/evaluation_protocol.py",
            "src/fvtr/training/depth_detail.py",
            "src/fvtr/training/refinement.py",
        }
        files = [
            p
            for p in files
            if p.relative_to(project).as_posix().startswith(prefixes)
            or p.relative_to(project).as_posix() in names
        ]
    digest = hashlib.sha256()
    inventory = []
    for path in sorted(files):
        name = path.relative_to(project).as_posix().encode()
        payload = path.read_bytes().replace(b"\r\n", b"\n")
        file_hash = hashlib.sha256(payload)
        digest.update(len(name).to_bytes(8, "big") + name)
        digest.update(file_hash.digest())
        if include_inventory:
            inventory.append(
                dict(
                    path=name.decode(),
                    sha256=file_hash.hexdigest(),
                    normalized_bytes=len(payload),
                )
            )
    result = dict(sha256=digest.hexdigest(), files=len(files), version=1)
    if include_inventory:
        result["inventory"] = inventory
        result["normalization"] = (
            "CRLF-to-LF; relative POSIX paths; no node-local paths"
        )
    return result


def loader_options(config):
    workers = config["workers"]
    timeout = config.get("loader_timeout_seconds", 0)
    if type(workers) is not int or workers < 0 or timeout < 0:
        raise ValueError("Invalid loader workers/timeout")
    if not workers:
        if timeout:
            raise ValueError("Loader timeout requires worker processes")
        return {}
    prefetch = config.get("prefetch_factor", 2)
    if type(prefetch) is not int or prefetch < 1:
        raise ValueError("prefetch_factor must be a positive integer")
    result = dict(prefetch_factor=prefetch, persistent_workers=True, timeout=timeout)
    if config.get("loader_context"):
        if config["loader_context"] not in ("spawn", "forkserver"):
            raise ValueError(
                "Explicit accelerator loader context must be spawn/forkserver"
            )
        result["multiprocessing_context"] = config["loader_context"]
    return result


def next_batch(batches, runtime):
    # All ranks participate before anyone enters model forward/backward.
    batch, error = None, None
    try:
        batch = next(batches)
    except Exception as exc:
        error = f"rank={runtime.rank}: {type(exc).__name__}: {exc}"
    if runtime.reduce(int(error is not None), maximum=True).item():
        raise RuntimeError(
            f"Data batch failed on one or more ranks: {runtime.all_objects(error)}"
        )
    return batch


def run_cpu_task(
    runtime, action, *, active, label, timeout_seconds=3600, poll_seconds=5
):
    """Run CPU-only I/O while every rank keeps its collectives responsive.

    The action must not access devices or distributed APIs. Only its completion
    and error status is exchanged; its result stays on the active rank. A timeout
    cannot interrupt an SDK call safely, so callers must exit after failure.
    """
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
        or isinstance(poll_seconds, bool)
        or not isinstance(poll_seconds, (int, float))
        or not math.isfinite(poll_seconds)
        or not 0 <= poll_seconds <= 60
    ):
        raise ValueError(
            "Require a positive finite timeout and poll_seconds in [0, 60]"
        )
    result = dict(done=not active, error=None, value=None)

    def execute():
        try:
            result["value"] = action()
        except BaseException as exc:
            result["error"] = f"rank={runtime.rank}: {type(exc).__name__}: {exc}"
        finally:
            result["done"] = True

    if active:
        try:
            threading.Thread(target=execute, daemon=True).start()
        except Exception as exc:
            result.update(
                done=True, error=f"rank={runtime.rank}: cannot start I/O worker: {exc}"
            )
    deadline = time.monotonic() + timeout_seconds
    while True:
        states = runtime.all_objects({key: result[key] for key in ("done", "error")})
        if any(state["error"] for state in states):
            raise IOError(f"{label} failed: {states}")
        if all(state["done"] for state in states):
            return result["value"]
        timed_out = runtime.reduce(
            int(time.monotonic() >= deadline), maximum=True
        ).item()
        if timed_out:
            raise TimeoutError(f"{label} exceeded its time budget; exit this process")
        time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))


def stage_node_checkpoint(
    runtime, storage, shared, pointer, roots, timeout_seconds=3600, poll_seconds=5
):
    """Download once per node while keeping short distributed collectives live."""
    from fvtr.io.artifacts import sha256, stage_checked
    from fvtr.io.storage import join

    shared = Path(shared)

    def stage():
        if not shared.exists() or sha256(shared) != pointer["sha256"]:
            stage_checked(
                storage,
                shared,
                [join(root, pointer["path"]) for root in roots],
                pointer["sha256"],
            )
        # Previous torchrun workers have exited; only this disposable cache is pruned.
        if shared.parent.name == ".checkpoint-cache":
            cache_root = shared.parent.resolve()
            for old in shared.parent.glob("*.pt"):
                if old != shared and re.fullmatch(r"[0-9a-f]{64}\.pt", old.name):
                    if old.resolve().parent != cache_root or old.is_symlink():
                        raise ValueError("Resume cache path escaped its directory")
                    old.unlink()

    return run_cpu_task(
        runtime,
        stage,
        active=runtime.local_rank == 0,
        label="Pinned node-local resume staging",
        timeout_seconds=timeout_seconds,
        poll_seconds=poll_seconds,
    )


def resource_report(
    model, output, runtime, config, data_config=None, train_config=None
):
    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # FP32 parameters plus two FP32 Adam moments. Extra allowance includes RNG,
    # persistent buffers, selections, in-flight publication and a resume cache.
    state_bytes = 4 * (parameters + 2 * trainable)
    keep = config["local_keep_last"]
    required = max(
        config.get("minimum_free_gib", 0) * 1024**3,
        state_bytes * (keep + 9 if runtime.rank == 0 else 4),
    )
    free = shutil.disk_usage(output).free
    report = dict(
        rank=runtime.rank,
        estimated_checkpoint_bytes=state_bytes,
        required_free_bytes=required,
        free_bytes=free,
    )
    if free < required:
        raise OSError(f"Insufficient local checkpoint space: {json.dumps(report)}")
    if runtime.device.type != "cpu":
        import torch

        device_api = getattr(torch, runtime.device.type)
        free_device, total_device = device_api.mem_get_info()
        report.update(device_free_bytes=free_device, device_total_bytes=total_device)
    if data_config and train_config and Path("/dev/shm").is_dir():
        h, w = data_config["resolution"]
        views = max(data_config.get("view_counts") or [data_config["views"]])
        sp_size = getattr(model, "scene_parallel_size", 1)
        if views % sp_size:
            raise ValueError("Loader scene size must divide evenly over SP owners")
        views //= sp_size
        processes = int(os.getenv("LOCAL_WORLD_SIZE", "1"))
        prefetched = (
            train_config["workers"] * train_config.get("prefetch_factor", 2) + 2
        )
        # RGB FP32, depth FP32, boolean mask, plus margin for IPC/camera tensors.
        shm_needed = int(processes * prefetched * views * h * w * 17 * 1.5)
        shm_free = shutil.disk_usage("/dev/shm").free
        report.update(
            shared_memory_required_bytes=shm_needed, shared_memory_free_bytes=shm_free
        )
        report["loader_frames_per_owner"] = views
        if shm_free < shm_needed:
            raise OSError(
                f"Insufficient /dev/shm for loader prefetch: {json.dumps(report)}"
            )
    return report


def validate_longrun(config):
    if config.get("version") != 1:
        raise ValueError("Unsupported longrun safeguard version")
    if type(config.get("local_keep_last")) is not int or config["local_keep_last"] < 2:
        raise ValueError("Long runs retain at least two latest checkpoints locally")
    if config.get("publication_timeout_seconds", 0) < 60:
        raise ValueError("Longrun publication timeout must be at least 60 seconds")
    if not 0 < config.get("max_device_memory_fraction", 0) < 1:
        raise ValueError("Longrun memory margin must be between zero and one")
    return dict(config, scientific_source=source_fingerprint(scientific_only=True))
