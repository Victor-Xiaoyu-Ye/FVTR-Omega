"""Disposable, full-topology shape probe before any dataset preparation.

Uses the real model, pinned initialization, loss, optimizer and evaluation code.
Synthetic inputs are capacity evidence only, never a data/quality acceptance test.
No trained state or training RNG crosses the process boundary into the real run.
"""

import contextlib
import copy
import json
import math
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from fvtr.io.artifacts import atomic_json, restore_checkpoint, save_checkpoint, sha256
from fvtr.io.storage import Storage
from fvtr.losses import scene_points
from fvtr.models import build_model
from fvtr.models.full_initialization import (
    full_model_metadata,
    initialize_full_model,
    validate_full_model_source,
)

from .evaluation import evaluate
from .evaluation_specs import config_for_evaluation
from .longrun import resource_report, source_fingerprint, validate_longrun
from .memory import (
    check_memory, configure_memory_policy, record_runtime_failure,
    reducer_snapshot, release_gradients, runtime_memory_policy, wrap_distributed,
)
from .optimizer import build_optimizer, group_statistics
from .runtime import Runtime
from .trainer import move
from .scene_parallel import configure_scene_training, evaluation_context, shard_training_batch, training_loss


class CapacityData:
    """Dense deterministic synthetic geometry; never reads a training scene."""

    def __init__(self, config, views, world):
        self.resolution = config["data"]["resolution"]
        self.content_resolution = config["data"].get(
            "content_resolution", self.resolution
        )
        self.views, self.windows = views, [None] * world

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        h, w = self.resolution
        generator = torch.Generator().manual_seed(7163 + index)
        k = torch.tensor([[w, 0.0, w / 2], [0.0, w, h / 2], [0.0, 0.0, 1.0]])
        poses = torch.eye(4).repeat(self.views, 1, 1)
        poses[:, 0, 3] = torch.arange(self.views) * 0.02
        valid = torch.zeros(self.views, h, w, dtype=torch.bool)
        ch, cw = self.content_resolution
        top, left = (h - ch) // 2, (w - cw) // 2
        valid[:, top : top + ch, left : left + cw] = True
        depth = 1.5 + torch.rand(self.views, h, w, generator=generator)
        return dict(
            images=torch.rand(self.views, 3, h, w, generator=generator),
            depth=depth,
            valid=valid,
            intrinsics=k.repeat(self.views, 1, 1),
            camera_to_world=poses,
            scene_id="synthetic_capacity_only",
            frame_ids=[str(i) for i in range(self.views)],
            reference_index=0,
            bytes_read=0,
        )


def _assert_state_equal(actual, expected, name):
    if isinstance(expected, torch.Tensor):
        if not torch.equal(actual.detach().cpu(), expected.detach().cpu()):
            raise ValueError(f"Capacity checkpoint roundtrip differs: {name}")
    elif isinstance(expected, np.ndarray):
        if not np.array_equal(actual, expected):
            raise ValueError(f"Capacity checkpoint roundtrip differs: {name}")
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Capacity checkpoint keys differ: {name}")
        for key in expected:
            _assert_state_equal(actual[key], expected[key], f"{name}.{key}")
    elif isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            raise ValueError(f"Capacity checkpoint length differs: {name}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            _assert_state_equal(a, b, f"{name}.{i}")
    elif actual != expected:
        raise ValueError(f"Capacity checkpoint roundtrip differs: {name}")


def checkpoint_roundtrip(model, optimizer, scheduler, rt, directory, step, record):
    """Real local save/SHA/load/restore in disposable node-local directories.

    One writer per node, as nodes do not share local storage. No publication,
    formal run pointers or state is retained. Remote I/O is deliberately untested.
    """
    rt.sync()
    start = time.perf_counter()
    temporary = None
    loaded = None
    completed = False
    try:
        if rt.local_rank == 0:
            scratch = directory.parent.parent / ".checkpoint-cache"
            scratch.mkdir(parents=True, exist_ok=True)
            temporary = tempfile.TemporaryDirectory(prefix=".capacity-state-", dir=scratch)
        roots = rt.all_objects(temporary.name if temporary else None)
        root = Path(roots[rt.rank - rt.local_rank])
        rng = rt.all_objects(rt.rng_state())
        record("before_checkpoint_save")
        tick = time.perf_counter()
        pointer = None
        if rt.local_rank == 0:
            publisher = SimpleNamespace(source=root, lock=threading.RLock(), retention=None)
            pointer = save_checkpoint(publisher, dict(
                schema="fvtr-state-v1", step=step, contract_sha256="disposable-capacity",
                model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), rng_by_rank=rng,
            ), step)
        pointers = rt.all_objects(pointer)
        pointer = pointers[rt.rank - rt.local_rank]
        rt.sync()
        save_seconds = float(rt.reduce(time.perf_counter() - tick, maximum=True))
        record("after_checkpoint_save")
        tick = time.perf_counter()
        loaded, _ = restore_checkpoint(
            Storage("local"), root / f"restore-rank{rt.rank}", [],
            "disposable-capacity", pinned_pointer=pointer,
            prepared_path=root / pointer["path"],
        )
        rt.sync()
        load_seconds = float(rt.reduce(time.perf_counter() - tick, maximum=True))
        record("after_checkpoint_load")
        # Verify the saved bytes before deliberately perturbing the disposable
        # model/state. Never allocate a second accelerator-sized model or Adam.
        for name, value in (("model", model.state_dict()), ("optimizer", optimizer.state_dict()),
                            ("scheduler", scheduler.state_dict())):
            _assert_state_equal(value, loaded[name], name)
        tick = time.perf_counter()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        optimizer.state.clear()
        scheduler.last_epoch = -1
        rt.seed(91583)
        model.load_state_dict(loaded["model"], strict=True)
        optimizer.load_state_dict(loaded["optimizer"])
        scheduler.load_state_dict(loaded["scheduler"])
        rt.restore_rng(loaded["rng_by_rank"][rt.rank])
        rt.sync()
        restore_seconds = float(rt.reduce(time.perf_counter() - tick, maximum=True))
        record("after_checkpoint_restore")
        for name, value in (("model", model.state_dict()), ("optimizer", optimizer.state_dict()),
                            ("scheduler", scheduler.state_dict()), ("rng", rt.rng_state())):
            expected = loaded["rng_by_rank"][rt.rank] if name == "rng" else loaded[name]
            _assert_state_equal(value, expected, name)
        # CPU Adam state may alias the mmap backing (including accelerator Adam
        # step scalars); detach it before deleting the temporary files on Windows.
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                    state[key] = value.clone()
        del expected, value, loaded
        rt.sync()
        seconds = float(rt.reduce(time.perf_counter() - start, maximum=True))
        completed = True
        return dict(status="passed", seconds=seconds, save_seconds=save_seconds,
                    load_seconds=load_seconds, restore_seconds=restore_seconds,
                    bytes=pointer["bytes"], verified=["model", "optimizer", "scheduler", "rng"],
                    disposable=True, remote_publication_tested=False)
    finally:
        # Peers must have closed their mappings before a node leader unlinks.
        # On failure avoid a new collective that would mask the original cause.
        if completed:
            rt.barrier()
        if temporary is not None:
            try:
                temporary.cleanup()
            except Exception:
                if completed:
                    raise
                # A failed load/restore may still hold mapped tensors in its
                # traceback. Preserve that first cause rather than a cleanup error.
                print("[capacity] temporary state cleanup failed after original error", flush=True)


def probe(config, directory, updates=3):
    if type(updates) is not int or updates < 3:
        raise ValueError("Capacity requires at least three optimizer updates")
    cfg = copy.deepcopy(config)
    safety = validate_longrun(cfg["longrun"])
    rt = Runtime(cfg["runtime"]["device"])
    directory = Path(directory) / f"rank{rt.rank}"
    directory.mkdir(parents=True, exist_ok=True)
    history, phase, step = [], "setup", 0
    full_update_timings, evaluation_timings, reducer_history = [], [], []
    identity = None
    failure = None
    limit = safety["max_device_memory_fraction"]
    source_tree = source_fingerprint(include_inventory=True)
    started = time.monotonic()

    def record(label):
        nonlocal phase
        phase = label
        rt.sync()
        row = check_memory(rt, directory, phase=phase, step=step, limit=limit)
        history.append(row)
        atomic_json(directory / "memory_history.json", history)
        if rt.rank == 0:
            print("[capacity] " + json.dumps(row), flush=True)

    try:
        rt.require_consensus(source_tree["sha256"], "Capacity source tree")
        identity = dict(
            model={
                k: v for k, v in cfg["model"].items() if not k.endswith("_checkpoint")
            },
            train=cfg["train"],
            resolution=cfg["data"]["resolution"],
            content_resolution=cfg["data"].get("content_resolution"),
            views=cfg["data"]["views"],
            world=rt.world,
            memory_limit=limit,
            initialization_sha256=cfg.get("initialization", {}).get("expected_source_sha256"),
            scientific_source=safety["scientific_source"],
        )
        rt.require_consensus(identity, "Capacity policy")
        atomic_json(directory / "policy.json", identity)
        allocator = runtime_memory_policy(rt, cfg["train"])
        atomic_json(directory / "memory_runtime.json", allocator)
        print("[memory runtime] " + json.dumps(allocator), flush=True)
        record("before_model_load")
        phase = "model_load"
        if rt.rank == 0:
            print(
                "[capacity policy] "
                + json.dumps(
                    dict(
                        views=identity["views"],
                        resolution=identity["resolution"],
                        updates=updates,
                        encoder_recompute=(
                            "block"
                            if cfg["train"].get("encoder_activation_checkpointing")
                            else "off"
                        ),
                        depth_recompute=(
                            "per_frame"
                            if cfg["train"].get("depth_head_activation_checkpointing")
                            else "off"
                        ),
                        scientific_source=identity["scientific_source"],
                    )
                ),
                flush=True,
            )
        rt.seed(cfg["train"]["seed"])
        model = build_model(cfg["model"])
        from .quality import configure_quality_training

        configure_quality_training(model, cfg["train"])
        configure_memory_policy(model, cfg["train"])
        resources = resource_report(
            model, directory, rt, cfg["longrun"], cfg["data"], cfg["train"]
        )
        atomic_json(directory / "resources.json", resources)
        hashes = {
            f"{k}_sha256": sha256(cfg["model"][f"{k}_checkpoint"])
            for k in ("encoder", "omega")
        }
        if cfg.get("initialization"):
            metadata, _ = full_model_metadata(
                cfg["initialization"]["full_model_receipt"], cfg["model"]
            )
            validate_full_model_source(metadata, cfg["initialization"])
            initialize_full_model(
                model, cfg["initialization"]["full_model_receipt"], cfg["model"], hashes
            )
        elif cfg.get("capacity_initialization") != "pretrained_base":
            raise ValueError("Fresh-base capacity requires explicit capacity_initialization=pretrained_base")
        identity["base_hashes"] = hashes
        rt.require_consensus(hashes, "Capacity base checkpoint hashes")
        atomic_json(directory / "policy.json", identity)
        model.to(rt.device)
        parallel = configure_scene_training(model, cfg, rt)
        scene_rank = parallel.scene_rank if parallel else rt.rank
        scene_world = parallel.scene_world if parallel else rt.world
        optimizer, audit = build_optimizer(model, cfg["train"])
        wrapped = wrap_distributed(model, rt, cfg["train"])
        total, warm = cfg["train"]["steps"], cfg["train"]["warmup_steps"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (
            min(1, (s + 1) / max(1, warm))
            * (0.1 + 0.9 * (1 + math.cos(math.pi * min(s, total) / max(1, total))) / 2)
        ))
        reducer_history.append(dict(step=0, phase="loaded", **reducer_snapshot(wrapped)))
        atomic_json(directory / "reducer.json", reducer_history)
        print("[DDP runtime] " + json.dumps(reducer_history[-1]), flush=True)
        params = [p for p in model.parameters() if p.requires_grad]
        record("loaded")
        dataset = CapacityData(cfg, cfg["data"]["views"], rt.world)
        accum = cfg["train"].get("accumulation_steps", 1)
        scenes = cfg["train"]["scenes_per_rank"]

        def validation(label):
            nonlocal phase
            rt.sync()
            tick = time.perf_counter()
            # Same evaluation kernels (including detail/skip-off/point previews)
            # on one synthetic window per rank, with all optimizer state resident.
            for views in dict.fromkeys(
                [
                    cfg["data"]["views"],
                    *(
                        e["views"]
                        for e in cfg.get("evaluation", {}).get("additional", [])
                    ),
                ]
            ):
                phase = f"{label}_{views}v"
                ecfg = config_for_evaluation(
                    cfg,
                    {"name": f"{views}v", "views": views},
                    primary=(views == cfg["data"]["views"]),
                )
                ecfg["evaluation"].pop("scene_groups", None)
                ecfg["evaluation"]["preview_sample_indices"] = list(range(rt.world))
                ecfg["evaluation"]["preview_views"] = views
                publisher = SimpleNamespace(
                    source=directory / phase, lock=threading.RLock()
                )
                with evaluation_context(model, parallel):
                    evaluate(
                        model, CapacityData(cfg, views, rt.world), ecfg, rt,
                        publisher, step, move, preview_writer=capacity_preview,
                    )
                record(phase)
            rt.sync()
            local_seconds = time.perf_counter() - tick
            evaluation_timings.append(dict(
                phase=label, seconds=float(rt.reduce(local_seconds, maximum=True)),
                local_seconds=local_seconds,
                synthetic_windows_per_view_per_rank=1,
            ))
            atomic_json(directory / "evaluation_timings.json", evaluation_timings)

        validation("initial_evaluation")
        for step in range(1, updates + 1):
            model.train()
            rt.sync()
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            phase = "training_input"
            for micro in range(accum):
                cpu = torch.utils.data.default_collate(
                    [
                        dataset[scene_rank * scenes + i + (step * accum + micro) * scene_world]
                        for i in range(scenes)
                    ]
                )
                batch = move(shard_training_batch(cpu, parallel), rt.device)
                context = (
                    wrapped.no_sync()
                    if rt.world > 1 and micro < accum - 1
                    else contextlib.nullcontext()
                )
                record(f"micro{micro}_before_forward")
                with context:
                    phase = f"micro{micro}_forward"
                    with torch.autocast(
                        device_type=rt.device.type,
                        dtype=torch.bfloat16,
                        enabled=cfg["train"]["bf16"],
                    ):
                        prediction = wrapped(batch["images"])
                    record(f"micro{micro}_after_forward")
                    phase = f"micro{micro}_loss"
                    loss, metrics, target = training_loss(
                        prediction,
                        batch,
                        cfg["train"]["loss_weights"],
                        pose_metrics=cfg["train"].get("pose_metrics", False),
                        parallel=parallel,
                    )
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Nonfinite capacity loss")
                    record(f"micro{micro}_after_loss")
                    phase = f"micro{micro}_backward"
                    (loss / accum).backward()
                del prediction, target, loss, metrics, batch, cpu
                record(f"micro{micro}_after_backward")
            record("after_backward")
            reducer_history.append(dict(step=step, phase="after_backward", **reducer_snapshot(wrapped)))
            atomic_json(directory / "reducer.json", reducer_history)
            phase = "gradient_diagnostics_clip"
            if audit:
                group_statistics(optimizer)
            torch.nn.utils.clip_grad_norm_(
                params, cfg["train"]["gradient_clip"], error_if_nonfinite=True
            )
            record("before_optimizer")
            phase = "optimizer_step"
            optimizer.step()
            release_gradients(optimizer, cfg["train"])
            scheduler.step()
            record("after_optimizer")
            reducer_history.append(dict(step=step, phase="after_optimizer", **reducer_snapshot(wrapped)))
            atomic_json(directory / "reducer.json", reducer_history)
            rt.sync()
            local_seconds = time.perf_counter() - tick
            full_update_timings.append(dict(
                step=step, seconds=float(rt.reduce(local_seconds, maximum=True)),
                local_seconds=local_seconds, accumulation_steps=accum,
                first_adam_update=(step == 1),
            ))
            atomic_json(directory / "full_update_timings.json", full_update_timings)
        validation("resident_optimizer_evaluation")
        phase = "checkpoint_roundtrip"
        roundtrip = checkpoint_roundtrip(model, optimizer, scheduler, rt, directory, step, record)
        report = dict(
            status="passed",
            evidence="synthetic_shape_capacity_only",
            identity=identity,
            updates=updates,
            rank=rt.rank,
            elapsed_seconds=time.monotonic() - started,
            full_update_timings=full_update_timings,
            full_update_seconds_max=max(row["seconds"] for row in full_update_timings),
            update_timing_scope="synchronized global max; includes synthetic input construction/transfer, accumulation, diagnostics, clip, Adam, scheduler, release and probe instrumentation; excludes evaluation/save and real data I/O",
            evaluation_timings=evaluation_timings,
            checkpoint_roundtrip=roundtrip,
            memory_runtime=allocator,
            reducer_history=reducer_history,
            history=history,
            optimizer_state_tensors=len(optimizer.state),
            no_quality_claim=True,
            no_state_reused=True,
            source_tree=source_tree,
            base_hashes=hashes,
        )
        atomic_json(directory / "result.json", report)
        rt.barrier()
        return report
    except Exception as exc:
        failure = exc
        evidence = record_runtime_failure(rt, directory, exc, phase=phase, step=step)
        report = dict(
            **evidence,
            status="failed",
            history=history,
            full_update_timings=full_update_timings,
            evaluation_timings=evaluation_timings,
            reducer_history=reducer_history,
            elapsed_seconds=time.monotonic() - started,
            source_tree=source_tree,
            identity=identity,
        )
        try:
            atomic_json(directory / "result.json", report)
        except Exception as write_error:
            print(f"[capacity] failed to write result: {write_error}", flush=True)
        raise
    finally:
        try:
            rt.close()
        except Exception as close_error:
            if failure is None:
                raise
            print(f"[capacity] secondary runtime close error: {close_error}", flush=True)


def capacity_preview(publisher, step, batch, prediction, target, **kwargs):
    """Exercise the device point-cloud path, omit synthetic PNG/PLY/NPZ exports."""
    if kwargs.get("scene_preview"):
        points = scene_points(
            prediction["depth"], prediction["extrinsics"], prediction["intrinsics"]
        )
        points[0].detach().cpu()
