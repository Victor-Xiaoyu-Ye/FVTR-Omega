"""Disposable, full-topology shape probe before any dataset preparation.

Uses the real model, pinned initialization, loss, optimizer and evaluation code.
Synthetic inputs are capacity evidence only, never a data/quality acceptance test.
No trained state or training RNG crosses the process boundary into the real run.
"""

import contextlib
import copy
import json
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.parallel import DistributedDataParallel

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.losses import reconstruction_loss, scene_points
from fvtr.models import build_model
from fvtr.models.full_initialization import (
    full_model_metadata,
    initialize_full_model,
    validate_full_model_source,
)

from .evaluation import evaluate
from .evaluation_specs import config_for_evaluation
from .longrun import resource_report, source_fingerprint, validate_longrun
from .memory import check_memory, configure_memory_policy, memory_snapshot
from .optimizer import build_optimizer, group_statistics
from .runtime import Runtime
from .trainer import move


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


def probe(config, directory, updates=3):
    if type(updates) is not int or updates < 3:
        raise ValueError("Capacity requires at least three optimizer updates")
    cfg = copy.deepcopy(config)
    safety = validate_longrun(cfg["longrun"])
    rt = Runtime(cfg["runtime"]["device"])
    directory = Path(directory) / f"rank{rt.rank}"
    directory.mkdir(parents=True, exist_ok=True)
    history, phase, step = [], "setup", 0
    identity = None
    limit = safety["max_device_memory_fraction"]
    source_tree = source_fingerprint()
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
            initialization_sha256=cfg["initialization"]["expected_source_sha256"],
            scientific_source=safety["scientific_source"],
        )
        rt.require_consensus(identity, "Capacity policy")
        atomic_json(directory / "policy.json", identity)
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
        metadata, _ = full_model_metadata(
            cfg["initialization"]["full_model_receipt"], cfg["model"]
        )
        validate_full_model_source(metadata, cfg["initialization"])
        hashes = {
            f"{k}_sha256": sha256(cfg["model"][f"{k}_checkpoint"])
            for k in ("encoder", "omega")
        }
        initialize_full_model(
            model, cfg["initialization"]["full_model_receipt"], cfg["model"], hashes
        )
        model.to(rt.device)
        optimizer, audit = build_optimizer(model, cfg["train"])
        wrapped = (
            DistributedDataParallel(
                model,
                device_ids=None if rt.device.type == "cpu" else [rt.local_rank],
                broadcast_buffers=False,
            )
            if rt.world > 1
            else model
        )
        params = [p for p in model.parameters() if p.requires_grad]
        record("loaded")
        dataset = CapacityData(cfg, cfg["data"]["views"], rt.world)
        accum = cfg["train"].get("accumulation_steps", 1)
        scenes = cfg["train"]["scenes_per_rank"]

        def validation(label):
            nonlocal phase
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
                evaluate(
                    model,
                    CapacityData(cfg, views, rt.world),
                    ecfg,
                    rt,
                    publisher,
                    step,
                    move,
                    preview_writer=capacity_preview,
                )
                record(phase)

        validation("initial_evaluation")
        for step in range(1, updates + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            phase = "training_forward_backward"
            for micro in range(accum):
                cpu = torch.utils.data.default_collate(
                    [
                        dataset[rt.rank * scenes + i + step * rt.world]
                        for i in range(scenes)
                    ]
                )
                batch = move(cpu, rt.device)
                context = (
                    wrapped.no_sync()
                    if rt.world > 1 and micro < accum - 1
                    else contextlib.nullcontext()
                )
                with context:
                    with torch.autocast(
                        device_type=rt.device.type,
                        dtype=torch.bfloat16,
                        enabled=cfg["train"]["bf16"],
                    ):
                        prediction = wrapped(batch["images"])
                    loss, metrics, target = reconstruction_loss(
                        prediction,
                        batch,
                        cfg["train"]["loss_weights"],
                        pose_metrics=cfg["train"].get("pose_metrics", False),
                    )
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Nonfinite capacity loss")
                    (loss / accum).backward()
                del prediction, target, loss, metrics, batch, cpu
            record("after_backward")
            if audit:
                group_statistics(optimizer)
            torch.nn.utils.clip_grad_norm_(
                params, cfg["train"]["gradient_clip"], error_if_nonfinite=True
            )
            # Same warmup/cosine LR as the first real updates.
            factor = min(1.0, step / max(1, cfg["train"]["warmup_steps"])) * (
                0.1
                + 0.9 * (1 + math.cos(math.pi * (step - 1) / cfg["train"]["steps"])) / 2
            )
            for group, spec in zip(
                optimizer.param_groups,
                cfg["train"].get(
                    "parameter_groups",
                    [{"learning_rate": cfg["train"]["learning_rate"]}],
                ),
            ):
                group["lr"] = spec["learning_rate"] * factor
            phase = "optimizer_step"
            optimizer.step()
            record("after_optimizer")
        validation("resident_optimizer_evaluation")
        report = dict(
            status="passed",
            evidence="synthetic_shape_capacity_only",
            identity=identity,
            updates=updates,
            rank=rt.rank,
            elapsed_seconds=time.monotonic() - started,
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
        report = dict(
            status="failed",
            rank=rt.rank,
            phase=phase,
            step=step,
            error=f"{type(exc).__name__}: {exc}",
            history=history,
            source_tree=source_tree,
            identity=identity,
        )
        try:
            report["failure_memory"] = memory_snapshot(rt, phase=phase, step=step)
        except Exception as memory_error:
            report["memory_query_error"] = str(memory_error)
        atomic_json(directory / "result.json", report)
        raise
    finally:
        rt.close()


def capacity_preview(publisher, step, batch, prediction, target, **kwargs):
    """Exercise the device point-cloud path, omit synthetic PNG/PLY/NPZ exports."""
    if kwargs.get("scene_preview"):
        points = scene_points(
            prediction["depth"], prediction["extrinsics"], prediction["intrinsics"]
        )
        points[0].detach().cpu()
