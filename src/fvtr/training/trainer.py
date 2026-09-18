"""Deterministic-index DDP baseline with full state resume and dual publication."""

import contextlib
import copy
import hashlib
import json
import math
from pathlib import Path
import signal
import time
import uuid

import torch
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel

from fvtr.data.dl3dv import DL3DVOnline
from fvtr.data.sampling import geometry_sampling_policy
from fvtr.io.artifacts import (
    Publisher,
    atomic_json,
    save_checkpoint,
    restore_checkpoint,
    sha256,
)
from fvtr.io.storage import Storage
from fvtr.losses import reconstruction_loss
from fvtr.models import build_model
from .runtime import Runtime
from .observability import append_metrics, dashboard, training_throughput
from .evaluation import evaluate as evaluate_model
from .sampling_log import record_geometry_sampling
from fvtr.models.initialization import adapter_metadata, initialize_adapter


class IndexedBatches:
    def __init__(self, start, total, batch, rank, world):
        self.start, self.total, self.batch, self.rank, self.world = (
            start,
            total,
            batch,
            rank,
            world,
        )

    def __iter__(self):
        for micro in range(self.start, self.total):
            base = (micro * self.world + self.rank) * self.batch
            yield list(range(base, base + self.batch))

    def __len__(self):
        return self.total - self.start


def move(batch, device):
    return {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def train(config, stop_after=0):
    cfg = copy.deepcopy(config)
    rt = Runtime(cfg["runtime"]["device"])
    rt.seed(cfg["train"]["seed"])
    output = Path(cfg["runtime"]["output_dir"])
    storage = Storage(cfg["data"].get("backend", "auto"))
    roots = cfg["runtime"]["destinations"]
    if cfg["runtime"].get("require_dual_write", True) and len(set(roots)) != 2:
        raise ValueError("Exactly two distinct output destinations are required")
    trainset = DL3DVOnline(split="train", **cfg["data"])
    eval_config = cfg.get("evaluation", {})
    evalset = DL3DVOnline(
        split="val",
        **cfg["data"],
        **(
            {"window_manifest": eval_config["windows"]}
            if eval_config.get("windows")
            else {}
        ),
    )
    contract = {
        "schema": "fvtr-training-v1",
        "model": {
            k: v for k, v in cfg["model"].items() if not k.endswith("_checkpoint")
        },
        "train": cfg["train"],
        "resolution": cfg["data"]["resolution"],
        "views": cfg["data"]["views"],
        "data_seed": cfg["data"]["seed"],
        "max_stride": cfg["data"]["max_stride"],
        "manifest_sha256": trainset.fingerprint,
        "world_size": rt.world,
        "encoder_sha256": sha256(cfg["model"]["encoder_checkpoint"]),
        "omega_sha256": sha256(cfg["model"]["omega_checkpoint"]),
    }
    initialization = cfg.get("initialization", {}).get("adapter_metadata")
    if eval_config or initialization:
        contract["schema"] = "fvtr-training-v2"
        contract["evaluation"] = dict(
            window_sha256=getattr(evalset, "window_fingerprint", None),
            at_start=eval_config.get("at_start", False),
        )
        contract["min_valid_fraction"] = cfg["data"].get("min_valid_fraction", 0.01)
        if initialization:
            meta, _ = adapter_metadata(initialization, cfg["model"], contract)
            contract["initialization"] = meta
    geometry_sampling = geometry_sampling_policy(cfg["data"].get("invalid_geometry"))
    resample_geometry = geometry_sampling["policy"] != "error"
    if resample_geometry:
        contract["schema"] = "fvtr-training-v3"
        contract["training_geometry_sampling"] = geometry_sampling
        contract["min_valid_fraction"] = cfg["data"].get("min_valid_fraction", 0.01)
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    try:
        rt.require_consensus(digest, "Training contract")
    except Exception:
        rt.close()
        raise
    resume = cfg["runtime"].get("resume", False)
    if not resume:
        error = None
        if rt.rank == 0:
            try:
                if (output / "latest.json").exists() or (
                    output / "metrics.jsonl"
                ).exists():
                    raise FileExistsError("Existing local run; use explicit resume")
                for root in roots:
                    # Checkpoint pointer read errors distinguish not found from permission errors.
                    rows = (
                        storage.list(root)
                        if root.startswith("obs://")
                        else list(Path(root).glob("*"))
                        if Path(root).exists()
                        else []
                    )
                    # The shell publisher may already have created launcher logs.
                    existing = [
                        r
                        for r in rows
                        if (
                            (
                                r["uri"].rstrip("/").rsplit("/", 1)[-1]
                                if isinstance(r, dict)
                                else r.name
                            )
                            != "launcher"
                        )
                    ]
                    if existing:
                        raise FileExistsError(f"Existing remote run: {root}")
            except Exception as exc:
                error = str(exc)
        errors = rt.all_objects(error)
        if any(errors):
            raise RuntimeError(f"Fresh-run guard: {errors}")
    local_root = output if rt.rank == 0 else output / "workers" / f"rank{rt.rank}"
    destinations = (
        roots
        if rt.rank == 0
        else [r.rstrip("/") + f"/workers/rank{rt.rank}" for r in roots]
    )
    pub = Publisher(
        local_root, destinations, storage, cfg["runtime"].get("sync_seconds", 60)
    )
    pub.start()
    tb = None
    status = "failed"
    sampling_session = uuid.uuid4().hex
    step = 0
    best = float("inf")
    want_stop = False

    def stop(signum, frame):
        nonlocal want_stop
        want_stop = True

    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.signal(sig, stop)
    try:
        atomic_json(
            local_root / "run.json",
            dict(
                rank=rt.rank,
                world=rt.world,
                contract_sha256=digest,
                contract=contract,
                config=cfg,
            ),
        )
        model = build_model(cfg["model"])
        if initialization and not resume:
            receipt = initialize_adapter(model, initialization, cfg["model"], contract)
            atomic_json(local_root / "initialization_receipt.json", receipt)
        model = model.to(rt.device)
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("No trainable parameters")
        optimizer = torch.optim.AdamW(
            params,
            lr=cfg["train"]["learning_rate"],
            weight_decay=cfg["train"]["weight_decay"],
        )
        total = cfg["train"]["steps"]
        warm = cfg["train"]["warmup_steps"]
        schedule = lambda s: (
            min(1, (s + 1) / max(1, warm))
            * (0.1 + 0.9 * (1 + math.cos(math.pi * min(s, total) / max(1, total))) / 2)
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        if resume:
            state, source = restore_checkpoint(
                storage,
                local_root / "resume",
                cfg["runtime"].get("resume_roots", roots),
                digest,
            )
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            step = state["step"]
            best = state["best"]
            rt.restore_rng(state["rng_by_rank"][rt.rank])
            # Checkpoint-resident history prevents duplicated or future log rows on resume.
            if rt.rank == 0:
                old = output / "metrics.jsonl"
                if old.exists():
                    old.rename(output / f"metrics_before_resume_{time.time_ns()}.jsonl")
                old.write_text(state["metrics_history"], encoding="utf-8")
            atomic_json(
                local_root / "resume_receipt.json",
                dict(source=source, step=step, contract_sha256=digest),
            )
            del state
        if rt.world > 1:
            wrapped = DistributedDataParallel(
                model,
                device_ids=None if rt.device.type == "cpu" else [rt.local_rank],
                broadcast_buffers=False,
            )
        else:
            wrapped = model
        if rt.rank == 0:
            from torch.utils.tensorboard import SummaryWriter

            tb = SummaryWriter(str(output / "tb"), purge_step=step if resume else None)
        accum = cfg["train"]["accumulation_steps"]
        batch_size = cfg["train"]["scenes_per_rank"]
        sampler = IndexedBatches(
            step * accum, total * accum, batch_size, rt.rank, rt.world
        )
        workers = cfg["train"]["workers"]
        loader = DataLoader(
            trainset,
            batch_sampler=sampler,
            num_workers=workers,
            generator=torch.Generator().manual_seed(cfg["train"]["seed"] + rt.rank),
            **({"prefetch_factor": 2, "persistent_workers": True} if workers else {}),
        )
        batches = iter(loader)

        last_saved_step = -1

        def checkpoint(final=False, is_best=False):
            nonlocal last_saved_step
            if step == last_saved_step:
                if rt.rank == 0:
                    with pub.lock:
                        pointer = json.loads(
                            (output / "latest.json").read_text(encoding="utf-8")
                        )
                        if final:
                            atomic_json(output / "final.json", pointer)
                        if is_best:
                            atomic_json(output / "best.json", pointer)
                rt.barrier()
                return
            checkpoint_start = time.perf_counter()
            states = rt.all_objects(rt.rng_state())
            if rt.rank == 0:
                with pub.lock:
                    history = (
                        (output / "metrics.jsonl").read_text(encoding="utf-8")
                        if (output / "metrics.jsonl").exists()
                        else ""
                    )
                    state = dict(
                        schema="fvtr-state-v1",
                        step=step,
                        model=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),
                        scaler=None,
                        rng_by_rank=states,
                        best=best,
                        consumed_microbatches=step * accum,
                        contract_sha256=digest,
                        contract=contract,
                        metrics_history=history,
                    )
                    save_checkpoint(pub, state, step, best=is_best, final=final)
            rt.barrier()
            last_saved_step = step
            if rt.rank == 0:
                atomic_json(
                    output / "checkpoint_timing.json",
                    dict(
                        step=step,
                        checkpoint_seconds=time.perf_counter() - checkpoint_start,
                        includes="RNG gather, local full-state save, SHA256 and rank barrier; excludes asynchronous remote publication",
                    ),
                )

        def validation():
            nonlocal best
            result = evaluate_model(model, evalset, cfg, rt, pub, step, move)
            improved = result["depth_absrel"] < best
            if improved:
                best = result["depth_absrel"]
            if rt.rank == 0:
                append_metrics(pub, dict(result, step=step, phase="val"))
                for k, v in result.items():
                    tb.add_scalar("val/" + k, v, step)
                print(json.dumps(dict(result, step=step, phase="val")), flush=True)
            return improved

        if eval_config.get("at_start", False) and not resume:
            improved = validation()
            checkpoint(is_best=improved)

        while step < total:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            rt.sync()
            start = time.perf_counter()
            records = []
            data_seconds = 0
            read_bytes = 0
            local_patch_tokens = 0
            local_images = 0
            resampled_windows = rejected_windows = 0
            for micro in range(accum):
                tick = time.perf_counter()
                cpu_batch = next(batches)
                if resample_geometry:
                    resampled, rejected = record_geometry_sampling(
                        pub,
                        cpu_batch,
                        session=sampling_session,
                        rank=rt.rank,
                        step=step + 1,
                        micro=micro,
                    )
                    resampled_windows += resampled
                    rejected_windows += rejected
                batch = move(cpu_batch, rt.device)
                data_seconds += time.perf_counter() - tick
                read_bytes += int(batch["bytes_read"].sum())
                sync = (
                    contextlib.nullcontext()
                    if micro == accum - 1 or rt.world == 1
                    else wrapped.no_sync()
                )
                with sync:
                    with torch.autocast(
                        device_type=rt.device.type,
                        dtype=torch.bfloat16,
                        enabled=cfg["train"]["bf16"],
                    ):
                        prediction = wrapped(batch["images"])
                    images = batch["images"].shape[0] * batch["images"].shape[1]
                    local_images += images
                    local_patch_tokens += images * prediction["patch_tokens_per_view"]
                    loss, metrics, target = reconstruction_loss(
                        prediction, batch, cfg["train"]["loss_weights"]
                    )
                    (loss / accum).backward()
                    records.append(metrics)
            norm = torch.nn.utils.clip_grad_norm_(
                params, cfg["train"]["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            step += 1
            rt.sync()
            seconds = float(rt.reduce(time.perf_counter() - start, maximum=True))
            record = {
                k: float(
                    rt.reduce(torch.stack([r[k].detach() for r in records]).mean())
                )
                for k in records[0]
            }
            record.update(
                step=step,
                phase="train",
                seconds=seconds,
                data_seconds=float(rt.reduce(data_seconds, maximum=True)),
                obs_bytes_per_step=int(rt.reduce(read_bytes, average=False)),
                gradient_norm=float(rt.reduce(norm)),
                learning_rate=scheduler.get_last_lr()[0],
                patch_tokens_per_view=prediction["patch_tokens_per_view"],
            )
            record.update(
                training_throughput(
                    rt,
                    local_patch_tokens=local_patch_tokens,
                    local_images=local_images,
                    seconds=seconds,
                )
            )
            if resample_geometry:
                counts = rt.reduce(
                    [resampled_windows, rejected_windows], average=False
                ).tolist()
                record.update(
                    geometry_resampled_windows=int(counts[0]),
                    geometry_rejected_windows=int(counts[1]),
                )
            if rt.device.type != "cpu":
                record["peak_memory_bytes"] = int(
                    rt.reduce(
                        getattr(torch, rt.device.type).max_memory_allocated(),
                        maximum=True,
                    )
                )
            if rt.rank == 0:
                append_metrics(pub, record)
                for k, v in record.items():
                    if isinstance(v, (float, int)):
                        tag = k if k == "DI_throughput" else "train/" + k
                        tb.add_scalar(tag, v, step)
                print(json.dumps(record), flush=True)
                print(
                    f"step={step} DI_throughput: {record['DI_throughput']:.2f} "
                    f"{record['DI_throughput_unit']}",
                    flush=True,
                )
            should_stop = bool(
                rt.reduce(
                    int(want_stop or (stop_after and step >= stop_after)), maximum=True
                )
            )
            evaluate = step % cfg["train"]["eval_every"] == 0 or step == total
            save = step % cfg["train"]["save_every"] == 0 or evaluate or should_stop
            improved = validation() if evaluate else False
            if save:
                checkpoint(is_best=improved, final=step == total)
            if rt.rank == 0 and (save or step % 10 == 0):
                with pub.lock:
                    dashboard(output)
                tb.flush()
            atomic_json(
                local_root / "rank_status.json",
                dict(rank=rt.rank, step=step, status="running", unix_time=time.time()),
            )
            if should_stop:
                break
        status = "complete" if step == total else "paused"
        checkpoint(final=True)
        if rt.rank == 0:
            with pub.lock:
                dashboard(output)
    finally:
        if tb:
            tb.close()
        atomic_json(
            local_root / "rank_status.json",
            dict(rank=rt.rank, step=step, status=status, unix_time=time.time()),
        )
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        try:
            pub.close()
        finally:
            rt.close()
