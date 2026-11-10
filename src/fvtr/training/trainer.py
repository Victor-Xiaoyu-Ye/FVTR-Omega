"""Deterministic-index DDP baseline with full state resume and dual publication."""

import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
import uuid

import torch
from torch.utils.data import DataLoader

from fvtr.data.factory import create_dataset
from fvtr.data.sampling import geometry_sampling_policy
from fvtr.data.view_schedule import validate_view_counts, views_for_update
from fvtr.training.depth_detail import detail_policy
from fvtr.training.evaluation_specs import (
    config_for_evaluation,
    evaluation_specs,
    evaluation_at_steps,
    protocol_version,
)
from fvtr.io.artifacts import (
    Publisher,
    atomic_json,
    save_checkpoint,
    restore_checkpoint,
    sha256,
    select_checkpoint_pointer,
)
from fvtr.io.storage import Storage
from fvtr.io.selection import restore_selections
from fvtr.models import build_model
from .runtime import Runtime
from .observability import (
    append_metrics,
    dashboard,
    encoder_patch_tokens_per_view,
    training_throughput,
)
from .evaluation import evaluate as evaluate_model
from .sampling_log import record_geometry_sampling
from .optimizer import build_optimizer, group_statistics
from .memory import (
    configure_memory_policy, check_memory, execution_policy, record_runtime_failure,
    reducer_snapshot, release_gradients, runtime_memory_policy, wrap_distributed,
)
from .scene_parallel import (
    configure_scene_training, evaluation_context, scene_execution_report, scene_parallel_contract,
    shard_training_batch, training_loss,
)
from .evaluation_groups import load_groups
from fvtr.models.initialization import adapter_metadata, initialize_adapter
from fvtr.models.stage_initialization import stage_metadata, initialize_stage
from fvtr.models.full_initialization import (
    full_model_metadata,
    initialize_full_model,
    validate_full_model_source,
)
from .evaluation_protocol import dataset_contract
from .longrun import (
    loader_options,
    next_batch,
    resource_report,
    validate_longrun,
    stage_node_checkpoint,
    source_fingerprint,
    run_cpu_task,
)


class IndexedBatches:
    def __init__(
        self,
        start,
        total,
        batch,
        rank,
        world,
        sample_offset=0,
        view_counts=None,
        view_seed=3407,
        accumulation_steps=1,
    ):
        if type(sample_offset) is not int or sample_offset < 0:
            raise ValueError("sample_offset must be a nonnegative integer")
        self.sample_offset = sample_offset
        self.view_counts = validate_view_counts(view_counts)
        self.view_seed, self.accumulation_steps = view_seed, accumulation_steps
        if accumulation_steps < 1:
            raise ValueError("accumulation_steps must be positive")
        self.start, self.total, self.batch, self.rank, self.world = (
            start,
            total,
            batch,
            rank,
            world,
        )

    def __iter__(self):
        for micro in range(self.start, self.total):
            base = self.sample_offset + (micro * self.world + self.rank) * self.batch
            indices = list(range(base, base + self.batch))
            if self.view_counts:
                views = views_for_update(
                    micro // self.accumulation_steps, self.view_counts, self.view_seed
                )
                yield [(index, views) for index in indices]
            else:
                yield indices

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
    longrun = cfg.get("longrun")
    if longrun:
        restarts = rt.all_objects(int(os.getenv("TORCHELASTIC_RESTART_COUNT", "0")))
        # Elastic restart counts can differ between node agents. Decide together.
        cfg["runtime"]["resume"] = bool(cfg["runtime"].get("resume") or any(restarts))
    rt.seed(cfg["train"]["seed"])
    output = Path(cfg["runtime"]["output_dir"])
    storage = Storage(cfg["data"].get("backend", "auto"))
    roots = cfg["runtime"]["destinations"]
    if cfg["runtime"].get("require_dual_write", True) and len(set(roots)) != 2:
        raise ValueError("Exactly two distinct output destinations are required")
    trainset = create_dataset(split="train", **cfg["data"])
    eval_config = cfg.get("evaluation", {})
    at_steps = evaluation_at_steps(cfg)
    eval_specs = evaluation_specs(cfg)
    detail_config = detail_policy(eval_config.get("detail_metrics"))
    if detail_config and protocol_version(cfg) != 2:
        raise ValueError("Detail metrics require evaluation protocol_version=2")
    eval_data = {
        k: v
        for k, v in cfg["data"].items()
        if k not in ("view_counts", "view_scene_policy")
    }
    evalset = create_dataset(
        split="val",
        **eval_data,
        **(
            {"window_manifest": eval_config["windows"]}
            if eval_config.get("windows")
            else {}
        ),
    )
    additional_evaluations = []
    from .evaluation_specs import evaluation_data

    for item in eval_specs[1:]:
        dataset = create_dataset(
            split="val",
            **evaluation_data(eval_data, item),
            window_manifest=item["windows"],
        )
        extra_cfg = config_for_evaluation(cfg, item)
        additional_evaluations.append((item, dataset, extra_cfg))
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
    init_cfg = cfg.get("initialization", {})
    stage_initialization = init_cfg.get("stage_metadata")
    full_initialization = init_cfg.get("full_model_receipt")
    if (
        sum(
            bool(init_cfg.get(key))
            for key in ("stage_metadata", "adapter_metadata", "full_model_receipt")
        )
        > 1
    ):
        raise ValueError("Specify exactly one initialization kind")
    initialization = (
        full_initialization or stage_initialization or init_cfg.get("adapter_metadata")
    )
    read_initialization = (
        full_model_metadata
        if full_initialization
        else stage_metadata
        if stage_initialization
        else adapter_metadata
    )
    apply_initialization = (
        initialize_full_model
        if full_initialization
        else initialize_stage
        if stage_initialization
        else initialize_adapter
    )
    if eval_config or initialization:
        contract["schema"] = "fvtr-training-v2"
        contract["evaluation"] = dict(
            window_sha256=getattr(evalset, "window_fingerprint", None),
            at_start=eval_config.get("at_start", False),
        )
        contract["min_valid_fraction"] = cfg["data"].get("min_valid_fraction", 0.01)
        if "at_steps" in eval_config:
            contract["evaluation"]["at_steps"] = list(at_steps)
        if initialization:
            meta, _ = read_initialization(initialization, cfg["model"], contract)
            if full_initialization:
                validate_full_model_source(meta, init_cfg)
                if cfg["train"].get("sample_offset", 0) != 0:
                    raise ValueError(
                        "Full model initialization requires a fresh sample offset"
                    )
            contract["initialization"] = meta
    geometry_sampling = geometry_sampling_policy(cfg["data"].get("invalid_geometry"))
    resample_geometry = geometry_sampling["policy"] != "error"
    if resample_geometry:
        contract["schema"] = "fvtr-training-v3"
        contract["training_geometry_sampling"] = geometry_sampling
        contract["min_valid_fraction"] = cfg["data"].get("min_valid_fraction", 0.01)
    pose_metrics = cfg["train"].get("pose_metrics", False)
    grouped = bool(cfg["train"].get("parameter_groups"))
    selection = eval_config.get("pose_selection")
    if grouped or pose_metrics or "sample_offset" in cfg["train"]:
        contract["schema"] = "fvtr-training-v4"
        contract.setdefault("evaluation", {}).update(
            pose_metrics=pose_metrics,
            pose_selection=selection,
            pose_metrics_version=1 if pose_metrics else None,
        )
        _, group_hash = load_groups(eval_config, evalset)
        contract["evaluation"]["scene_groups_sha256"] = group_hash
        if selection and (
            not pose_metrics or selection["metric"] != "camera_relative_rotation_deg"
        ):
            raise ValueError("Pose selection requires relative rotation diagnostics")
        expected = cfg.get("initialization", {}).get("expected_source_sha256")
        if expected and (
            not initialization or meta["source_pointer"]["sha256"] != expected
        ):
            raise ValueError(
                "Initialization checkpoint differs from the pinned stage source"
            )
        if initialization and cfg.get("initialization", {}).get(
            "continue_sample_stream"
        ):
            if meta.get("source_consumed_samples") != cfg["train"]["sample_offset"]:
                raise ValueError("Sample offset differs from source consumed samples")
    if (
        cfg["data"].get("view_counts")
        or stage_initialization
        or additional_evaluations
        or cfg["train"]["loss_weights"].get("point", 0)
    ):
        if contract["schema"] != "fvtr-training-v4":
            raise ValueError(
                "Scene training requires explicit v4 optimizer/pose/sample contracts"
            )
        contract["schema"] = "fvtr-training-v5"
        contract.update(
            view_counts=list(
                validate_view_counts(cfg["data"].get("view_counts")) or ()
            ),
            view_schedule_version=1,
            scene_loss_version=1,
        )
        contract["evaluation"]["additional"] = [
            dict(
                name=item["name"],
                views=ds.views,
                window_sha256=ds.window_fingerprint,
                every=item["every"],
                samples=len(ds),
                resolution=list(ds.resolution),
                **(
                    {
                        "manifest_sha256": ds.fingerprint,
                        "window_policy": ds.window_policy,
                    }
                    if item.get("data_override")
                    else {}
                ),
            )
            for item, ds, _ in additional_evaluations
        ]
        if cfg["data"].get("view_scene_policy") == "eligible_by_views":
            contract["schema"] = "fvtr-training-v6"
            contract["training_view_scene_sampling"] = trainset.view_sampling_report
    if longrun:
        contract["longrun"] = validate_longrun(longrun)
        contract["online_io_retries"] = cfg["data"].get("io_retries", 3)
        contract["schema"] = "fvtr-training-v7"
    if protocol_version(cfg) == 2:
        if not longrun:
            raise ValueError(
                "Evaluation protocol_version=2 requires longrun safeguards"
            )
        contract["schema"] = "fvtr-training-v8"
        contract["evaluation"]["protocol_version"] = 2
        contract["evaluation"]["detail_metrics"] = detail_config
        synchronized_errors = eval_config.get("synchronized_errors", False)
        if type(synchronized_errors) is not bool:
            raise ValueError("evaluation.synchronized_errors must be a boolean")
        contract["evaluation"]["synchronized_errors"] = synchronized_errors
    if full_initialization or "dataset" in cfg["data"]:
        if contract["schema"] != "fvtr-training-v8":
            raise ValueError(
                "Explicit datasets/full model initialization require protocol 2 and longrun safeguards"
            )
        contract["schema"] = "fvtr-training-v9"
        data_identity = dataset_contract(trainset, cfg)
        for dataset in (evalset, *(ds for _, ds, _ in additional_evaluations)):
            if dataset_contract(dataset, cfg) != data_identity:
                raise ValueError("Training and evaluation data transforms differ")
        contract.update(data_identity)
        contract.setdefault("dataset", "dl3dv")
        if "preview_sample_indices" in eval_config:
            contract["evaluation"]["preview_sample_indices"] = eval_config[
                "preview_sample_indices"
            ]
    if cfg["train"].get("detail_experiment") is not None:
        if (
            contract["schema"] != "fvtr-training-v9"
            or cfg["train"]["detail_experiment"] != 1
        ):
            raise ValueError(
                "Detail experiments require the v9 dataset/full initialization contract"
            )
        contract["schema"] = "fvtr-training-v10"
        contract["detail_experiment_version"] = 1
        expected = eval_config.get("expected_data", {})
        actual = {
            "manifest_sha256": trainset.fingerprint,
            "window_sha256": contract["evaluation"]["window_sha256"],
            "additional_window_sha256": [
                x["window_sha256"] for x in contract["evaluation"]["additional"]
            ],
        }
        if any(s.get("data_override") for s in eval_specs):
            actual["additional_manifest_sha256"] = [
                ds.fingerprint for _, ds, _ in additional_evaluations
            ]
        if expected != actual:
            raise ValueError(
                "Detail experiment data/windows differ from pinned ScanNet++ baseline"
            )
        contract["detail_data_pin"] = expected
    from .refinement import recovery_contract

    from .quality import quality_contract

    if not quality_contract(cfg, contract):
        recovery_contract(cfg, contract)
    sp_contract = scene_parallel_contract(cfg, rt)
    if sp_contract:
        contract["scene_parallel"] = sp_contract
        contract.setdefault("evaluation", {})["execution"] = "replicated_sp1"
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    try:
        rt.require_consensus(digest, "Training contract")
        source_tree = source_fingerprint(include_inventory=True) if longrun else None
        if source_tree:
            rt.require_consensus(source_tree["sha256"], "Full source tree")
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
        local_root,
        destinations,
        storage,
        cfg["runtime"].get("sync_seconds", 60),
        **(
            {"local_keep_last": longrun["local_keep_last"]}
            if longrun and rt.rank == 0
            else {}
        ),
    )
    pub.start()
    tb = None
    status = "failed"
    sampling_session = uuid.uuid4().hex
    step = 0
    best = float("inf")
    best_pose = float("inf")
    selection_checkpoints = dict(best_depth=None, best_pose=None)
    want_stop = False
    active_phase = "setup"
    failure = None
    detailed_memory = any(execution_policy(cfg["train"]).values())

    def memory_stage(label, *, always=False):
        nonlocal active_phase
        active_phase = label
        if longrun and (detailed_memory or always):
            rt.sync()
            return check_memory(
                rt, local_root, phase=label, step=step,
                limit=longrun["max_device_memory_fraction"],
            )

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
                session_started_unix=time.time(),
                **({"source_tree": source_tree} if longrun else {}),
            ),
        )
        if "training_view_scene_sampling" in contract:
            report = dict(
                manifest_sha256=trainset.fingerprint,
                **contract["training_view_scene_sampling"],
            )
            atomic_json(local_root / "view_sampling.json", report)
            if rt.rank == 0:
                print(json.dumps(dict(view_sampling=report)), flush=True)
        allocator = runtime_memory_policy(rt, cfg["train"])
        atomic_json(local_root / "memory_runtime.json", allocator)
        print("[memory runtime] " + json.dumps(allocator), flush=True)
        memory_stage("before_model_load")
        active_phase = "model_load"
        model = build_model(cfg["model"])
        from .quality import configure_quality_training

        configure_quality_training(model, cfg["train"])
        configure_memory_policy(model, cfg["train"])
        resources = None
        if longrun:
            error = None
            try:
                resources = resource_report(
                    model, output, rt, longrun, cfg["data"], cfg["train"]
                )
                atomic_json(local_root / "resources.json", resources)
            except Exception as exc:
                error = str(exc)
            errors = rt.all_objects(error)
            if any(errors):
                raise RuntimeError(f"Longrun resource check failed: {errors}")
        if initialization and not resume:
            receipt = apply_initialization(
                model, initialization, cfg["model"], contract
            )
            atomic_json(local_root / "initialization_receipt.json", receipt)
        model = model.to(rt.device)
        parallel = configure_scene_training(model, cfg, rt)
        if parallel is not None:
            if not hasattr(trainset, "frame_partition"):
                raise ValueError("This dataset does not implement owner-only SP reads")
            trainset.frame_partition = (parallel.rank, parallel.size)
        scene_rank = parallel.scene_rank if parallel else rt.rank
        scene_world = parallel.scene_world if parallel else rt.world
        execution = scene_execution_report(parallel, rt)
        atomic_json(local_root / "scene_execution.json", execution)
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("No trainable parameters")
        optimizer, trainability = build_optimizer(model, cfg["train"])
        if trainability:
            rt.require_consensus(trainability["sha256"], "Trainable parameter groups")
            atomic_json(local_root / "trainability.json", trainability)
            print(
                json.dumps(
                    {
                        "trainable_parameters": trainability["trainable_parameters"],
                        "optimizer_groups": [
                            {k: v for k, v in g.items() if k != "tensors"}
                            for g in trainability["groups"]
                        ],
                    }
                ),
                flush=True,
            )
        total = cfg["train"]["steps"]
        warm = cfg["train"]["warmup_steps"]
        schedule = lambda s: (
            min(1, (s + 1) / max(1, warm))
            * (0.1 + 0.9 * (1 + math.cos(math.pi * min(s, total) / max(1, total))) / 2)
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        if resume:
            resume_kwargs = {}
            if longrun:
                pointer, error = None, None
                resume_roots = cfg["runtime"].get("resume_roots", roots)
                if rt.rank == 0:
                    try:
                        pointer = select_checkpoint_pointer(
                            storage, resume_roots, digest
                        )
                    except Exception as exc:
                        error = str(exc)
                decisions = rt.all_objects(dict(pointer=pointer, error=error))
                if decisions[0]["error"]:
                    raise IOError(
                        f"Resume pointer selection failed: {decisions[0]['error']}"
                    )
                pointer = decisions[0]["pointer"]
                shared = output / ".checkpoint-cache" / (pointer["sha256"] + ".pt")
                stage_node_checkpoint(rt, storage, shared, pointer, resume_roots)
                resume_kwargs = dict(pinned_pointer=pointer, prepared_path=shared)
            state, source = restore_checkpoint(
                storage,
                local_root / "resume",
                cfg["runtime"].get("resume_roots", roots),
                digest,
                **resume_kwargs,
            )
            if longrun:
                rt.require_consensus(
                    (state["step"], state["contract_sha256"], pointer["sha256"]),
                    "Restored checkpoint",
                )
            if (
                trainability
                and state.get("trainability_sha256") != trainability["sha256"]
            ):
                raise ValueError("Resume trainable tensor/group layout differs")
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            step = state["step"]
            best = state["best"]
            best_pose = state.get("best_pose", float("inf"))
            if selection:

                def restore_selected():
                    with pub.lock:
                        return restore_selections(
                            storage,
                            output,
                            cfg["runtime"].get("resume_roots", roots),
                            state,
                            json.loads(
                                (local_root / "resume/pointer.json").read_text(
                                    encoding="utf-8"
                                )
                            ),
                            **({"prepared_latest": shared} if longrun else {}),
                        )

                if longrun:
                    restored = run_cpu_task(
                        rt,
                        restore_selected,
                        active=rt.rank == 0,
                        label="Selection checkpoint restore",
                    )
                    if rt.rank == 0:
                        selection_checkpoints = restored
                elif rt.rank == 0:
                    selection_checkpoints = restore_selected()
            rt.restore_rng(state["rng_by_rank"][rt.rank])
            # Checkpoint-resident history prevents duplicated or future log rows on resume.
            if rt.rank == 0:
                old = output / "metrics.jsonl"
                if old.exists():
                    old.rename(output / f"metrics_before_resume_{time.time_ns()}.jsonl")
                old.write_text(state["metrics_history"], encoding="utf-8")
            atomic_json(
                local_root / "resume_receipt.json",
                dict(
                    source=source,
                    step=step,
                    contract_sha256=digest,
                    **(
                        {
                            "checkpoint_sha256": pointer["sha256"],
                            "elastic_restarts": restarts,
                        }
                        if longrun
                        else {}
                    ),
                ),
            )
            del state
        wrapped = wrap_distributed(model, rt, cfg["train"])
        reducer = dict(step=step, phase="loaded", **reducer_snapshot(wrapped))
        atomic_json(local_root / "reducer.json", reducer)
        print("[DDP runtime] " + json.dumps(reducer), flush=True)
        memory_stage("loaded")
        if rt.rank == 0:
            from torch.utils.tensorboard import SummaryWriter

            tb = SummaryWriter(str(output / "tb"), purge_step=step if resume else None)
        accum = cfg["train"]["accumulation_steps"]
        batch_size = cfg["train"]["scenes_per_rank"]
        sampler = IndexedBatches(
            step * accum,
            total * accum,
            batch_size,
            scene_rank,
            scene_world,
            sample_offset=cfg["train"].get("sample_offset", 0),
            view_counts=cfg["data"].get("view_counts"),
            view_seed=cfg["data"]["seed"],
            accumulation_steps=accum,
        )
        workers = cfg["train"]["workers"]
        loader = DataLoader(
            trainset,
            batch_sampler=sampler,
            num_workers=workers,
            generator=torch.Generator().manual_seed(cfg["train"]["seed"] + rt.rank),
            **loader_options(cfg["train"]),
        )

        last_saved_step = -1

        def checkpoint(final=False, is_best=False, is_best_pose=False):
            nonlocal last_saved_step, active_phase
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
                        if selection and is_best:
                            atomic_json(output / "best_depth.json", pointer)
                        if is_best_pose:
                            atomic_json(output / "best_pose.json", pointer)
                rt.barrier()
                return
            memory_stage("before_checkpoint_save", always=True)
            checkpoint_start = time.perf_counter()
            active_phase = "checkpoint_save"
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
                        **({"source_tree": source_tree} if longrun else {}),
                    )
                    if contract["schema"] in (
                        "fvtr-training-v4",
                        "fvtr-training-v5",
                        "fvtr-training-v6",
                        "fvtr-training-v7",
                        "fvtr-training-v8",
                        "fvtr-training-v9",
                        "fvtr-training-v10",
                        "fvtr-training-v11",
                        "fvtr-training-v12",
                    ):
                        state.update(
                            best_pose=best_pose,
                            trainability_sha256=trainability["sha256"]
                            if trainability
                            else None,
                            consumed_samples=sampler.sample_offset
                            + step * accum * batch_size * scene_world,
                        )
                        if selection:
                            state["selection_checkpoints"] = {
                                alias: {"current_checkpoint": True}
                                if improved
                                else selection_checkpoints[alias]
                                for alias, improved in (
                                    ("best_depth", is_best),
                                    ("best_pose", is_best_pose),
                                )
                            }
                    pointer = save_checkpoint(
                        pub, state, step, best=is_best, final=final
                    )
                    if selection and is_best:
                        atomic_json(output / "best_depth.json", pointer)
                        selection_checkpoints["best_depth"] = pointer
                    if is_best_pose:
                        atomic_json(output / "best_pose.json", pointer)
                        selection_checkpoints["best_pose"] = pointer
            rt.barrier()
            last_saved_step = step
            memory_stage("after_checkpoint_save", always=True)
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
            nonlocal best, best_pose, active_phase
            active_phase = "validation"
            with evaluation_context(model, parallel):
                result = evaluate_model(model, evalset, cfg, rt, pub, step, move)
            if parallel:
                result["scene_parallel_size"] = 1
            if longrun and rt.device.type != "cpu":
                check_memory(
                    rt,
                    local_root,
                    phase="validation",
                    step=step,
                    limit=longrun["max_device_memory_fraction"],
                )
            improved = result["depth_absrel"] < best
            if improved:
                best = result["depth_absrel"]
            pose_improved = bool(
                selection
                and result["depth_absrel"] <= selection["max_depth_absrel"]
                and result[selection["metric"]] < best_pose
            )
            if pose_improved:
                best_pose = result[selection["metric"]]
            if rt.rank == 0:
                append_metrics(pub, dict(result, step=step, phase="val"))
                for k, v in result.items():
                    if v is not None:
                        tb.add_scalar("val/" + k, v, step)
                print(json.dumps(dict(result, step=step, phase="val")), flush=True)
            for item, dataset, extra_cfg in additional_evaluations:
                if step % item["every"] != 0 and step != total and step not in at_steps:
                    continue
                active_phase = "validation_" + item["name"]
                with evaluation_context(model, parallel):
                    extra = evaluate_model(model, dataset, extra_cfg, rt, pub, step, move)
                if parallel:
                    extra["scene_parallel_size"] = 1
                if longrun and rt.device.type != "cpu":
                    check_memory(
                        rt,
                        local_root,
                        phase="validation_" + item["name"],
                        step=step,
                        limit=longrun["max_device_memory_fraction"],
                    )
                if rt.rank == 0:
                    phase = "val_" + item["name"]
                    append_metrics(pub, dict(extra, step=step, phase=phase))
                    for key, value in extra.items():
                        if value is not None:
                            tb.add_scalar(phase + "/" + key, value, step)
                    print(json.dumps(dict(extra, step=step, phase=phase)), flush=True)
            return improved, pose_improved

        if eval_config.get("at_start", False) and not resume:
            improved, pose_improved = validation()
            checkpoint(is_best=improved, is_best_pose=pose_improved)

        # Start prefetch after step-0 validation, avoiding competing OBS requests.
        batches = iter(loader)

        while step < total and (not stop_after or step < stop_after):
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
                active_phase = f"micro{micro}_input"
                tick = time.perf_counter()
                cpu_batch = next_batch(batches, rt) if longrun else next(batches)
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
                batch_views = len(cpu_batch["global_frame_ids"]) if "reader_frame_partition" in cpu_batch else cpu_batch["images"].shape[1]
                cpu_batch = shard_training_batch(cpu_batch, parallel)
                batch = move(cpu_batch, rt.device)
                data_seconds += time.perf_counter() - tick
                read_bytes += int(batch["bytes_read"].sum())
                sync = (
                    contextlib.nullcontext()
                    if micro == accum - 1 or rt.world == 1
                    else wrapped.no_sync()
                )
                memory_stage(f"micro{micro}_before_forward")
                with sync:
                    active_phase = f"micro{micro}_forward"
                    with torch.autocast(
                        device_type=rt.device.type,
                        dtype=torch.bfloat16,
                        enabled=cfg["train"]["bf16"],
                    ):
                        prediction = wrapped(batch["images"])
                    memory_stage(f"micro{micro}_after_forward")
                    images = batch["images"].shape[0] * batch["images"].shape[1]
                    local_images += images
                    local_patch_tokens += images * encoder_patch_tokens_per_view(
                        prediction
                    )
                    patch_count = prediction["patch_tokens_per_view"]
                    native_patch_count = prediction.get(
                        "native_encoder_patch_tokens_per_view"
                    )
                    active_phase = f"micro{micro}_loss"
                    loss, metrics, target = training_loss(
                        prediction,
                        batch,
                        cfg["train"]["loss_weights"],
                        pose_metrics=pose_metrics,
                        parallel=parallel,
                    )
                    memory_stage(f"micro{micro}_after_loss")
                    active_phase = f"micro{micro}_backward"
                    (loss / accum).backward()
                    records.append({k: v.detach() for k, v in metrics.items()})
                # No device-sized previous microbatch may survive into the next
                # forward, optimizer update or validation. Scalar metrics detach.
                del prediction, target, loss, metrics, batch, cpu_batch
                memory_stage(f"micro{micro}_after_backward")
            active_phase = "gradient_diagnostics_clip"
            if detailed_memory and step < 3:
                reducer = dict(step=step + 1, phase="after_backward", **reducer_snapshot(wrapped))
                atomic_json(local_root / f"reducer_step{step + 1}.json", reducer)
                print("[DDP runtime] " + json.dumps(reducer), flush=True)
            group_record = group_statistics(optimizer) if grouped else {}
            norm = torch.nn.utils.clip_grad_norm_(
                params, cfg["train"]["gradient_clip"], error_if_nonfinite=True
            )
            memory_stage("before_optimizer")
            active_phase = "optimizer_step"
            optimizer.step()
            release_gradients(optimizer, cfg["train"])
            scheduler.step()
            step += 1
            memory_stage("after_optimizer")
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
                patch_tokens_per_view=patch_count,
            )
            if native_patch_count is not None:
                record["native_encoder_patch_tokens_per_view"] = native_patch_count
            if cfg["data"].get("view_counts") or protocol_version(cfg) == 2:
                record["views_per_scene"] = batch_views
            record.update({k: float(rt.reduce(v)) for k, v in group_record.items()})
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
                if longrun:
                    memory = check_memory(
                        rt,
                        local_root,
                        phase="train",
                        step=step,
                        limit=longrun["max_device_memory_fraction"],
                    )
                    record["peak_reserved_fraction"] = float(
                        rt.reduce(memory["peak_reserved_fraction"], maximum=True)
                    )
            if longrun:
                error = None
                try:
                    pub.raise_if_unhealthy(
                        max_pending_seconds=longrun["publication_timeout_seconds"]
                    )
                except Exception as exc:
                    error = f"rank={rt.rank}: {exc}"
                if rt.reduce(int(error is not None), maximum=True).item():
                    raise RuntimeError(
                        f"Checkpoint publication stalled: {rt.all_objects(error)}"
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
            evaluate = (
                step % cfg["train"]["eval_every"] == 0
                or step == total
                or step in at_steps
            )
            save = step % cfg["train"]["save_every"] == 0 or evaluate or should_stop
            improved, pose_improved = validation() if evaluate else (False, False)
            if save:
                checkpoint(
                    is_best=improved, is_best_pose=pose_improved, final=step == total
                )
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
    except Exception as exc:
        failure = exc
        record_runtime_failure(rt, local_root, exc, phase=active_phase, step=step)
        raise
    finally:
        # Teardown/publication errors must not replace an earlier kernel/OOM/loss
        # failure. Still attempt every cleanup, retaining secondary evidence.
        cleanup_errors = []
        actions = [
            ("tensorboard_close", lambda: tb.close() if tb else None),
            ("rank_status", lambda: atomic_json(
                local_root / "rank_status.json",
                dict(rank=rt.rank, step=step, status=status, unix_time=time.time()),
            )),
            ("signal_restore", lambda: [signal.signal(sig, handler) for sig, handler in previous.items()]),
            ("publication_close", lambda: pub.close(**(
                {"timeout_seconds": longrun["publication_timeout_seconds"]} if longrun else {}
            ))),
            ("runtime_close", rt.close),
        ]
        first_cleanup_error = None
        for label, action in actions:
            try:
                action()
            except Exception as exc:
                cleanup_errors.append(dict(phase=label, error=f"{type(exc).__name__}: {exc}"))
                if first_cleanup_error is None:
                    first_cleanup_error = exc
                if failure is None:
                    record_runtime_failure(rt, local_root, exc, phase=label, step=step)
        if cleanup_errors:
            try:
                atomic_json(local_root / "cleanup_errors.json", cleanup_errors)
            except Exception:
                pass
            if failure is None:
                raise first_cleanup_error
