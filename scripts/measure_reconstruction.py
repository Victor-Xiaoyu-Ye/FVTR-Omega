"""Measure a pinned reconstruction model: synchronized inference and fixed-window quality."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
import os
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
import yaml

from fvtr.benchmark import benchmark_model
from fvtr.component_benchmark import profile_components
from fvtr.data.factory import create_dataset
from fvtr.io.artifacts import Publisher, atomic_json, sha256
from fvtr.io.inference_checkpoint import load_inference_weights
from fvtr.io.storage import Storage
from fvtr.models import build_model
from fvtr.measurement_capacity import MeasurementCapacityLimit, capacity_call
from fvtr.training.evaluation import evaluate
from fvtr.training.evaluation_specs import (
    config_for_evaluation,
    evaluation_specs,
    protocol_version,
    evaluation_data,
)
from fvtr.training.evaluation_protocol import (
    evaluation_protocol,
    check_expected_protocol,
)
from fvtr.training.longrun import source_fingerprint
from fvtr.training.runtime import Runtime
from fvtr.training.trainer import move


def measurement_setup(cfg, hashes, source, args):
    # The launcher materializes node0/node1/node2 config files. Compare their
    # scientific meaning; local config, receipt and weight paths are locators.
    return dict(
        model={k: v for k, v in cfg["model"].items() if not k.endswith("_checkpoint")},
        hashes=hashes,
        source=source,
        precision="bf16" if cfg["train"]["bf16"] else "fp32",
        seed=cfg["train"]["seed"],
        trained_checkpoint=bool(args.source_receipt),
        arguments={
            k: v for k, v in vars(args).items() if k not in {"config", "source_receipt"}
        },
    )


def require_setup_consensus(runtime, setup):
    values = runtime.all_objects(setup)
    differences = [
        dict(
            rank=i,
            fields=sorted(
                k
                for k in set(value) | set(values[0])
                if value.get(k) != values[0].get(k)
            ),
        )
        for i, value in enumerate(values)
        if value != values[0]
    ]
    if differences:
        raise ValueError(
            f"Measurement setup differs across ranks: {differences}; inspect setup.json on each rank"
        )


def selected_indices(size, count):
    if count < 1 or size < count:
        raise ValueError("Timing window count must be positive and <= dataset size")
    if count == 1:
        return [0]
    return [i * (size - 1) // (count - 1) for i in range(count)]


def timing_input(dataset, index, device, parallel=None):
    """Only local RGB resides on device; retain full window identity in evidence."""
    sample = dataset[index]
    images = sample["images"]
    if parallel is not None:
        images = images[parallel.frame_slice(images.shape[0])].clone()
    return dict(
        images=images.unsqueeze(0).to(device),
        scene_id=sample["scene_id"],
        frame_ids=sample["frame_ids"],
    )


def protocols(config):
    """Use the exact existing validation windows, with no stochastic resampling."""
    data = {
        k: v
        for k, v in config["data"].items()
        if k not in {"view_counts", "view_scene_policy"}
    }
    if protocol_version(config) == 1 and data["views"] != 2:
        raise ValueError("Primary validation must retain the fixed two-frame protocol")
    return [
        (spec["name"], evaluation_data(data, spec), spec["windows"])
        for spec in evaluation_specs(config, scheduled=False)
    ]


def collective_call(runtime, label, action):
    result, error = None, None
    try:
        result = action()
    except Exception as exc:
        error = f"rank={runtime.rank}: {type(exc).__name__}: {exc}"
    errors = runtime.all_objects(error)
    if any(errors):
        raise RuntimeError(f"{label} failed: {errors}")
    return result


def environment(runtime):
    api = getattr(torch, runtime.device.type, None)
    device_name = platform.processor() if runtime.device.type == "cpu" else None
    if api is not None and hasattr(api, "get_device_name"):
        device_name = api.get_device_name(runtime.device)
    return dict(
        rank=runtime.rank,
        world_size=runtime.world,
        local_world_size=int(os.getenv("LOCAL_WORLD_SIZE", "1")),
        device_type=runtime.device.type,
        device_name=device_name,
        torch_version=str(torch.__version__),
        torch_npu_version=getattr(sys.modules.get("torch_npu"), "__version__", None),
        python_version=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        cpu_threads=torch.get_num_threads(),
        execution="independent SP=1 replicas; no DDP forward or scene parallel",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-receipt")
    parser.add_argument("--timing-only", action="store_true")
    parser.add_argument("--record-native-capacity-limit", action="store_true")
    parser.add_argument("--scene-parallel-size", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--profile-components", action="store_true")
    parser.add_argument("--windows-per-protocol", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--output-tasks",
        choices=["depth_camera", "depth_camera_points"],
        default="depth_camera_points",
    )
    args = parser.parse_args()
    text = os.path.expandvars(Path(args.config).read_text(encoding="utf-8"))
    if "${" in text:
        raise ValueError("Unresolved configuration variable")
    cfg = yaml.safe_load(text)
    if args.cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    if args.scene_parallel_size > 1:
        if not args.timing_only or args.profile_components:
            raise ValueError("SP timing is a separate timing run; quality/components use explicit SP1")
        if cfg["model"].get("scene_parallel_size", 1) != args.scene_parallel_size:
            raise ValueError("Measurement SP must match the trained fixed topology")
    torch.set_num_threads(args.cpu_threads)
    rt = Runtime(cfg["runtime"]["device"])
    rt.seed(cfg["train"]["seed"])
    storage = Storage(cfg["data"].get("backend", "auto"))
    output = Path(cfg["runtime"]["output_dir"])
    local = output if rt.rank == 0 else output / "workers" / f"rank{rt.rank}"
    roots = cfg["runtime"]["destinations"]
    if len(set(roots)) != 2:
        rt.close()
        raise ValueError("Two distinct output destinations are required")
    destinations = (
        roots
        if rt.rank == 0
        else [r.rstrip("/") + f"/workers/rank{rt.rank}" for r in roots]
    )

    def fresh_guard():
        if output.exists() and any(
            p.name not in {"launcher", ".checkpoint-cache"} for p in output.iterdir()
        ):
            raise FileExistsError("Use a fresh measurement RUN_NAME/output directory")
        if rt.rank != 0:
            return
        for root in roots:
            if root.startswith("obs://") or Path(root).exists():
                if any(
                    row["uri"].rstrip("/").rsplit("/", 1)[-1] != "launcher"
                    for row in storage.list(root)
                ):
                    raise FileExistsError(f"Measurement output already exists: {root}")

    try:
        collective_call(rt, "Fresh output check", fresh_guard)
    except Exception:
        rt.close()
        raise
    publisher = None
    status = "failed"
    execution_context = ExitStack()
    parallel = None
    benchmark_runner = benchmark_model
    try:
        publisher = collective_call(
            rt,
            "Output initialization",
            lambda: Publisher(
                local, destinations, storage, cfg["runtime"].get("sync_seconds", 60)
            ),
        )
        hashes = collective_call(
            rt,
            "Base checkpoint verification",
            lambda: {
                key.removesuffix("_checkpoint") + "_sha256": sha256(value)
                for key, value in cfg["model"].items()
                if key.endswith("_checkpoint")
            },
        )
        source = collective_call(rt, "Source fingerprint", source_fingerprint)
        setup = measurement_setup(cfg, hashes, source, args)
        collective_call(
            rt,
            "Measurement setup evidence",
            lambda: atomic_json(
                local / "setup.json",
                dict(
                    rank=rt.rank,
                    identity=setup,
                    config_path=args.config,
                    source_receipt_path=args.source_receipt,
                ),
            ),
        )
        require_setup_consensus(rt, setup)
        model = collective_call(
            rt, "Model construction", lambda: build_model(cfg["model"])
        )
        identity = dict(kind="pretrained_base", base_hashes=hashes)
        if args.source_receipt:
            receipt = collective_call(
                rt,
                "Source receipt",
                lambda: json.loads(
                    Path(args.source_receipt).read_text(encoding="utf-8")
                ),
            )
            rt.require_consensus(receipt["pointer"], "Inference checkpoint identity")
            identity = collective_call(
                rt,
                "Trained weights",
                lambda: load_inference_weights(model, cfg["model"], receipt, hashes),
            )
        elif cfg["model"]["name"] == "fastvithd_omega":
            raise ValueError(
                "FastViT measurement requires trained weights, not a random adapter"
            )
        model = collective_call(
            rt, "Device model load", lambda: model.to(rt.device).eval()
        )
        model.requires_grad_(False)
        if args.scene_parallel_size > 1:
            from fvtr.parallel import create_scene_parallel
            from fvtr.sp_benchmark import benchmark_scene_parallel

            parallel = create_scene_parallel(args.scene_parallel_size,
                local_world_size=int(os.getenv("LOCAL_WORLD_SIZE", "8")))
            model.set_scene_parallel(parallel)
            benchmark_runner = partial(benchmark_scene_parallel, parallel=parallel)
        elif hasattr(model, "scene_parallel_disabled"):
            execution_context.enter_context(model.scene_parallel_disabled())
        runtime_info = collective_call(rt, "Runtime metadata", lambda: environment(rt))
        if parallel is not None:
            runtime_info.update(execution="fixed node-local SP; scene latency, not DDP throughput",
                                scene_parallel_size=parallel.size, scene_ranks=list(parallel.ranks))
        definition = dict(
            schema="fvtr-reconstruction-measurement-v1",
            config=cfg,
            model_identity=identity,
            base_hashes=hashes,
            environment=runtime_info,
            output_tasks=args.output_tasks,
            source_tree=source,
            quality_enabled=not args.timing_only,
            timing_excludes=[
                "OBS reads",
                "image decode/resize",
                "host-device transfer",
                "checkpoint load",
                "quality metrics",
                "publication",
            ],
        )
        collective_call(
            rt,
            "Run metadata write",
            lambda: atomic_json(local / "run.json", definition),
        )
        datasets, timing = [], []
        for protocol_index, (name, data, windows) in enumerate(protocols(cfg)):
            if parallel is not None and (data["views"] < parallel.size or data["views"] % parallel.size):
                continue  # Explicit SP1 companion measures all smaller-view anchors.
            dataset = collective_call(
                rt,
                "Fixed windows",
                lambda: create_dataset(split="val", **data, window_manifest=windows),
            )
            spec = evaluation_specs(cfg, scheduled=False)[protocol_index]
            quality_cfg = config_for_evaluation(cfg, spec, primary=protocol_index == 0)
            if protocol_version(cfg) == 2:
                # Measurement tasks are matched across arms, independent of each
                # arm's training diagnostics (single-frame training has no pose pairs).
                quality_cfg["train"]["pose_metrics"] = spec["views"] >= 2
            quality_cfg["data"] = data
            quality_cfg["evaluation"] = dict(
                quality_cfg["evaluation"], scene_preview=True, synchronized_errors=True
            )
            quality_cfg["evaluation"].pop("additional", None)
            protocol = evaluation_protocol(dataset, quality_cfg, hashes["omega_sha256"])
            rt.require_consensus(protocol, "Fixed quality/timing windows")
            expected = (
                cfg["evaluation"].get("expected_protocol", {})
                if protocol_index == 0
                else next(
                    item.get("expected_protocol", {})
                    for item in cfg["evaluation"]["additional"]
                    if item["name"] == name
                )
            )
            check_expected_protocol(protocol, expected)
            datasets.append((name, dataset, quality_cfg, protocol))
            for index in selected_indices(len(dataset), args.windows_per_protocol):
                batch = collective_call(
                    rt, "Timing input", lambda: timing_input(dataset, index, rt.device, parallel)
                )
                rt.barrier()
                def timing_action(images=batch["images"]):
                    return benchmark_runner(
                        model,
                        images,
                        rt,
                        precision="bf16" if cfg["train"]["bf16"] else "fp32",
                        warmup=args.warmup,
                        iterations=args.iterations,
                        output_tasks=args.output_tasks,
                    )
                if args.record_native_capacity_limit:
                    if cfg["model"]["name"] != "omega_reference" or len(datasets) != 1 or len(protocols(cfg)) != 1:
                        raise ValueError("Capacity-limit recording requires one native Omega protocol per run")
                    measured = capacity_call(rt, timing_action)
                else:
                    measured = collective_call(rt, "Inference timing", timing_action)
                timing.append(
                    dict(
                        protocol=name,
                        sample_index=index,
                        scene_id=batch["scene_id"],
                        frame_ids=batch["frame_ids"],
                        window_sha256=dataset.window_fingerprint,
                        process_first_model_invocation=len(timing) == 0,
                        **measured,
                    )
                )
                if args.profile_components:
                    timing[-1]["component_profile"] = collective_call(
                        rt,
                        "Separate component profile",
                        lambda images=batch["images"]: profile_components(
                            model, images, rt, bf16=cfg["train"]["bf16"]
                        ),
                    )
                collective_call(
                    rt,
                    "Timing report write",
                    lambda: atomic_json(local / "timing.json", timing),
                )
                del batch
        # No background artifact transfer competes with the model during timing.
        collective_call(rt, "Publication start", publisher.start)
        quality = {}
        if not args.timing_only:
            for name, dataset, quality_cfg, protocol in datasets:
                metrics = evaluate(
                    model,
                    dataset,
                    quality_cfg,
                    rt,
                    publisher,
                    identity.get("step", 0),
                    move,
                )
                quality[name] = dict(metrics=metrics, protocol=protocol)
        result = dict(
            definition,
            timing=timing,
            quality=quality,
            status="complete",
            all_ranks=rt.all_objects(dict(environment=runtime_info, timing=timing)),
        )
        collective_call(
            rt,
            "Measurement report write",
            lambda: atomic_json(local / "measurement.json", result),
        )
        if rt.rank == 0:
            print(
                json.dumps(
                    dict(
                        status="complete",
                        output=str(output / "measurement.json"),
                        model=cfg["model"]["name"],
                        identity=identity,
                        quality=quality,
                    )
                ),
                flush=True,
            )
        status = "complete"
    except MeasurementCapacityLimit as exc:
        # A separately named inference point has no fabricated quality or latency.
        # Keep the full evidence; other models/protocols run in fresh processes.
        result = dict(definition, status="capacity_limited", errors=exc.errors,
                      requested_protocol=protocol, all_ranks=rt.all_objects(runtime_info))
        atomic_json(local / "capacity_limit.json", result)
        status = "capacity_limited"
        if rt.rank == 0:
            print(json.dumps(dict(status=status, errors=exc.errors)), flush=True)
    finally:
        try:
            atomic_json(
                local / "rank_status.json",
                dict(rank=rt.rank, status=status, unix_time=time.time()),
            )
        finally:
            try:
                if publisher is not None:
                    publisher.close()
            finally:
                execution_context.close()
                rt.close()


if __name__ == "__main__":
    main()
