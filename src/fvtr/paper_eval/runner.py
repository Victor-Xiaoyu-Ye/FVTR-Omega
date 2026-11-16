"""One isolated device replica: fixed windows, resident-RGB timing and geometry."""

import copy
import json
import os
import platform
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import default_collate

from fvtr.benchmark import benchmark_model
from fvtr.data.factory import create_dataset
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.inference_checkpoint import load_inference_weights
from fvtr.measurement_capacity import device_oom
from fvtr.models import build_model
from fvtr.training.runtime import Runtime

from .study import BASE_HASHES, CHECKPOINT_SHA, MODEL_POLICY, input_spec


def dataset(cache, views, backend):
    spec = input_spec(views)
    root = Path(cache) / spec["experiment"]
    for name, expected in spec["files"].items():
        if sha256(root / name) != expected:
            raise ValueError(f"Fixed evaluation metadata changed: {name}")
    result = create_dataset(
        dataset="scannetpp",
        split="val",
        views=views,
        manifest=str(root / "manifests/scannetpp.json"),
        window_manifest=str(root / f"manifests/scannetpp_eval_{views}v.json"),
        resolution=[1216, 1792],
        content_resolution=[1168, 1752],
        max_stride=8,
        min_valid_fraction=0.1,
        window_policy=spec["window_policy"],
        invalid_geometry={"policy": "error"},
        backend=backend,
        io_retries=3,
    )
    if len(result) != 48:
        raise ValueError("The reviewed protocol requires exactly 48 fixed windows")
    return result


def load_model(name, cache, deps, da3_bundle):
    if name == "da3":
        from .da3_adapter import DA3Adapter

        return DA3Adapter(da3_bundle)
    base = Path(deps) / "checkpoints"
    cfg = copy.deepcopy(MODEL_POLICY) if name == "ours" else {"name": "omega_reference"}
    cfg.update(
        encoder_checkpoint=str(base / "fastvithd_apple.safetensors"),
        omega_checkpoint=str(base / "vggt_omega_1b_416_reproduce.pt"),
    )
    hashes = {
        key.removesuffix("_checkpoint") + "_sha256": sha256(path)
        for key, path in cfg.items()
        if key.endswith("_checkpoint")
    }
    if hashes != BASE_HASHES:
        raise ValueError("Pretrained base hashes differ from reviewed main16")
    model = build_model(cfg)
    if name == "ours":
        receipt = json.loads((Path(cache) / "source.json").read_text())
        if receipt["pointer"]["sha256"] != CHECKPOINT_SHA:
            raise ValueError("This evaluation is pinned to final4096")
        load_inference_weights(model, cfg, receipt, hashes)
    return model


def environment(runtime):
    api = getattr(torch, runtime.device.type, None)
    return {
        "device": str(runtime.device),
        "device_name": api.get_device_name(runtime.device)
        if runtime.device.type != "cpu"
        else platform.processor(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "torch_npu": __import__("torch_npu").__version__
        if runtime.device.type == "npu"
        else None,
        "allocator": {
            k: os.environ.get(k)
            for k in ("PYTORCH_NPU_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
        },
    }


def run_replica(
    args,
    *,
    model_loader=None,
    identity_callback=None,
    dataset_loader=None,
    patch_multiple=None,
    measure_timing=True,
):
    from .metrics import evaluate_geometry
    from .transforms import content_target, crop_prediction, prepare_batch

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "fovea3r-matrix-replica-v1",
        "status": "failed",
        "model": args.model,
        "content_hw": args.content_hw,
        "views": args.views,
        "replica": args.replica,
        "replicas": args.replicas,
        "rows": [],
        "timing": [],
        "started_unix": time.time(),
    }
    runtime = None
    try:
        if (model_loader is None) != (identity_callback is None):
            raise ValueError(
                "Custom model loading requires its own verified identity callback"
            )
        if patch_multiple is not None and (
            type(patch_multiple) is not int or patch_multiple < 1
        ):
            raise ValueError("Custom model padding must be a positive integer")
        torch.set_num_threads(args.cpu_threads)
        runtime = Runtime(args.device)
        runtime.seed(3407)
        result["environment"] = environment(runtime)
        model = (
            (
                model_loader(args)
                if model_loader is not None
                else load_model(args.model, args.cache, args.deps, args.da3_bundle)
            )
            .to(runtime.device)
            .eval()
        )
        model.requires_grad_(False)
        data = (
            dataset(args.cache, args.views, args.backend)
            if dataset_loader is None
            else dataset_loader(args)
        )
        result["window_sha256"] = data.window_fingerprint
        if dataset_loader is not None:
            result["dataset_identity"] = data.identity
        if identity_callback is None:
            result["model_identity"] = (
                CHECKPOINT_SHA
                if args.model == "ours"
                else BASE_HASHES["omega_sha256"]
                if args.model == "omega"
                else sha256(Path(args.da3_bundle) / "da3_bundle.json")
            )
        else:
            identity = identity_callback(args, model)
            if (
                not isinstance(identity, dict)
                or not identity.get("model_identity")
                or set(identity) & set(result)
            ):
                raise ValueError(
                    "Custom model identity must not overwrite replica protocol fields"
                )
            result.update(identity)
        context = (
            model.scene_parallel_disabled() if args.model == "ours" else nullcontext()
        )
        with context, torch.inference_mode():
            # Run the actual loaded model on a tiny tensor before any expensive
            # source reads. This is an adapter/runtime smoke, never a quality score.
            from fvtr.benchmark import _validate_output

            size = (
                patch_multiple * max(1, 128 // patch_multiple)
                if patch_multiple is not None
                else 126
                if args.model == "da3"
                else 128
            )
            probe = torch.full((1, 2, 3, size, size), 0.5, device=runtime.device)
            with torch.autocast(
                device_type=runtime.device.type,
                dtype=torch.bfloat16,
                enabled=args.device != "cpu",
            ):
                smoke = model(probe)
            runtime.sync()
            _validate_output(smoke, probe)
            result["device_smoke"] = {
                "status": "passed",
                "input_shape": list(probe.shape),
                "actual_loaded_weights": True,
            }
            del probe, smoke
            for index in range(args.replica, len(data), args.replicas):
                started = time.monotonic()
                sample = data[index]
                batch = default_collate([sample])
                network, transform = prepare_batch(
                    batch,
                    args.content_hw,
                    patch_multiple
                    if patch_multiple is not None
                    else {"ours": 64, "omega": 16, "da3": 14}[args.model],
                )
                images = network["images"].to(runtime.device)
                result["transform"] = transform
                # All replicas time the same first window of their disjoint shard.
                # No publication, metric computation or data loading inside this timing.
                if measure_timing and not result["timing"]:
                    measured = benchmark_model(
                        model,
                        images,
                        runtime,
                        precision="bf16",
                        warmup=args.warmup,
                        iterations=args.iterations,
                        output_tasks="depth_camera_points",
                    )
                    result["timing"].append(
                        dict(
                            sample_index=index, scene_id=sample["scene_id"], **measured
                        )
                    )
                with torch.autocast(
                    device_type=runtime.device.type,
                    dtype=torch.bfloat16,
                    enabled=args.device != "cpu",
                ):
                    prediction = model(images)
                runtime.sync()
                prediction = {
                    k: v.detach().float().cpu()
                    for k, v in prediction.items()
                    if k in ("depth", "intrinsics", "extrinsics")
                }
                del images
                prediction = crop_prediction(prediction, transform)
                target = content_target(network, transform)
                metrics = evaluate_geometry(
                    prediction, target, max_cloud_points=args.cloud_points
                )
                if index in (0, 8, 16, 24, 32, 40):
                    from .previews import write_preview

                    write_preview(
                        out / "samples" / f"sample_{index:06d}",
                        prediction,
                        target,
                        metrics,
                    )
                row = dict(
                    sample_index=index,
                    scene_id=sample["scene_id"],
                    frame_ids=sample["frame_ids"],
                    **metrics,
                )
                result["rows"].append(row)
                atomic_json(out / "progress.json", result)
                print(
                    json.dumps(
                        {
                            "event": "matrix_window",
                            "model": args.model,
                            "content_hw": args.content_hw,
                            "views": args.views,
                            "replica": args.replica,
                            "sample": index,
                            "elapsed_seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
                del prediction, target, network, batch
        result["status"] = "complete"
    except Exception as error:  # noqa: BLE001 - device workers always seal a failure receipt.
        result.update(
            status="capacity_limit" if device_oom(error) else "failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        print(result["traceback"], flush=True)
    finally:
        result["finished_unix"] = time.time()
        atomic_json(out / "result.json", result)
        if runtime is not None:
            runtime.close()
    return result
