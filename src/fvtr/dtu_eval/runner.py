"""One independent NPU, RGB-only model calls; all GT scoring runs later on CPU."""

import json
import math
import os
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fvtr.benchmark import _validate_output, benchmark_model
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.measurement_capacity import device_oom
from fvtr.paper_eval.runner import environment, load_model
from fvtr.training.runtime import Runtime

from .formats import rgb
from .protocol import protocol


def input_images(record, cache, views, model):
    frame_lookup = {f["camera_index"]: f for f in record["frames"]}
    selected = [frame_lookup[i] for i in protocol(views)["camera_indices"]]
    images = []
    for frame in selected:
        asset = frame["rgb"]
        path = Path(cache) / asset["cache_relative"]
        if sha256(path) != asset["sha256"]:
            raise ValueError("DTU RGB changed after audit")
        images.append(torch.from_numpy(rgb(path)).permute(2, 0, 1).float() / 255)
    tensor = torch.stack(images)[None]
    h, w = record["native_hw"]
    multiple = {"ours": 64, "omega": 16, "da3": 14}[model]
    nh, nw = math.ceil(h / multiple) * multiple, math.ceil(w / multiple) * multiple
    top, left = (nh - h) // 2, (nw - w) // 2
    tensor = F.pad(tensor, (left, nw - w - left, top, nh - h - top))
    return tensor, {
        "content_hw": [h, w],
        "network_hw": [nh, nw],
        "top": top,
        "left": left,
        "rgb_resize": "none",
        "camera_indices": protocol(views)["camera_indices"],
    }


def run(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path(a.manifest).read_text())["rows"]
    scenes = rows[a.node_rank :: a.nodes][a.replica :: 8]
    result = {
        "status": "failed",
        "model": a.model,
        "views": a.views,
        "replica": a.replica,
        "rows": [],
        "input_gt": False,
        "identity": a.identity,
    }
    runtime = None
    phase = "setup"
    try:
        if not scenes:
            result["status"] = "complete"
            return result
        torch.set_num_threads(2)
        runtime = Runtime(a.device)
        runtime.seed(3407)
        result["environment"] = environment(runtime)
        phase = "model_load"
        model = (
            load_model(a.model, a.cache, a.deps, a.da3_bundle).to(runtime.device).eval()
        )
        model.requires_grad_(False)
        context = (
            model.scene_parallel_disabled() if a.model == "ours" else nullcontext()
        )
        with context, torch.inference_mode():
            phase = "device_smoke"
            size = 126 if a.model == "da3" else 128
            smoke = torch.full((1, 2, 3, size, size), 0.5, device=runtime.device)
            with torch.autocast(
                runtime.device.type, dtype=torch.bfloat16, enabled=a.device != "cpu"
            ):
                probe = model(smoke)
            runtime.sync()
            _validate_output(probe, smoke)
            del probe, smoke
            for record in scenes:
                phase = "rgb_staging"
                images, transform = input_images(record, a.cache, a.views, a.model)
                images = images.to(runtime.device)
                phase = "native_benchmark"
                timing = benchmark_model(
                    model,
                    images,
                    runtime,
                    precision="bf16",
                    warmup=a.warmup,
                    iterations=a.iterations,
                    output_tasks="depth_camera_points",
                )
                phase = "native_prediction"
                with torch.autocast(
                    runtime.device.type, dtype=torch.bfloat16, enabled=a.device != "cpu"
                ):
                    prediction = model(images)
                runtime.sync()
                _validate_output(prediction, images)
                phase = "prediction_export"
                values = {
                    k: prediction[k][0].detach().float().cpu().numpy()
                    for k in ("depth", "intrinsics", "extrinsics")
                }
                top, left = transform["top"], transform["left"]
                h, w = transform["content_hw"]
                values["depth"] = values["depth"][:, top : top + h, left : left + w]
                values["intrinsics"][:, 0, 2] -= left
                values["intrinsics"][:, 1, 2] -= top
                path = out / f"{record['scene']}.npz"
                temporary = path.with_suffix(".partial.npz")
                np.savez_compressed(
                    temporary,
                    **values,
                    camera_indices=np.asarray(transform["camera_indices"]),
                )
                os.replace(temporary, path)
                result["rows"].append(
                    {
                        "scene": record["scene"],
                        "status": "complete",
                        "path": path.name,
                        "sha256": sha256(path),
                        "transform": transform,
                        "timing": timing,
                    }
                )
                atomic_json(out / "progress.json", result)
                print(
                    f"DTU prediction {a.model}/{a.views}v {record['scene']} complete",
                    flush=True,
                )
                del prediction, images, values
        result["status"] = "complete"
    except Exception as exc:  # noqa: BLE001 -- always write a device failure receipt.
        result.update(
            status="capacity_limit"
            if device_oom(exc) and phase in ("native_benchmark", "native_prediction")
            else "failed",
            failed_phase=phase,
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
        )
        # An OOM is evidence only for all uncompleted scans assigned to this replica.
        completed = {r["scene"] for r in result["rows"]}
        for record in scenes:
            if record["scene"] not in completed:
                result["rows"].append(
                    {
                        "scene": record["scene"],
                        "status": result["status"],
                        "error": str(exc),
                    }
                )
        print(result["traceback"], flush=True)
    finally:
        result["finished_unix"] = time.time()
        atomic_json(out / "result.json", result)
        if runtime:
            runtime.close()
    return result
