"""Six fixed two-view windows, seven forwards each, no optimization or timing claim."""

import argparse
import html
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
import yaml
from measure_reconstruction import collective_call, environment
from PIL import Image

from fvtr.benchmark import _validate_output
from fvtr.data.factory import create_dataset
from fvtr.diagnostics.recovery_probe import (
    CHECKPOINTS,
    INDICES,
    MANIFEST_SHA,
    MODES,
    WINDOW_SHA,
    depth_change,
    intervention,
    weight_audit,
)
from fvtr.io.artifacts import Publisher, atomic_json, sha256
from fvtr.io.inference_checkpoint import load_inference_weights
from fvtr.io.storage import Storage
from fvtr.losses import reconstruction_loss
from fvtr.models import build_model
from fvtr.training.depth_detail import detail_policy, detail_sums, detail_values
from fvtr.training.longrun import source_fingerprint
from fvtr.training.runtime import Runtime
from fvtr.training.trainer import move


def preview_depth(folder, name, depth, valid, near, far):
    values = depth[0, 0].detach().float().cpu().numpy()
    x = np.clip((values - near) / max(far - near, 1e-6), 0, 1)
    rgb = np.stack([x, 1 - abs(2 * x - 1), 1 - x], axis=-1)
    if valid is not None:
        rgb *= valid[0, 0].detach().cpu().numpy()[..., None]
    image = Image.fromarray((rgb * 255).astype(np.uint8))
    image.resize((640, round(640 * image.height / image.width))).save(
        folder / f"{name}.png"
    )


@torch.no_grad()
def probe_case(model, batch, config, index, folder):
    folder.mkdir(parents=True, exist_ok=False)
    skip = model.backend.depth_skip
    before = weight_audit(skip)
    policy = detail_policy(config["evaluation"]["detail_metrics"])
    result = {
        "sample_index": index,
        "scene_id": batch["scene_id"][0],
        "frame_ids": [x[0] for x in batch["frame_ids"]],
        "modes": {},
    }
    baseline = None
    for mode in MODES:
        observed = {}
        with (
            intervention(skip, mode, seed=3409 + index, observations=observed),
            torch.autocast(
                device_type=batch["images"].device.type,
                dtype=torch.bfloat16,
                enabled=config["train"]["bf16"],
            ),
        ):
            prediction = model(batch["images"])
        _validate_output(prediction, batch["images"])
        _, metrics, target = reconstruction_loss(
            prediction, batch, config["train"]["loss_weights"], pose_metrics=True
        )
        metrics = {k: float(v) for k, v in metrics.items()}
        metrics.update(detail_values(detail_sums(prediction, target, policy)))
        if any(
            value is not None and not np.isfinite(value) for value in metrics.values()
        ):
            raise ValueError("Nonfinite diagnostic metric")
        if baseline is None:
            baseline = {
                k: prediction[k].detach().clone()
                for k in ("depth", "extrinsics", "intrinsics", "confidence")
            }
            values = target["depth"][target["valid"]].float().cpu().numpy()
            near, far = np.quantile(values, [0.02, 0.98]).tolist()
            result["depth_color_range"] = [near, far]
            preview_depth(folder, "target", target["depth"], target["valid"], near, far)
            rgb = (
                batch["images"][0, 0].cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255
            ).astype(np.uint8)
            image = Image.fromarray(rgb)
            image.resize((640, round(640 * image.height / image.width))).save(
                folder / "rgb.png"
            )
        invariant = {}
        for key in ("extrinsics", "intrinsics", "confidence"):
            invariant[key] = float((prediction[key] - baseline[key]).abs().max())
            if not torch.allclose(prediction[key], baseline[key], rtol=1e-5, atol=1e-6):
                raise ValueError(f"Probe unexpectedly changed {key}: {mode}")
        result["modes"][mode] = {
            "metrics": metrics,
            "branch": observed,
            "change_from_normal": depth_change(
                prediction["depth"],
                baseline["depth"],
                target,
                policy["log_edge_threshold"],
            ),
            "invariant_max_abs_change": invariant,
        }
        preview_depth(folder, mode, prediction["depth"], None, near, far)
        print(
            json.dumps(
                {
                    "event": "recovery_probe",
                    "sample": index,
                    "mode": mode,
                    "depth_absrel": metrics["depth_absrel"],
                    "edge_absrel": metrics["depth_edge_absrel"],
                }
            ),
            flush=True,
        )
        del prediction, target
    if weight_audit(skip) != before:
        raise ValueError("Diagnostic changed skip parameters")
    atomic_json(folder / "case.json", result)
    return result


def write_report(local, result):
    columns = ("depth_absrel", "depth_edge_absrel", "scene_point_l1")
    summary = {}
    rows = []
    for mode in MODES:
        summary[mode] = {
            key: float(
                np.mean([c["modes"][mode]["metrics"][key] for c in result["cases"]])
            )
            for key in columns
        }
        rows.append(
            "<tr><td>"
            + mode
            + "</td>"
            + "".join(f"<td>{summary[mode][key]:.7f}</td>" for key in columns)
            + "</tr>"
        )
    result["six_window_equal_weight_means"] = summary
    content = '<!doctype html><meta charset="utf-8"><title>v13 recovery diagnostic</title><style>body{font:16px/1.6 system-ui;margin:32px auto;max-width:1400px;padding:0 24px;color:#193044}td,th{padding:10px;border-bottom:1px solid #ddd}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
    content += "<h1>v13 · S2/S3 前向诊断</h1><p>同一权重、6个固定双帧窗口；不训练。指标为六窗口等权平均；图片只展示每个窗口的首帧，共用GT色域。先比较repeat噪声，再解释置零、打乱和偏置对照。feature_only只去掉最后一层bias，上游bias仍保留。特征扰动是机制探针，不是独立训练消融或推理测速。</p>"
    content += (
        "<table><tr><th>mode</th>"
        + "".join(f"<th>{x} ↓</th>" for x in columns)
        + "</tr>"
        + "".join(rows)
        + "</table>"
    )
    for case in result["cases"]:
        prefix = "" if case["rank"] == 0 else f"workers/rank{case['rank']}/"
        prefix += f"samples/sample_{case['sample_index']:06d}/"
        content += f'<h2>窗口 {case["sample_index"]} · {html.escape(case["scene_id"])}</h2><div class="grid">'
        for name in ("rgb", "target", *MODES):
            content += f'<div>{name}<img src="{prefix}{name}.png" alt="{name}"></div>'
        content += "</div>"
    content += '<p><a href="diagnostic.json">完整指标、身份、分支幅度与权重审计</a></p>'
    (local / "report.html").write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-receipt", required=True)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    text = os.path.expandvars(Path(args.config).read_text(encoding="utf-8"))
    if "${" in text or args.cpu_threads < 1:
        raise ValueError("Unresolved config or invalid CPU threads")
    config = yaml.safe_load(text)
    arm = config["model"]["depth_skip"]["placement"]
    torch.set_num_threads(args.cpu_threads)
    rt = Runtime(config["runtime"]["device"])
    rt.seed(3407)
    output = Path(config["runtime"]["output_dir"])
    local = output if rt.rank == 0 else output / "workers" / f"rank{rt.rank}"
    roots = config["runtime"]["destinations"]
    storage = Storage(config["data"].get("backend", "auto"))
    publisher, status = None, "failed"
    try:

        def fresh():
            if len(set(roots)) != 2:
                raise ValueError("Two distinct output destinations required")
            if output.exists() and any(
                p.name not in {"launcher", ".checkpoint-cache"}
                for p in output.iterdir()
            ):
                raise FileExistsError(
                    "Use a new DIAG_ID; diagnostics cannot resume or overwrite"
                )
            if rt.rank == 0:
                for root in roots:
                    if (root.startswith("obs://") or Path(root).exists()) and any(
                        r["uri"].rstrip("/").rsplit("/", 1)[-1] != "launcher"
                        for r in storage.list(root)
                    ):
                        raise FileExistsError(f"Existing diagnostic output: {root}")

        collective_call(rt, "Fresh output check", fresh)
        destinations = (
            roots
            if rt.rank == 0
            else [r.rstrip("/") + f"/workers/rank{rt.rank}" for r in roots]
        )
        publisher = collective_call(
            rt, "Publisher setup", lambda: Publisher(local, destinations, storage)
        )
        receipt = collective_call(
            rt,
            "Receipt",
            lambda: json.loads(Path(args.source_receipt).read_text(encoding="utf-8")),
        )
        rt.require_consensus(
            {
                "pointer": receipt["pointer"],
                "config": config["model"],
                "source": source_fingerprint(),
            },
            "Probe identity",
        )
        if (
            receipt["pointer"]["sha256"] != CHECKPOINTS[arm]
            or receipt["pointer"]["step"] != 1000
        ):
            raise ValueError("Diagnostic requires pinned v13 final1000")
        data = {
            k: v
            for k, v in config["data"].items()
            if k not in {"view_counts", "view_scene_policy"}
        }
        dataset = collective_call(
            rt,
            "Fixed dataset",
            lambda: create_dataset(
                split="val", **data, window_manifest=config["evaluation"]["windows"]
            ),
        )
        rt.require_consensus(
            (
                dataset.fingerprint,
                dataset.window_fingerprint,
                dataset.views,
                len(dataset),
            ),
            "Dataset identity",
        )
        if (
            dataset.fingerprint != MANIFEST_SHA
            or dataset.window_fingerprint != WINDOW_SHA
            or dataset.views != 2
            or len(dataset) != 48
        ):
            raise ValueError("Probe requires exact v13 two-view validation snapshot")
        active = any(index % rt.world == rt.rank for index in INDICES)
        model = None

        def load():
            nonlocal model
            if not active:
                return None
            hashes = {
                key.removesuffix("_checkpoint") + "_sha256": sha256(value)
                for key, value in config["model"].items()
                if key.endswith("_checkpoint")
            }
            model = build_model(config["model"])
            identity = load_inference_weights(model, config["model"], receipt, hashes)
            model = model.to(rt.device).eval().requires_grad_(False)
            return {
                "identity": identity,
                "weights": weight_audit(model.backend.depth_skip),
            }

        audit = collective_call(rt, "Pinned model load", load)
        audits = [a for a in rt.all_objects(audit) if a is not None]
        if not audits or any(a != audits[0] for a in audits[1:]):
            raise ValueError("Weights differ between active diagnostic ranks")
        cases = []
        for index in INDICES:

            def action(index=index):
                if index % rt.world != rt.rank:
                    return None
                batch = move(
                    torch.utils.data.default_collate([dataset[index]]), rt.device
                )
                case = probe_case(
                    model,
                    batch,
                    config,
                    index,
                    local / "samples" / f"sample_{index:06d}",
                )
                return dict(case, rank=rt.rank)

            case = collective_call(rt, f"Window {index}", action)
            if case is not None:
                cases.append(case)
        all_cases = sorted(
            [c for shard in rt.all_objects(cases) for c in shard],
            key=lambda c: c["sample_index"],
        )
        if [c["sample_index"] for c in all_cases] != list(INDICES):
            raise ValueError("Incomplete probe windows")
        result = {
            "schema": "fvtr-recovery-probe-v1",
            "status": "complete",
            "arm": arm,
            "environment": environment(rt),
            "source_tree": source_fingerprint(),
            "model": audits[0],
            "config": config,
            "window_sha256": WINDOW_SHA,
            "cases": all_cases,
            "optimizer_steps": 0,
            "forwards_per_window": len(MODES),
            "timing_claim": False,
            "automatic_model_promotion": False,
        }

        def save():
            if rt.rank == 0:
                write_report(local, result)
            atomic_json(local / "diagnostic.json", result)
            atomic_json(
                local / "rank_status.json",
                {"rank": rt.rank, "status": "complete", "unix_time": time.time()},
            )

        collective_call(rt, "Save diagnostic", save)
        # Synchronize final publication errors before releasing ranks. No next
        # model or training is automatically started by this one-arm probe.
        collective_call(
            rt, "Final double publication", lambda: publisher.close(timeout_seconds=300)
        )
        publisher = None
        status = "complete"
        if rt.rank == 0:
            print(
                json.dumps(
                    {
                        "status": status,
                        "output": str(output / "diagnostic.json"),
                        "optimizer_steps": 0,
                    }
                ),
                flush=True,
            )
    finally:
        try:
            if status != "complete" and publisher is not None:
                atomic_json(
                    local / "rank_status.json",
                    {"rank": rt.rank, "status": status, "unix_time": time.time()},
                )
            if publisher is not None:
                publisher.close(timeout_seconds=30)
        finally:
            rt.close()


if __name__ == "__main__":
    main()
