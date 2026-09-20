import html
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from fvtr.io.artifacts import atomic_json


def training_throughput(runtime, *, local_patch_tokens, local_images, seconds):
    """Raw encoder patch tokens/s/device for one completed optimizer update.

    Counts include every accumulation microbatch, excluding channels, prefix
    tokens and recomputation. The caller synchronizes the device and supplies
    the slowest rank's update time, before validation/checkpoint/logging work.
    Average counts across ranks so the rate remains per device for any world size.
    """
    tokens, images = runtime.reduce([local_patch_tokens, local_images]).tolist()
    return dict(
        DI_throughput=tokens / seconds,
        DI_throughput_unit=f"tokens/s/{runtime.device.type}",
        DI_token_basis="encoder_patch_tokens",
        patch_tokens_per_step_per_rank=tokens,
        global_images_per_second=images * runtime.world / seconds,
    )


def append_metrics(publisher, record):
    with publisher.lock:
        with (publisher.source / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(dict(record, unix_time=time.time()), ensure_ascii=False)
                + "\n"
            )


def preview(publisher, step, batch, prediction, target, max_views=2):
    """Save numeric predictions plus a fixed-scale RGB/target/prediction preview."""
    with publisher.lock:
        folder = publisher.source / "samples" / f"step_{step:08d}"
        folder.mkdir(parents=True, exist_ok=True)
        rgb = batch["images"][0, :max_views].detach().cpu().permute(0, 2, 3, 1).numpy()
        gt = target["depth"][0, :max_views].detach().cpu().numpy()
        pred = prediction["depth"][0, :max_views].detach().cpu().numpy()
        valid = target["valid"][0, :max_views].detach().cpu().numpy()
        values = gt[valid]
        near, far = np.quantile(values, [0.02, 0.98])

        def color(x, mask):
            t = np.clip((x - near) / max(far - near, 1e-6), 0, 1)
            colors = np.stack([t, 1 - np.abs(2 * t - 1), 1 - t], axis=-1)
            return (colors * mask[..., None] * 255).astype(np.uint8)

        rows = [
            np.concatenate(
                [(r * 255).astype(np.uint8), color(g, m), color(p, m)], axis=1
            )
            for r, g, p, m in zip(rgb, gt, pred, valid)
        ]
        Image.fromarray(np.concatenate(rows, axis=0)).save(
            folder / "rgb_target_prediction.png"
        )
        np.savez_compressed(
            folder / "geometry.npz",
            depth=pred,
            target=gt,
            valid=valid,
            extrinsics=prediction["extrinsics"][0].detach().cpu().numpy(),
            intrinsics=prediction["intrinsics"][0].detach().cpu().numpy(),
            target_extrinsics=target["extrinsics"][0].detach().cpu().numpy(),
            target_intrinsics=target["intrinsics"][0].detach().cpu().numpy(),
        )
        atomic_json(
            folder / "sample.json",
            dict(
                step=step,
                scene_id=batch["scene_id"][0],
                frame_ids=[x[0] for x in batch["frame_ids"]],
                reference_index=0,
                depth_color_range=[float(near), float(far)],
                supervision="DL3DV pseudo geometry; shared color scale; invalid pixels black",
            ),
        )


def dashboard(output):
    output = Path(output)
    path = output / "metrics.jsonl"
    rows = (
        [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        if path.exists()
        else []
    )
    charts = []
    keys = (
        "loss",
        "depth_absrel",
        "depth_delta1",
        "DI_throughput",
        "global_images_per_second",
        "data_seconds",
        "geometry_resampled_windows",
        "geometry_rejected_windows",
    )
    keys += tuple(
        sorted(
            {
                k
                for row in rows
                for k in row
                if k.startswith(
                    (
                        "camera_",
                        "gradient_norm_",
                        "learning_rate_",
                        "listed_",
                        "not_listed_",
                    )
                )
            }
        )
    )
    for key in keys:
        values = [r for r in rows if key in r]
        if not values:
            continue
        xs = [r["step"] for r in values]
        ys = [r[key] for r in values]
        lo, hi = min(ys), max(ys)
        xlo, xhi = min(xs), max(xs)
        lines, legends = [], []
        for phase, color in (("train", "#41c7b9"), ("val", "#f1b45b")):
            series = [r for r in values if r.get("phase", "train") == phase]
            if not series:
                continue
            points = " ".join(
                f"{20 + 460 * (r['step'] - xlo) / max(xhi - xlo, 1):.1f},{155 - 130 * (r[key] - lo) / max(hi - lo, 1e-12):.1f}"
                for r in series
            )
            lines.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
            for pair in points.split():
                x, y = pair.split(",")
                lines.append(f'<circle cx="{x}" cy="{y}" r="2" fill="{color}"/>')
            legends.append(
                f'<span style="color:{color}">{phase}: {series[-1][key]:.5g}</span>'
            )
        label = key
        if key == "DI_throughput":
            units = sorted({r["DI_throughput_unit"] for r in values})
            label += f" ({', '.join(units)})"
        charts.append(
            f'<section><h2>{html.escape(label)}</h2><p>{" · ".join(legends)}</p><svg viewBox="0 0 500 180">{"".join(lines)}</svg><small>step {xlo}–{xhi} · range {lo:.4g}–{hi:.4g}</small></section>'
        )
    samples = sorted((output / "samples").glob("step_*/rgb_target_prediction.png"))[-4:]
    pictures = "".join(
        f'<figure><img src="{x.relative_to(output).as_posix()}"><figcaption>{x.parent.name}: RGB / target / prediction</figcaption></figure>'
        for x in samples
    )
    page = (
        '<!doctype html><meta charset="utf-8"><title>FVTR experiment</title><style>body{background:#121922;color:#e1e9f1;font:16px system-ui;max-width:1100px;margin:32px auto}main{display:grid;grid-template-columns:1fr 1fr;gap:16px}section{padding:16px;background:#1e2937;border-radius:12px}h2{font-size:17px}img{max-width:100%}small{color:#a9bbcb}</style><h1>FVTR-Omega pilot</h1><p>Low resolution · SP=1 · DL3DV pseudo geometry. Training throughput includes online data reads; validation and checkpoint time are logged separately. DI_throughput counts raw encoder patch tokens per second per device, including accumulation, excluding prefix tokens. Compare image throughput alongside token throughput when token counts differ.</p><main>'
        + "".join(charts)
        + "</main>"
        + pictures
    )
    tmp = output / "dashboard.html.partial"
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(output / "dashboard.html")
