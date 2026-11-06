import html
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

from fvtr.io.artifacts import atomic_json


def encoder_patch_tokens_per_view(prediction):
    """Count native encoder output, before any post-encoder token pooling.

    Older models expose only the backend token count; it is also their encoder
    count. DINO pool controls expose both to keep the two token budgets distinct.
    """
    return prediction.get(
        "native_encoder_patch_tokens_per_view", prediction["patch_tokens_per_view"]
    )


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


def preview(
    publisher,
    step,
    batch,
    prediction,
    target,
    max_views=2,
    *,
    label=None,
    scene_preview=False,
    sample_index=None,
):
    """Save numeric predictions plus a fixed-scale RGB/target/prediction preview."""
    with publisher.lock:
        folder = publisher.source / "samples" / (label or "") / f"step_{step:08d}"
        if sample_index is not None:
            folder = folder / f"sample_{sample_index:06d}"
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
        if sample_index is not None:
            # Display-only thumbnails. Scientific arrays and PLY retain the
            # original network grid and explicitly recorded GT mask.
            detail_rows = []
            for view, (r, g, p, m) in enumerate(zip(rgb, gt, pred, valid)):
                image = (np.clip(r, 0, 1) * 255).astype(np.uint8)
                Image.fromarray(image).save(folder / f"rgb_{view:02d}.png")
                error = np.zeros_like(g)
                error[m] = np.abs(p[m] - g[m]) / np.maximum(g[m], 1e-8)
                t = np.clip(error, 0, 1)
                error_rgb = (
                    np.stack([t, 0.15 * (1 - t), 1 - t], -1) * m[..., None] * 255
                ).astype(np.uint8)
                full_pred = color(p, np.ones_like(m))
                panels = [image, color(g, m), full_pred, error_rgb]
                panels = [
                    np.array(
                        Image.fromarray(x).resize(
                            (640, round(x.shape[0] * 640 / x.shape[1])),
                            Image.Resampling.LANCZOS,
                        )
                    )
                    for x in panels
                ]
                detail_rows.append(np.concatenate(panels, axis=1))
            Image.fromarray(np.concatenate(detail_rows)).save(folder / "comparison.png")
        if scene_preview:
            # Numeric geometry retains every view, even when the PNG shows fewer.
            gt = target["depth"][0].detach().cpu().numpy()
            pred = prediction["depth"][0].detach().cpu().numpy()
            valid = target["valid"][0].detach().cpu().numpy()
            from fvtr.losses import scene_points

            predicted_points = (
                scene_points(
                    prediction["depth"],
                    prediction["extrinsics"],
                    prediction["intrinsics"],
                )[0]
                .detach()
                .cpu()
                .numpy()
            )
            target_points = target["points"][0].detach().cpu().numpy()
            colors = batch["images"][0].detach().cpu().permute(0, 2, 3, 1).numpy()
            for name, points in (
                ("predicted_scene", predicted_points),
                ("target_scene", target_points),
            ):
                write_point_cloud(
                    folder / (name + ".ply"),
                    points[:, ::8, ::8],
                    colors[:, ::8, ::8],
                    valid[:, ::8, ::8],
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
                sample_index=sample_index,
                scene_id=batch["scene_id"][0],
                frame_ids=[x[0] for x in batch["frame_ids"]],
                reference_index=0,
                depth_color_range=[float(near), float(far)],
                supervision=(
                    batch.get("supervision")
                    or [
                        "DL3DV pseudo geometry; shared color scale; invalid pixels black"
                    ]
                )[0],
                network_resolution=list(batch["images"].shape[-2:]),
                comparison_columns=[
                    "RGB",
                    "GT depth",
                    "prediction (unmasked)",
                    "AbsRel error (0-1)",
                ],
                **(
                    dict(
                        point_clouds="predicted/target scene in shared normalized reference coordinates; GT-valid mask; pixel stride 8; no alignment or meshing",
                        numeric_views=len(pred),
                        preview_views=len(rows),
                    )
                    if scene_preview
                    else {}
                ),
            ),
        )


def write_point_cloud(path, points, colors, valid):
    mask = valid & np.isfinite(points).all(-1)
    vertices = np.empty(
        int(mask.sum()),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    xyz, rgb = points[mask], (np.clip(colors[mask], 0, 1) * 255).astype(np.uint8)
    for i, name in enumerate(("x", "y", "z")):
        vertices[name] = xyz[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        vertices[name] = rgb[:, i]
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex "
        + str(len(vertices))
        + "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertices.tobytes())


def dashboard(output):
    output = Path(output)
    supervision = "DL3DV pseudo geometry"
    run_path = output / "run.json"
    if run_path.is_file():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        dataset = run.get("config", {}).get("data", {}).get("dataset")
        supervision = {
            "mvs_synth": "MVS-Synth synthetic GT; scene-normalized evaluation",
            "scannetpp": "ScanNet++ v2 rendered mesh GT; anonymization-valid mask; scene-normalized evaluation",
        }.get(dataset, supervision)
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
        "scene_point_l1",
        "scene_point_l2",
        "views_per_scene",
        "depth_log_gradient_mae",
        "depth_edge_absrel",
        "depth_valid_neighbor_pairs",
        "depth_edge_pixels",
        "surface_normal_loss",
        "surface_normal_valid_fraction",
        "coarse_depth_log_l1",
        "coarse_depth_absrel",
        "quality_aux_loss",
        "peak_memory_bytes",
        "peak_reserved_fraction",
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
    phase_colors = {
        "train": "#41c7b9",
        "val": "#f1b45b",
        "val_1v": "#e883ae",
        "val_2v": "#7dd3fc",
        "val_4v": "#a3d977",
        "val_8v": "#93a4ff",
        "val_16v": "#c7a0ef",
    }

    def numeric(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    for key in keys:
        observed = [r for r in rows if key in r]
        if not observed:
            continue
        phases = sorted(
            {str(r.get("phase", "train")) for r in observed},
            key=lambda phase: (
                list(phase_colors).index(phase)
                if phase in phase_colors
                else len(phase_colors),
                phase,
            ),
        )
        values = [r for r in observed if numeric(r[key])]
        if not values:
            legends = " · ".join(
                html.escape(phase) + ": unavailable" for phase in phases
            )
            charts.append(
                f"<section><h2>{html.escape(key)}</h2><p>{legends}</p><small>No valid measurements; unavailable values are not zero.</small></section>"
            )
            continue
        xs = [r["step"] for r in values]
        ys = [r[key] for r in values]
        lo, hi = min(ys), max(ys)
        xlo, xhi = min(xs), max(xs)
        lines, legends = [], []
        for phase in phases:
            color = phase_colors.get(phase, "#f4f4f5")
            phase_rows = [r for r in observed if str(r.get("phase", "train")) == phase]
            series = [r for r in phase_rows if numeric(r[key])]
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
            last = phase_rows[-1][key]
            latest = f"{last:.5g}" if numeric(last) else "unavailable"
            missing = len(phase_rows) - len(series)
            note = f" ({missing} unavailable)" if missing else ""
            legends.append(
                f'<span style="color:{color}">{html.escape(phase)}: {latest}{note}</span>'
            )
        label = key
        if key == "DI_throughput":
            units = sorted({r["DI_throughput_unit"] for r in values})
            label += f" ({', '.join(units)})"
        charts.append(
            f'<section><h2>{html.escape(label)}</h2><p>{" · ".join(legends)}</p><svg viewBox="0 0 500 180">{"".join(lines)}</svg><small>step {xlo}–{xhi} · range {lo:.4g}–{hi:.4g}</small></section>'
        )
    samples = sorted(
        (output / "samples").rglob("rgb_target_prediction.png"),
        key=lambda p: p.parent.name,
    )[-6:]
    pictures = "".join(
        f'<figure><img src="{x.relative_to(output).as_posix()}"><figcaption>{x.parent.relative_to(output / "samples").as_posix()}: RGB / target / prediction</figcaption></figure>'
        for x in samples
    )
    page = (
        '<!doctype html><meta charset="utf-8"><title>FVTR experiment</title><style>body{background:#121922;color:#e1e9f1;font:16px system-ui;max-width:1100px;margin:32px auto}main{display:grid;grid-template-columns:1fr 1fr;gap:16px}section{padding:16px;background:#1e2937;border-radius:12px}h2{font-size:17px}img{max-width:100%}small{color:#a9bbcb}</style><h1>FVTR-Omega experiment</h1><p>SP=1 · '
        + html.escape(supervision)
        + ". Input resolution and frame counts are recorded per run. Training throughput includes online data reads; validation and checkpoint time are logged separately. DI_throughput counts raw encoder patch tokens per second per device, including accumulation, excluding prefix tokens. Compare image throughput alongside token throughput when token counts differ. Missing or nonfinite measurements are unavailable, never zero.</p><main>"
        + "".join(charts)
        + "</main>"
        + pictures
    )
    tmp = output / "dashboard.html.partial"
    tmp.write_text(page, encoding="utf-8")
    # Windows readers/scanners can briefly deny an otherwise valid atomic
    # replace. Keep the old page intact; retry only those sharing/access errors.
    for delay in (0.1, 0.2, 0.4, 0.8, None):
        try:
            tmp.replace(output / "dashboard.html")
            break
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or delay is None:
                raise
            time.sleep(delay)
