"""Check mixed-view model shapes and scene-loss gradients using local base weights."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
import yaml

from fvtr.io.artifacts import atomic_json
from fvtr.losses import reconstruction_loss
from fvtr.models import build_model
from fvtr.models.stage_initialization import stage_tensor_names
from fvtr.training.optimizer import build_optimizer, group_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("cpu", "npu"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(3407)
    if args.device == "npu":
        import torch_npu  # noqa: F401

        torch.npu.set_device(0)
    device = torch.device(args.device)
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(
        (root / "configs/dl3dv_scene_v8.yaml")
        .read_text(encoding="utf-8")
        .replace("${FVTR_DEPS}", Path(args.deps).as_posix())
    )
    model = build_model(cfg["model"]).to(device)
    optimizer, audit = build_optimizer(model, cfg["train"])
    selected = stage_tensor_names(model.state_dict(), cfg["model"])
    actual = sorted(
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    )
    buffers = set(dict(model.named_buffers()))
    if set(selected) - buffers != set(actual):
        raise ValueError(
            "Stage export does not cover exactly the trainable parameters and their buffers"
        )
    h, w = cfg["data"]["resolution"]
    checks = []
    model.eval()
    for views in cfg["data"]["view_counts"]:
        started = time.perf_counter()
        images = torch.rand(1, views, 3, h, w, device=device)
        with torch.no_grad():
            result = model(images)
        if result["depth"].shape != (1, views, h, w):
            raise ValueError("Unexpected scene depth shape")
        for key in ("depth", "extrinsics", "intrinsics", "pose_enc"):
            if not torch.isfinite(result[key]).all():
                raise FloatingPointError(key)
        row = dict(
            views=views,
            shape=list(result["depth"].shape),
            patch_tokens_per_view=result["patch_tokens_per_view"],
            seconds=time.perf_counter() - started,
        )
        checks.append(row)
        print(json.dumps(row), flush=True)
        del result, images
    model.train()
    views = 2
    batch = dict(
        images=torch.rand(1, views, 3, h, w, device=device),
        depth=torch.full((1, views, h, w), 2.0, device=device),
        valid=torch.ones(1, views, h, w, dtype=torch.bool, device=device),
        intrinsics=torch.tensor(
            [[400.0, 0.0, w / 2], [0.0, 400.0, h / 2], [0.0, 0.0, 1.0]], device=device
        ).repeat(1, views, 1, 1),
        camera_to_world=torch.eye(4, device=device).repeat(1, views, 1, 1),
    )
    batch["camera_to_world"][:, 1, 0, 3] = 0.1
    result = model(batch["images"])
    loss, metrics, _ = reconstruction_loss(
        result, batch, cfg["train"]["loss_weights"], pose_metrics=True
    )
    loss.backward()
    groups = group_statistics(optimizer)
    for name, value in groups.items():
        if name.startswith("gradient_norm_") and (
            not torch.isfinite(value) or value <= 0
        ):
            raise ValueError(f"Invalid gradient group: {name}")
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    report = dict(
        status="passed",
        device=args.device,
        precision="fp32",
        initialization="official local base weights and seeded random adapter; NOT v7 accuracy validation or an inference benchmark",
        forward_checks=checks,
        backward_views=views,
        trainable=audit["trainable_parameters"],
        exported_tensor_count=len(selected),
        exported_buffer_names=sorted(set(selected) & buffers),
        gradient_norm=float(norm),
        groups={k: float(v) for k, v in groups.items()},
        metrics={k: float(v) for k, v in metrics.items()},
    )
    atomic_json(args.output, report)
    print("Scene model shape/gradient check passed:", args.output, flush=True)


if __name__ == "__main__":
    main()
