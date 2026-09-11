"""Explicit diagnostic only: real weights, extension gradients and cache equivalence."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from fvtr.models import build_model
from fvtr.models.hybrid import FastViTHDOmega
from fvtr.io.artifacts import atomic_json
from fvtr.training.extensions import ExtensionTask
from fvtr.training.runtime import Runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rt = Runtime(args.device)
    root = Path(args.deps)
    cfg = dict(
        name="fastvithd_omega",
        encoder_checkpoint=str(root / "checkpoints/fastvithd_apple.safetensors"),
        omega_checkpoint=str(root / "checkpoints/vggt_omega_1b_416_reproduce.pt"),
        extensions=dict(enabled=True),
    )
    model = build_model(cfg).to(rt.device).eval()
    images = torch.rand(1, 3, 3, args.height, args.width, device=rt.device)
    with torch.no_grad():
        baseline = FastViTHDOmega.forward(model, images[:, :2])
        dormant = model(images[:, :2])
    for key in ("depth", "pose_enc", "confidence"):
        torch.testing.assert_close(baseline[key], dormant[key], atol=1e-6, rtol=1e-5)
    del model, baseline, dormant
    # Small query counts keep this an interface check; the dormant config records 32/64.
    cfg["extensions"] = dict(
        enabled=True,
        scene_tokens=2,
        fvtr=dict(enabled=True, front_layers=4, tail_attention="scene"),
        highres_memory=dict(enabled=True, dim=64, tokens_per_stage=[4, 4], layers=1),
        refinement=dict(enabled=True),
        memory_aux=dict(enabled=True, queries=16, hard_ratio=0.5, weight=0.1),
        cache=dict(enabled=True, max_entries=4, max_bytes=128 * 1024**2),
    )
    model = build_model(cfg).to(rt.device).train()
    batch = dict(
        images=images[:, :2],
        depth=torch.ones(1, 2, args.height, args.width, device=rt.device),
        valid=torch.ones(
            1, 2, args.height, args.width, dtype=torch.bool, device=rt.device
        ),
        intrinsics=torch.tensor(
            [
                [args.width, 0, args.width / 2],
                [0, args.width, args.height / 2],
                [0, 0, 1],
            ],
            device=rt.device,
        ).expand(1, 2, 3, 3),
        camera_to_world=torch.eye(4, device=rt.device).expand(1, 2, 4, 4),
    )
    task = ExtensionTask(
        dict(
            model=cfg,
            data=dict(views=2),
            runtime={},
            train=dict(loss_weights={"depth": 1.0, "camera": 1.0, "gradient": 0.1}),
        ),
        rt,
    )
    prediction = model(batch["images"])
    loss, metrics, _ = task.loss(model, prediction, batch, None)
    loss.backward()
    gradient_report = {}
    for name in (
        "adapter",
        "memory",
        "query_decoder",
        "refinement",
        "view_time_position",
    ):
        module = getattr(model, name)
        gradients = [p.grad for p in module.parameters() if p.requires_grad]
        if not all(g is not None and torch.isfinite(g).all() for g in gradients):
            raise ValueError(f"Missing/nonfinite gradients: {name}")
        norm = sum(g.norm().item() for g in gradients)
        if not norm > 0:
            raise ValueError(f"Zero gradient: {name}")
        gradient_report[name] = norm
    if (
        model.scene_tokens.grad is None
        or not torch.isfinite(model.scene_tokens.grad).all()
    ):
        raise ValueError("Invalid scene token gradient")
    model.zero_grad(set_to_none=True)
    model.eval()
    identity = dict(
        scene_id="synthetic-scene",
        reference_id="frame-0",
        preprocessing_id=f"fp32-{args.height}-{args.width}",
        content_keys=["immutable-frame-0", "immutable-frame-1"],
    )
    with torch.no_grad():
        model(images[:, :2], cache_identity=identity)
        identity["content_keys"].append("immutable-frame-2")
        cached = model(images, cache_identity=identity)
        direct = model(images)
        for key in ("depth", "pose_enc", "confidence"):
            torch.testing.assert_close(cached[key], direct[key], atol=2e-5, rtol=2e-4)
        if cached["cache_stats"]["hits"] < 2:
            raise ValueError("History prefix was not reused")
        model.adapter[1].weight.add_(1e-5)
        changed = model(images, cache_identity=identity)
        if changed["cache_stats"]["hits"] != 0:
            raise ValueError("Cache survived a model parameter update")
    report = dict(
        status="passed",
        device=str(rt.device),
        precision="fp32",
        input_shape=list(images.shape),
        baseline_router_parity=True,
        extension_gradients=gradient_report,
        scene_token_gradient="finite",
        cache_history_reuse=cached["cache_stats"],
        cache_weight_invalidation=True,
        loss=float(loss.detach()),
        metrics={k: float(v) for k, v in metrics.items()},
        config=cfg["extensions"],
        note="Explicit synthetic diagnostic; no training config changed. Full official pretrained modules, reduced query counts. Not convergence, performance or HCCL evidence.",
    )
    atomic_json(args.output, report)
    print(report)
    rt.close()


if __name__ == "__main__":
    main()
