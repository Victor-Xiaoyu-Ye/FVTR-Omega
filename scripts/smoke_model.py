"""Real official checkpoint load + forward/backward check; never downloads data."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from fvtr.models import build_model
from fvtr.io.artifacts import atomic_json
from fvtr.training.runtime import Runtime


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deps", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", required=True)
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--bf16", action="store_true")
    a = p.parse_args()
    rt = Runtime(a.device)
    torch.set_num_threads(4)
    root = Path(a.deps)
    start = time.perf_counter()
    model = build_model(
        dict(
            name="fastvithd_omega",
            encoder_checkpoint=str(root / "checkpoints/fastvithd_apple.safetensors"),
            omega_checkpoint=str(root / "checkpoints/vggt_omega_1b_416_reproduce.pt"),
            freeze_encoder=True,
            freeze_backend=True,
        )
    ).to(rt.device)
    images = torch.rand(1, 2, 3, a.height, a.width, device=rt.device)
    with torch.autocast(
        device_type=rt.device.type, dtype=torch.bfloat16, enabled=a.bf16
    ):
        out = model(images)
    loss = out["depth"].log().mean() + out["pose_enc"].square().mean()
    loss.backward()
    rt.sync()
    gradients = [p.grad for p in model.adapter.parameters()]
    if not all(g is not None and torch.isfinite(g).all() for g in gradients):
        raise ValueError("Invalid adapter gradients")
    if not sum(g.abs().sum().item() for g in gradients) > 0:
        raise ValueError("Zero adapter gradients")
    if any(p.grad is not None for p in model.encoder.parameters()) or any(
        p.grad is not None for p in model.backend.parameters()
    ):
        raise ValueError("Frozen model unexpectedly has gradients")
    report = dict(
        status="passed",
        device=str(rt.device),
        precision="bf16" if a.bf16 else "fp32",
        input_shape=list(images.shape),
        depth_shape=list(out["depth"].shape),
        coarse_shape=list(out["depth_coarse"].shape),
        patch_tokens=out["patch_tokens_per_view"],
        encoder_load=model.encoder.load_report,
        omega_load=model.backend.load_report,
        adapter_gradient_norm=sum(g.norm().item() for g in gradients),
        seconds=time.perf_counter() - start,
        note="Synthetic input interface test with real pretrained weights; not a reconstruction accuracy or NPU speed benchmark.",
    )
    atomic_json(a.output, report)
    print(json.dumps(report, indent=2))
    rt.close()


if __name__ == "__main__":
    main()
