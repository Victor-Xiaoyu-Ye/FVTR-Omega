"""Check online DL3DV masks and CPU/device geometry without loading checkpoints."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from torch.utils.data import DataLoader, Subset

from fvtr.data.dl3dv import DL3DVOnline
from fvtr.geometry import count_valid, normalize_targets
from fvtr.io.artifacts import atomic_json
from fvtr.training.runtime import Runtime


def inspect_mask(cpu, device):
    dims = (1, 2, 3)
    result = dict(
        shape=list(cpu.shape),
        cpu_storage_bytes=cpu.view(torch.uint8).unique().tolist(),
        cpu_per_frame=count_valid(cpu, (-2, -1)).tolist(),
        cpu_counts=count_valid(cpu, dims).tolist(),
        device_bool_counts=device.sum(dims).cpu().tolist(),
        device_int32_counts=count_valid(device, dims).cpu().tolist(),
        device_fp32_counts=device.float().sum(dims).cpu().tolist(),
    )
    result["legacy_bool_matches"] = result["device_bool_counts"] == result["cpu_counts"]
    result["passed"] = (
        set(result["cpu_storage_bytes"]) <= {0, 1}
        and result["device_int32_counts"] == result["cpu_counts"]
        and result["device_fp32_counts"] == result["cpu_counts"]
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--device", choices=("cpu", "npu", "cuda"), default="npu")
    p.add_argument("--backend", default="auto")
    p.add_argument("--split", choices=("train", "val"), default="train")
    p.add_argument("--sample-index", type=int, default=0)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=448)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--max-stride", type=int, default=8)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    if a.samples < 1 or a.sample_index < 0 or a.workers < 0:
        p.error(
            "samples must be positive; sample-index and workers must be nonnegative"
        )
    rt = Runtime(a.device)
    report = dict(
        status="failed", device=str(rt.device), torch=torch.__version__, samples=[]
    )
    if a.device == "npu":
        report["torch_npu"] = sys.modules["torch_npu"].__version__
    try:
        if rt.world != 1:
            raise ValueError(
                "Run this diagnostic with python on one device, not torchrun"
            )
        synthetic = torch.ones(1, a.views, a.height, a.width, dtype=torch.bool)
        report["synthetic"] = inspect_mask(synthetic, synthetic.to(rt.device))
        if not report["synthetic"]["passed"]:
            raise ValueError("Synthetic mask counting mismatch; see diagnostic JSON")
        dataset = DL3DVOnline(
            a.manifest,
            a.split,
            views=a.views,
            resolution=(a.height, a.width),
            seed=a.seed,
            max_stride=a.max_stride,
            backend=a.backend,
        )
        indices = list(range(a.sample_index, a.sample_index + a.samples))
        loader = DataLoader(
            Subset(dataset, indices),
            batch_size=1,
            num_workers=a.workers,
            generator=torch.Generator().manual_seed(a.seed),
        )
        for cpu in loader:
            batch = {
                key: value.to(rt.device) if isinstance(value, torch.Tensor) else value
                for key, value in cpu.items()
            }
            row = dict(
                sample_index=cpu["sample_index"].tolist(),
                scene_id=cpu["scene_id"],
                frame_ids=cpu["frame_ids"],
                mask=inspect_mask(cpu["valid"], batch["valid"]),
            )
            report["samples"].append(row)
            if not row["mask"]["passed"]:
                raise ValueError("Online mask counting mismatch; see diagnostic JSON")
            reference = normalize_targets(cpu)
            target = normalize_targets(batch)
            row["cpu_scale"] = reference["scale"].tolist()
            row["device_scale"] = target["scale"].cpu().tolist()
            torch.testing.assert_close(
                target["scale"].cpu(),
                reference["scale"],
                rtol=1e-3,
                atol=1e-5,
            )
            row["passed"] = True
            print(json.dumps(row), flush=True)
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        atomic_json(a.output, report)
        print(json.dumps(dict(status=report["status"], output=a.output)), flush=True)
        rt.close()


if __name__ == "__main__":
    main()
