"""Export the adapter from a checksummed, trusted own-run checkpoint."""

import argparse
import json
from pathlib import Path, PurePosixPath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json, sha256, stage_checked
from fvtr.io.storage import Storage, join


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", required=True)
    p.add_argument("--pointer", choices=["best", "final", "latest"], default="best")
    p.add_argument("--expected-sha256", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", default="auto")
    p.add_argument(
        "--cpu-npu-export",
        action="store_true",
        help="Read the CPU storage payload of trusted torch_npu 2.7 tensors without an NPU runtime",
    )
    a = p.parse_args()
    storage = Storage(a.backend)
    pointer = json.loads(storage.read_control(join(a.run_root, a.pointer + ".json")))
    name = pointer["path"]
    if (
        pointer.get("schema") != "fvtr-checkpoint-v1"
        or pointer["sha256"] != a.expected_sha256
    ):
        raise ValueError("Source checkpoint differs from pinned own-run artifact")
    if (
        PurePosixPath(name).is_absolute()
        or ".." in name.split("/")
        or "\\" in name
        or ":" in name
    ):
        raise ValueError("Invalid checkpoint path")
    path = Path(a.cache) / (a.expected_sha256 + ".pt")
    if not path.exists() or sha256(path) != a.expected_sha256:
        print("Downloading pinned checkpoint to", path, flush=True)
        stage_checked(storage, path, [join(a.run_root, name)], a.expected_sha256)
    import torch
    from safetensors.torch import save_file

    # This command accepts the user's trusted own training artifact only; it has RNG objects.
    if a.cpu_npu_export:
        from fvtr.io.npu_checkpoint import load_trusted_cpu

        state = load_trusted_cpu(path)
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    contract = state["contract"]
    if (
        state["contract_sha256"] != pointer["contract_sha256"]
        or state["step"] != pointer["step"]
    ):
        raise ValueError("Checkpoint/pointer identity mismatch")
    if (
        not contract["model"].get("freeze_encoder")
        or not contract["model"].get("freeze_backend")
        or contract["model"].get("partial_unfreeze") is not None
    ):
        raise ValueError(
            "Adapter-only export requires both pretrained modules to have stayed frozen"
        )
    tensors = {
        k.removeprefix("adapter."): v.detach().cpu().contiguous()
        for k, v in state["model"].items()
        if k.startswith("adapter.")
    }
    adapter = torch.nn.Sequential(
        torch.nn.LayerNorm(1536), torch.nn.Linear(1536, 1024), torch.nn.LayerNorm(1024)
    )
    adapter.load_state_dict(tensors, strict=True)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "adapter.safetensors"
    if weights.exists() or (out / "adapter.json").exists():
        raise FileExistsError("Use a new adapter export directory")
    save_file(tensors, str(weights))
    consumed = None
    if (
        "consumed_microbatches" in state
        and "world_size" in contract
        and "train" in contract
    ):
        consumed = (
            contract["train"].get("sample_offset", 0)
            + state["consumed_microbatches"]
            * contract["world_size"]
            * contract["train"]["scenes_per_rank"]
        )
    atomic_json(
        out / "adapter.json",
        dict(
            schema="fvtr-adapter-init-v1",
            weights=weights.name,
            sha256=sha256(weights),
            encoder_sha256=contract["encoder_sha256"],
            omega_sha256=contract["omega_sha256"],
            source_run=a.run_root,
            source_pointer=pointer,
            source_consumed_samples=consumed,
            parameters=sum(t.numel() for t in tensors.values()),
            semantics="model initialization only; optimizer/scheduler/RNG are not restored; sample offset is explicitly configured by the new run",
        ),
    )
    print("Exported adapter:", weights, flush=True)


if __name__ == "__main__":
    main()
