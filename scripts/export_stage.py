"""Export all adapted v7 weights from a pinned, trusted own-run checkpoint."""

import argparse
import json
from pathlib import Path, PurePosixPath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import sha256, stage_checked
from fvtr.io.storage import Storage, join


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", required=True)
    p.add_argument("--pointer", default="best", choices=("best", "latest", "final"))
    p.add_argument("--expected-sha256", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", default="auto")
    a = p.parse_args()
    storage = Storage(a.backend)
    pointer = json.loads(storage.read_control(join(a.run_root, a.pointer + ".json")))
    name = pointer["path"]
    if (
        pointer.get("schema") != "fvtr-checkpoint-v1"
        or pointer["sha256"] != a.expected_sha256
    ):
        raise ValueError("Source differs from pinned own-run checkpoint")
    if (
        PurePosixPath(name).is_absolute()
        or ".." in name.split("/")
        or "\\" in name
        or ":" in name
    ):
        raise ValueError("Invalid checkpoint path")
    path = Path(a.cache) / (a.expected_sha256 + ".pt")
    if not path.exists() or sha256(path) != a.expected_sha256:
        print("Downloading pinned stage checkpoint to", path, flush=True)
        stage_checked(storage, path, [join(a.run_root, name)], a.expected_sha256)
    from fvtr.io.npu_checkpoint import load_trusted_cpu
    from fvtr.models.stage_initialization import export_stage

    meta = export_stage(load_trusted_cpu(path), pointer, a.run_root, a.output)
    print(
        "Exported stage tensors:",
        len(meta["tensor_names"]),
        "tensor elements (including buffers):",
        meta["tensor_elements"],
        flush=True,
    )


if __name__ == "__main__":
    main()
