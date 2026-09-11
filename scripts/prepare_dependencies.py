"""Stage only pinned dependency files, with local reuse and primary/mirror reads."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json, sha256, stage_checked
from fvtr.io.storage import Storage, join


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", action="append", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--backend", default="auto")
    a = p.parse_args()
    storage = Storage(a.backend)
    dest = Path(a.local)
    dest.mkdir(parents=True, exist_ok=True)
    stage_checked(
        storage, dest / "bundle.json", [join(r, "bundle.json") for r in a.root]
    )
    bundle = json.loads((dest / "bundle.json").read_text(encoding="utf-8"))
    if bundle["schema"] != "fvtr-dependencies-v1":
        raise ValueError("Wrong dependency bundle")
    required = (
        "checkpoints/fastvithd_apple.safetensors",
        "checkpoints/vggt_omega_1b_416_reproduce.pt",
        "manifests/dl3dv_pilot32.json",
    )
    names = [item["path"] for item in bundle["files"]]
    if len(names) != len(set(names)) or not set(required).issubset(names):
        raise ValueError("Every required dependency must have one checksum entry")
    receipt = []
    for item in bundle["files"]:
        name = item["path"]
        if Path(name).is_absolute() or ".." in name.split("/"):
            raise ValueError("Invalid dependency path")
        target = dest / name
        if target.is_file() and sha256(target) == item["sha256"]:
            receipt.append(dict(path=name, source="verified_local"))
            continue
        source = stage_checked(
            storage, target, [join(r, name) for r in a.root], item["sha256"]
        )
        receipt.append(dict(path=name, source=source))
    if not all((dest / name).is_file() for name in required):
        raise FileNotFoundError("Incomplete baseline dependencies")
    atomic_json(dest / "staging_receipt.json", dict(status="verified", files=receipt))
    print("All dependencies staged and SHA256 verified", flush=True)


if __name__ == "__main__":
    main()
