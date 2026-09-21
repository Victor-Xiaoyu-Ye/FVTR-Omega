"""Build or upload an immutable experiment bundle; never overwrite different objects."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.dependencies import read_bundle, verify_local
from fvtr.io.storage import Storage, join
from fvtr.io.experiment import input_files, read_recipe


FILES = (
    "manifests/dl3dv_full.json",
    "manifests/dl3dv_eval_windows.json",
    "initialization/adapter.safetensors",
    "initialization/adapter.json",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", required=True)
    p.add_argument("--name", default="dl3dv_full_adapter_v5")
    p.add_argument(
        "--destination",
        help="When provided, upload listed artifacts then bundle.json, with full readback hashes",
    )
    p.add_argument("--backend", default="auto")
    p.add_argument("--recipe", help="Explicit v2 input recipe for scene-stage bundles")
    a = p.parse_args()
    root = Path(a.local)
    files = input_files(read_recipe(a.recipe)[0]) if a.recipe else FILES
    if not a.destination:
        bundle = dict(
            schema="fvtr-experiment-v1",
            name=a.name,
            files=[
                dict(
                    path=name,
                    sha256=sha256(root / name),
                    bytes=(root / name).stat().st_size,
                )
                for name in files
            ],
        )
        path = root / "bundle.json"
        if path.exists() and json.loads(path.read_text()) != bundle:
            raise FileExistsError(
                "Existing experiment bundle differs; use a new version"
            )
        atomic_json(path, bundle)
        print("Bundle SHA256:", sha256(path))
        return
    bundle = read_bundle(root / "bundle.json", files, "fvtr-experiment-v1")
    verify_local(root, bundle)
    storage = Storage(a.backend)
    entries = bundle["files"] + [
        dict(path="bundle.json", sha256=sha256(root / "bundle.json"))
    ]
    existing = {
        r["uri"]
        for r in storage.list(a.destination, delimiter="")
        if not r["directory"]
    }
    receipts = []
    for item in entries:
        source = root / item["path"]
        uri = join(a.destination, item["path"])
        if uri not in existing:
            storage.copy(str(source), uri)
        payload = storage.read_bytes(uri)
        if hashlib.sha256(payload).hexdigest() != item["sha256"]:
            raise ValueError(f"Remote object differs: {uri}; no overwrite attempted")
        receipts.append(
            dict(path=item["path"], bytes=len(payload), sha256=item["sha256"])
        )
        print("Verified", item["path"], len(payload), flush=True)
    atomic_json(
        root / "publication_receipt.json",
        dict(status="verified", destination=a.destination, files=receipts),
    )


if __name__ == "__main__":
    main()
