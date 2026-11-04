"""Reuse a published ScanNet++ snapshot; never launch a dataset audit."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.diagnostics.recovery_probe import MANIFEST_SHA, WINDOW_SHA
from fvtr.io.artifacts import sha256
from fvtr.io.dependencies import prepare_dependencies, read_bundle, verify_local
from fvtr.io.experiment import fingerprint, resolve_ready
from fvtr.io.scannet_experiment import FILES, make_recipe, validate_payload
from fvtr.io.storage import Storage, join


def prepare(local, roots, backend="auto"):
    local = Path(local)
    try:
        bundle = read_bundle(local / "bundle.json", FILES, "fvtr-experiment-v1")
        verify_local(local, bundle)
    except (OSError, ValueError):
        ready = resolve_ready(Storage(backend), roots, fingerprint(make_recipe()))
        if ready is None:
            raise FileNotFoundError(
                "No published ScanNet++ snapshot; diagnostic refuses to rebuild/audit data"
            )
        prepare_dependencies(
            local,
            [join(root, ready["snapshot"]) for root in roots],
            backend,
            required=FILES,
            schema="fvtr-experiment-v1",
            bundle_sha256=ready["bundle_sha256"],
        )
    if (
        sha256(local / FILES[0]) != MANIFEST_SHA
        or sha256(local / FILES[1]) != WINDOW_SHA
    ):
        raise ValueError("Diagnostic input snapshot differs from v13")
    validate_payload(local, make_recipe())
    print(
        json.dumps(
            {"status": "verified", "action": "reuse_only", "window_sha256": WINDOW_SHA}
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True)
    parser.add_argument("--root", required=True, action="append")
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    prepare(args.local, args.root, args.backend)
