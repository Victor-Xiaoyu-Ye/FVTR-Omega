"""Read pinned published snapshots only: no source audit, label generation or upload."""

from pathlib import Path

from fvtr.experiments.paper_v18 import INPUTS

from .artifacts import atomic_json, sha256
from .dependencies import prepare_dependencies
from .storage import join


def stage_inputs(kind, cache, owner, output, backend="auto"):
    spec = INPUTS[kind]
    roots = [
        join(owner, "fvtr_omega/dependencies/experiments", spec["experiment"]),
        join(output, "fvtr_omega/inputs", spec["experiment"]),
    ]
    local = Path(cache) / kind
    receipt = prepare_dependencies(
        local,
        [join(root, "snapshots", spec["bundle"]) for root in roots],
        backend,
        required=tuple(spec["files"]),
        schema="fvtr-experiment-v1",
        bundle_sha256=spec["bundle"],
    )
    hashes = {}
    for name, expected in spec["files"].items():
        actual = sha256(local / name)
        if expected is not None and actual != expected:
            raise ValueError(
                f"Paper input differs from reviewed protocol: {kind}/{name}"
            )
        hashes[name] = actual
    receipt.update(kind=kind, files_sha256=hashes, source_audit_rerun=False)
    atomic_json(local / "paper_receipt.json", receipt)
    return receipt
