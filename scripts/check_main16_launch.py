"""Bounded CPU-only node agreement before preparation and before torchrun.

The caller gives every phase a fresh shared root. Receipts are immutable: reruns
must use a fresh launch attempt, while the expensive input caches remain reusable.
The outer CPU-job wrapper also bounds a blocked storage operation.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json, sha256, validate_checkpoint_pointer
from fvtr.io.storage import Storage, join
from fvtr.training.longrun import source_fingerprint

SCHEMA = "fvtr-main16-launch-v1"


def _pinned_file(path, expected, label):
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"Missing SHA256 pin for {label}")
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Local {label} differs from its SHA256 pin")
    return actual


def config_identity(path):
    """Keep all options except known local locators, replacing data paths by SHA.

    This is node agreement, not a replacement for checkpoint loading or snapshot
    verification. Large checkpoint payloads are verified by the existing stages;
    here only their small, validated initialization receipt is read.
    """
    text = os.path.expandvars(Path(path).read_text(encoding="utf-8"))
    if "${" in text:
        raise ValueError("Unresolved launch configuration variable")
    cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        raise TypeError("Launch configuration must be a mapping")
    identity = copy.deepcopy(cfg)
    identity["model"] = {
        key: value
        for key, value in cfg["model"].items()
        if not key.endswith("_checkpoint")
    }
    expected = cfg["evaluation"].get("expected_data", {})
    identity["data"]["manifest"] = _pinned_file(
        cfg["data"]["manifest"], expected.get("manifest_sha256"), "training manifest"
    )
    evaluation = identity["evaluation"]
    evaluation["windows"] = _pinned_file(
        cfg["evaluation"]["windows"],
        expected.get("window_sha256"),
        "evaluation windows",
    )
    extras = evaluation.get("additional", [])
    windows = expected.get("additional_window_sha256", [])
    manifests = expected.get("additional_manifest_sha256")
    if len(windows) != len(extras) or (
        manifests is not None and len(manifests) != len(extras)
    ):
        raise ValueError("Additional evaluation SHA256 pins are incomplete")
    for index, extra in enumerate(extras):
        extra["windows"] = _pinned_file(
            extra["windows"], windows[index], f"{extra['name']} windows"
        )
        override = extra.get("data_override", {})
        if "manifest" in override:
            if manifests is None:
                raise ValueError("Additional evaluation manifest has no SHA256 pin")
            override["manifest"] = _pinned_file(
                override["manifest"], manifests[index], f"{extra['name']} manifest"
            )
    initialization = identity.get("initialization", {})
    receipt_path = initialization.pop("full_model_receipt", None)
    if receipt_path:
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
        if receipt.get("schema") != "fvtr-inference-source-v1":
            raise ValueError("Unsupported full model initialization receipt")
        pointer = receipt.get("pointer", {})
        contract = pointer.get("contract_sha256")
        if (
            not isinstance(contract, str)
            or len(contract) != 64
            or any(c not in "0123456789abcdef" for c in contract)
        ):
            raise ValueError("Initialization receipt has no valid contract SHA256")
        if not isinstance(receipt.get("path"), str) or not receipt["path"]:
            raise ValueError("Initialization receipt has no local checkpoint path")
        pointer = validate_checkpoint_pointer(pointer, pointer.get("contract_sha256"))
        if not initialization.get("expected_source_sha256"):
            raise ValueError(
                "Full model initialization requires expected_source_sha256"
            )
        for field in ("sha256", "step", "contract_sha256"):
            pin = "expected_source_" + field
            if pin in initialization and initialization[pin] != pointer[field]:
                raise ValueError(f"Initialization receipt differs from pinned {field}")
        initialization["source_pointer"] = {
            key: pointer[key]
            for key in ("schema", "step", "bytes", "sha256", "path", "contract_sha256")
        }
    for key in ("output_dir", "destinations"):
        identity.get("runtime", {}).pop(key, None)
    # Resume, topology, every scientific option and unknown fields stay strict.
    return identity


def wait_ready(
    storage, root, node, nodes, local, timeout=900, config=None, *, poll_seconds=2
):
    if type(nodes) is not int or type(node) is not int or not 0 <= node < nodes:
        raise ValueError("Invalid launch node topology")
    if not math.isfinite(timeout) or timeout <= 0 or poll_seconds <= 0:
        raise ValueError("Launch timeout and polling interval must be positive")
    deadline = time.monotonic() + timeout
    uri = join(root, f"node{node}.json")
    if storage.object_size(uri) is not None:
        raise ValueError(
            "Launch attempt already exists; use a fresh attempt/phase root"
        )
    identity = {
        "schema": SCHEMA,
        "nodes": nodes,
        "source": source_fingerprint(),
        "config": config_identity(config) if config else None,
    }
    receipt = dict(identity, node=node, unix_time=time.time())
    local = Path(local)
    marker = local.with_name(local.stem + "-receipt.json")
    atomic_json(marker, receipt)
    if uri.startswith("obs://"):
        storage.copy(str(marker), uri)
    else:
        atomic_json(uri, receipt)
    if json.loads(storage.read_control(uri)) != receipt:
        raise OSError(f"Launch receipt readback differs: {uri}")
    pending, accepted, next_progress = set(range(nodes)), {}, 0.0
    while pending:
        for peer in sorted(pending):
            peer_uri = join(root, f"node{peer}.json")
            if storage.object_size(peer_uri) is None:
                continue
            row = json.loads(storage.read_control(peer_uri))
            if row.get("node") != peer:
                raise ValueError(f"Launch receipt node identity differs: {peer_uri}")
            differences = [key for key in identity if row.get(key) != identity[key]]
            if differences:
                raise ValueError(
                    f"Main16 launch differs at node {peer}: {differences}; receipt={peer_uri}"
                )
            accepted[peer] = row
            pending.remove(peer)
        now = time.monotonic()
        if pending and now >= next_progress:
            print(
                json.dumps(
                    {
                        "event": "main16_launch_wait",
                        "node": node,
                        "root": root,
                        "pending_nodes": sorted(pending),
                    }
                ),
                flush=True,
            )
            next_progress = now + 15
        if pending and now >= deadline:
            raise TimeoutError(
                f"Main16 launch timed out; pending nodes={sorted(pending)}"
            )
        if pending:
            time.sleep(min(poll_seconds, max(0, deadline - now)))
    result = dict(
        identity,
        status="ready",
        node=node,
        peer_nodes=sorted(accepted),
        unix_time=time.time(),
    )
    atomic_json(local, result)
    print(
        json.dumps(
            {"event": "main16_launch_ready", "node": node, "nodes": nodes, "root": root}
        ),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--node-rank", required=True, type=int)
    parser.add_argument("--nodes", required=True, type=int)
    parser.add_argument("--local", required=True)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--config")
    parser.add_argument(
        "--backend", choices=("auto", "mox", "obs", "local"), default="auto"
    )
    args = parser.parse_args()
    wait_ready(
        Storage(args.backend),
        args.root,
        args.node_rank,
        args.nodes,
        args.local,
        args.timeout,
        args.config,
    )


if __name__ == "__main__":
    main()
