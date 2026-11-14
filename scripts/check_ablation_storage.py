"""Fail before weights/models if either training output is not shared by all nodes."""

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage, join
from fvtr.training.longrun import source_fingerprint

SCHEMA = "fvtr-ablation-output-visibility-v1"
GUIDANCE = (
    "Training promotion requires both outputs to be shared across all nodes. "
    "Set FVTR_SHARED_OUTPUT_ROOT to the platform's shared OBS output URI, "
    "then restart with a fresh ABLATION_ATTEMPT_ID."
)


def publish_node(storage, roots, attempt, node, nodes, directory, source):
    if nodes != 8 or type(node) is not int or not 0 <= node < nodes:
        raise ValueError("Ablation output visibility requires node0..7")
    if len(roots) != 2 or len(set(roots)) != 2:
        raise ValueError("Require independent platform and owner outputs")
    identity = dict(schema=SCHEMA, attempt=attempt, nodes=nodes, roots=list(roots), source=source)
    payload = dict(identity, node=node)
    directory = Path(directory)
    local = directory / f"node{node}.json"
    relative = f"launcher/output-visibility/{attempt}/node{node}.json"
    for root in roots:
        if storage.object_size(join(root, relative)) is not None:
            raise ValueError("Output preflight attempt already exists; set fresh ABLATION_ATTEMPT_ID")
    atomic_json(local, payload)
    expected = hashlib.sha256(local.read_bytes()).hexdigest()
    for root in roots:
        uri = join(root, relative)
        # ModelArts output mounts can accept writes but reject rename/replace.
        # Build atomically in the local cache, then use the normal publication
        # path for both mounted outputs and OBS, followed by byte verification.
        storage.copy(str(local), uri)
        if hashlib.sha256(storage.read_control(uri)).hexdigest() != expected:
            raise IOError(f"Output visibility marker readback differs: {uri}")
    return identity


def wait_all(storage, identity, directory, timeout=180, *, poll=2):
    if not math.isfinite(timeout) or timeout <= 0 or poll <= 0:
        raise ValueError("Visibility timeout and poll must be positive and finite")
    deadline, progress = time.monotonic() + timeout, 0.0
    pending = {(root, node) for root in identity["roots"] for node in range(identity["nodes"])}
    accepted = {}
    while pending:
        for root, node in sorted(pending):
            uri = join(root, f"launcher/output-visibility/{identity['attempt']}/node{node}.json")
            if storage.object_size(uri) in (None, 0):
                continue
            raw = storage.read_control(uri)
            try:
                marker = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                # A direct-copy mount may expose a peer's unfinished write.
                # Only complete, matching receipts can authorize the launch;
                # persistently incomplete files remain pending until timeout.
                continue
            if marker != dict(identity, node=node):
                raise ValueError(f"Output/source identity differs at node{node}: {uri}. {GUIDANCE}")
            accepted[(root, node)] = hashlib.sha256(raw).hexdigest()
            pending.remove((root, node))
        if not pending:
            for node in range(identity["nodes"]):
                if len({accepted[(root, node)] for root in identity["roots"]}) != 1:
                    raise ValueError(f"Node{node} output visibility copies differ")
            result = dict(identity, status="passed", markers_verified=len(accepted))
            atomic_json(Path(directory) / "visibility.json", result)
            print("Both training output roots are visible on all eight nodes", flush=True)
            return result
        now = time.monotonic()
        if now >= deadline:
            missing = [dict(root=root, node=node) for root, node in sorted(pending)]
            raise TimeoutError(f"Output visibility preflight failed; missing={missing}. {GUIDANCE}")
        if now >= progress:
            print(json.dumps(dict(event="output_visibility_wait", missing=[dict(root=r, node=n) for r, n in sorted(pending)])), flush=True)
            progress = now + 15
        time.sleep(min(poll, deadline - now))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", action="append", required=True)
    p.add_argument("--attempt", required=True)
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--nodes", type=int, default=8)
    p.add_argument("--directory", required=True)
    p.add_argument("--timeout", type=float, default=180)
    a = p.parse_args()
    storage = Storage()
    try:
        ident = publish_node(storage, a.root, a.attempt, a.node_rank, a.nodes, a.directory, source_fingerprint())
        wait_all(storage, ident, a.directory, a.timeout)
    except Exception as exc:
        atomic_json(Path(a.directory) / "visibility.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
