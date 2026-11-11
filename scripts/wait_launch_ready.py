"""Finish all node-local preparation before starting the distributed rendezvous."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage, join
from fvtr.training.campaign import exchange_gate
from fvtr.training.longrun import source_fingerprint


def wait_ready(storage, root, node, nodes, world, local, timeout):
    # root includes allocation host, attempt, run and phase. Reject reusing one node's
    # receipt; otherwise a stale successful peer could authorize a new launch.
    uri = join(root, "step0", f"node{node}.json")
    if storage.object_size(uri) is not None:
        raise ValueError("Launch attempt already exists; set a fresh PAPER_ATTEMPT_ID")
    source = source_fingerprint()
    identity = {
        "world": world,
        "step": 0,
        "checkpoint": {"source": source},
        "contract_sha256": hashlib.sha256(
            json.dumps(source, sort_keys=True).encode()
        ).hexdigest(),
    }
    exchange_gate(storage, root, identity, node, nodes, local, timeout)
    atomic_json(local, dict(status="ready", **identity, unix_time=time.time()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--nodes", type=int, required=True)
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--timeout", type=float, default=7200)
    p.add_argument("--backend", default="auto")
    a = p.parse_args()
    wait_ready(
        Storage(a.backend), a.root, a.node_rank, a.nodes, a.world, a.local, a.timeout
    )
