"""Require a completed soak gate before manually continuing a long run."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.storage import Storage, join


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--run-root", required=True)
    p.add_argument("--nodes", required=True, type=int)
    p.add_argument("--world", required=True, type=int)
    a = p.parse_args()
    storage = Storage()
    pointer = json.loads(storage.read_control(join(a.run_root, "latest.json")))
    previous = None
    for node in range(a.nodes):
        gate = json.loads(
            storage.read_control(join(a.root, "step1000", f"node{node}.json"))
        )
        if (
            gate["nodes"] != a.nodes
            or gate["world"] != a.world
            or gate["step"] != 1000
            or gate["node_rank"] != node
            or gate["contract_sha256"] != pointer["contract_sha256"]
            or pointer["step"] < 1000
        ):
            raise ValueError("No matching completed soak gate; do not bypass the pilot")
        identity = {k: v for k, v in gate.items() if k != "node_rank"}
        if previous is not None and identity != previous:
            raise ValueError("Node soak gates disagree on the promoted checkpoint")
        previous = identity
    print(
        "Existing soak gate verified; resuming the exact longrun contract", flush=True
    )


if __name__ == "__main__":
    main()
