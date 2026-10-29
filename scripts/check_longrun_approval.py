"""Require a completed pilot or soak gate before continuing its exact run."""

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
    p.add_argument("--step", type=int, choices=(64, 1000), default=1000)
    a = p.parse_args()
    storage = Storage()
    pointer = json.loads(storage.read_control(join(a.run_root, "latest.json")))
    previous = None
    for node in range(a.nodes):
        gate = json.loads(
            storage.read_control(join(a.root, f"step{a.step}", f"node{node}.json"))
        )
        if (
            gate["nodes"] != a.nodes
            or gate["world"] != a.world
            or gate["step"] != a.step
            or gate["node_rank"] != node
            or gate["contract_sha256"] != pointer["contract_sha256"]
            or pointer["step"] < a.step
            or (pointer["step"] == a.step and gate["checkpoint"] != pointer)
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
