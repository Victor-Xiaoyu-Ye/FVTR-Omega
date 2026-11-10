"""Fail before dependency work if node-count overrides disagree with the platform."""

import argparse
import json
import os


def validate(nodes, rank, processes, master, environ=None, scene_parallel_size=1):
    env = os.environ if environ is None else environ
    if nodes < 1 or processes < 1 or not 0 <= rank < nodes:
        raise ValueError("Require NNODES>=1, NPROC_PER_NODE>=1 and 0<=NODE_RANK<NNODES")
    if scene_parallel_size not in (1, 2, 4, 8) or processes % scene_parallel_size:
        raise ValueError("Scene parallel groups must fit wholly inside each node")
    for key, actual in (("VC_WORKER_NUM", nodes), ("VC_TASK_INDEX", rank)):
        if env.get(key) and int(env[key]) != actual:
            raise ValueError(
                f"Launch topology disagrees with {key}={env[key]}; change the platform allocation and launcher together"
            )
    hosts = [h.strip() for h in env.get("VC_WORKER_HOSTS", "").split(",") if h.strip()]
    if hosts and (len(hosts) != nodes or len(set(hosts)) != nodes):
        raise ValueError("VC_WORKER_HOSTS must contain one distinct host per node")
    if nodes > 1 and master in ("", "localhost", "127.0.0.1", "::1"):
        raise ValueError("Multi-node training requires a reachable node-0 MASTER_ADDR")
    return dict(
        nodes=nodes,
        node_rank=rank,
        processes_per_node=processes,
        world_size=nodes * processes,
        master_addr=master,
        scene_parallel_size=scene_parallel_size,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nodes", type=int, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--processes", type=int, required=True)
    p.add_argument("--master", required=True)
    p.add_argument("--scene-parallel-size", type=int, default=1)
    a = p.parse_args()
    print(
        "Launch topology:",
        json.dumps(validate(a.nodes, a.rank, a.processes, a.master, scene_parallel_size=a.scene_parallel_size)),
        flush=True,
    )


if __name__ == "__main__":
    main()
