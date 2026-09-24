"""Plan or repair WAI payloads on disjoint node shards; never start training."""

import argparse
import json
import os
import sys
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fvtr.io.artifacts import Publisher, atomic_json
from fvtr.io.storage import Storage, join, obs_parts
from fvtr.io.wai_repair import fingerprint, read_index, repair_scene, safe_relative
from fvtr.io.wai_repair_sync import RepairExchange


def select_shard(names, nodes, rank):
    if nodes < 1 or not 0 <= rank < nodes:
        raise ValueError("Require nodes>=1 and 0<=node_rank<nodes")
    return names[rank::nodes]


def validate_recipe(recipe):
    if recipe.get("schema") != "fvtr-wai-repair-v1":
        raise ValueError("Unsupported repair recipe")
    roots = []
    for key in ("source", "target"):
        root = recipe[key]
        if root.startswith("obs://"):
            obs_parts(root)
            root = root.rstrip("/")
        else:
            root = Path(root).resolve().as_posix()
        roots.append(root)
    if any(a == b or a.startswith(b + "/") for a, b in (roots, roots[::-1])):
        raise ValueError("Source and destination roots must be disjoint")
    if len(recipe["sequence_sha256"]) != 64 or any(
        c not in "0123456789abcdef" for c in recipe["sequence_sha256"]
    ):
        raise ValueError("Pin the target sequence index SHA256")
    return roots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--report-root", action="append", required=True)
    p.add_argument("--backend", choices=("auto", "obs", "mox", "local"), default="auto")
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--node-rank", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--job-id", help="Shared unique ID; never reuse across job attempts")
    p.add_argument("--exchange-root", help="Shared OBS directory for node completion")
    p.add_argument("--wait-seconds", type=int, default=86400)
    p.add_argument(
        "--scene", action="append", help="Explicit bounded smoke-check scenes"
    )
    p.add_argument("--apply", action="store_true", help="Copy missing/empty payloads")
    p.add_argument(
        "--verify-existing", action="store_true", help="SHA256-check existing files too"
    )
    a = p.parse_args()
    if a.workers < 1 or a.workers > 32:
        p.error("workers must be 1..32")
    if a.wait_seconds < 1 or a.nodes < 1 or not 0 <= a.node_rank < a.nodes:
        p.error("Require positive timeout/nodes and a valid node rank")
    if a.nodes > 1 and not (a.job_id and a.exchange_root):
        p.error("Multi-node repair requires a unique shared job ID and exchange root")
    if a.job_id:
        safe_relative(a.job_id, single=True)
    for key, actual in (("VC_WORKER_NUM", a.nodes), ("VC_TASK_INDEX", a.node_rank)):
        if os.environ.get(key) and int(os.environ[key]) != actual:
            p.error(f"Topology disagrees with {key}")
    recipe = json.loads(Path(a.recipe).read_text(encoding="utf-8"))
    source, target = validate_recipe(recipe)
    storage = Storage(a.backend, serialize_mox=True)
    names = read_index(storage, target, recipe["sequence_sha256"])
    if a.scene:
        if len(set(a.scene)) != len(a.scene) or not set(a.scene) <= set(names):
            p.error("Smoke-check scene must be unique and in the pinned index")
        names = sorted(a.scene)
    assigned = select_shard(names, a.nodes, a.node_rank)
    contract = dict(
        recipe=recipe,
        nodes=a.nodes,
        node_rank=a.node_rank,
        scene_scope=names if a.scene else "pinned_index",
        apply=a.apply,
        verify_existing=a.verify_existing,
        job_id=a.job_id,
    )
    # A new topology/mode gets a separate receipt namespace; data are rechecked.
    suffix = f"{fingerprint(contract)[:16]}/node{a.node_rank}"
    local = Path(a.local) / suffix
    roots = [join(root, suffix) for root in dict.fromkeys(a.report_root)]
    if len(roots) != 2:
        p.error("Exactly two distinct report destinations are required")
    publisher = Publisher(local, roots, storage=storage)
    exchange = None
    if a.nodes > 1:
        shared = {key: value for key, value in contract.items() if key != "node_rank"}
        exchange = RepairExchange(
            storage,
            join(a.exchange_root, a.job_id),
            local.parent / f"exchange-node{a.node_rank}",
            shared,
            a.nodes,
            timeout=a.wait_seconds,
        )
        exchange.start(a.node_rank)
    atomic_json(
        local / "run.json",
        dict(contract=contract, assigned_scenes=assigned, attempt_id=uuid.uuid4().hex),
    )
    # Do not publish an old successful summary when restarting the same shard.
    atomic_json(
        local / "summary.json",
        dict(assigned=len(assigned), processed=0, statuses={}, complete=False),
    )
    reports = []
    try:
        publisher.publish()
        publisher.start()
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = [
                pool.submit(
                    repair_scene,
                    storage,
                    source,
                    target,
                    scene,
                    local / "scenes",
                    apply=a.apply,
                    verify_existing=a.verify_existing,
                )
                for scene in assigned
            ]
            for future in as_completed(futures):
                report = future.result()
                reports.append(report)
                print(json.dumps(report), flush=True)
                atomic_json(
                    local / "summary.json",
                    dict(
                        assigned=len(assigned),
                        processed=len(reports),
                        statuses=dict(Counter(r["status"] for r in reports)),
                        complete=False,
                    ),
                )
        failed = [r for r in reports if r["status"] == "failed"]
        atomic_json(
            local / "summary.json",
            dict(
                assigned=len(assigned),
                processed=len(reports),
                statuses=dict(Counter(r["status"] for r in reports)),
                complete=not failed,
                failures=failed,
                apply=a.apply,
                scope="this node only; not a training manifest",
            ),
        )
        if exchange:
            result = exchange.complete(a.node_rank, publisher, names, contract)
            failed = failed or not result["complete"]
    except Exception as error:
        if exchange:
            try:
                exchange.status(a.node_rank, "failed", str(error))
            except Exception as publication_error:
                print(
                    f"Could not publish node failure: {publication_error}", flush=True
                )
        raise
    finally:
        publisher.close()
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
