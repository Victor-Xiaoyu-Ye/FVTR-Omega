"""CPU-only DTU staging, validation, publication and metric computation."""

import argparse
import json
import sys
import traceback
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from fvtr.dtu_eval.audit import Assets, shard
from fvtr.dtu_eval.protocol import SCENES, protocol
from fvtr.dtu_eval.reports import publish, publish_file, read_pair, wait_nodes
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import Storage, join
from fvtr.paper_eval.study import BASE_HASHES, CHECKPOINT_SHA, SOURCE_RUN, digest


def emit(a, relative, value):
    publish(Storage(a.backend), a.local, a.root, relative, value)


def history(a, relative):
    """Read owner evidence, validate at caller, then republish to this allocation.

    A new ModelArts output root need not contain a previous allocation's copy.
    Historical two-copy verification is not claimed by this read.
    """
    return read_pair(Storage(a.backend), a.root, relative)


def audit(a):
    storage = Storage(a.backend)
    for scene in SCENES[a.node_rank :: a.nodes]:
        path = Path(a.cache) / f"audits_{a.views}v" / f"{scene}.json"
        previous = (
            history(a, f"evidence/audit_{a.views}v/{scene}.json") if a.resume else None
        )
        if previous:
            if previous.get("source") != a.source:
                raise ValueError("Historical DTU source root differs")
            atomic_json(path, previous)
    saved = set()

    def progress(report):
        for row in report["rows"]:
            if row["status"] == "complete" and row["scene"] not in saved:
                emit(a, f"evidence/audit_{a.views}v/{row['scene']}.json", row)
                saved.add(row["scene"])
        phase = "audit_progress" if report["status"] == "running" else "audit"
        emit(a, f"attempts/{a.attempt}/{phase}/node{a.node_rank}.json", report)

    result = shard(
        storage,
        a.cache,
        a.source,
        a.node_rank,
        a.nodes,
        progress,
        a.mask_root,
        a.obs_root,
        a.views,
    )
    if result["status"] != "complete":
        raise ValueError(
            "DTU audit incomplete; all 22 scans are required, no exclusions"
        )


def manifest(a):
    reports = wait_nodes(
        Storage(a.backend), a.root, a.attempt, "audit", a.nodes, a.timeout
    )
    rows = [row for report in reports.values() for row in report["rows"]]
    if sorted(r["scene"] for r in rows) != sorted(SCENES):
        raise ValueError("DTU requires exact 22-scan coverage")
    rows.sort(key=lambda r: SCENES.index(r["scene"]))
    for record in rows:
        if record["status"] != "complete" or record["protocol_sha256"] != digest(
            protocol(a.views)
        ):
            raise ValueError("Invalid DTU source audit receipt")
    value = {
        "status": "complete",
        "rows": rows,
        "sha256": digest(rows),
        "protocol": protocol(a.views),
    }
    atomic_json(Path(a.local) / "manifest.json", value)


def weights(a):
    from prepare_da3 import stage

    from fvtr.io.dependencies import prepare_dependencies
    from fvtr.io.inference_checkpoint import prepare_inference_checkpoint

    prepare_dependencies(
        a.deps, [join(a.owner, "fvtr_omega/dependencies/v1")], a.backend
    )
    for key, filename in (
        ("encoder_sha256", "fastvithd_apple.safetensors"),
        ("omega_sha256", "vggt_omega_1b_416_reproduce.pt"),
    ):
        if sha256(Path(a.deps) / "checkpoints" / filename) != BASE_HASHES[key]:
            raise ValueError(f"Pretrained base differs: {key}")
    source = prepare_inference_checkpoint(
        Storage(a.backend),
        [join(a.owner, "fvtr_omega/runs", SOURCE_RUN)],
        "final",
        Path(a.cache) / "checkpoint-cache",
        CHECKPOINT_SHA,
    )
    atomic_json(Path(a.cache) / "source.json", source)
    stage(a.da3_bundle, weights_roots=[a.da3_root], backend=a.backend)
    from paper_matrix_suite import source_identity

    manifest_value = json.loads((Path(a.local) / "manifest.json").read_text())
    source_files = sorted((PROJECT / "src/fvtr/dtu_eval").glob("*.py")) + sorted(
        (PROJECT / "scripts").glob("*dtu*.py")
    )
    emit(
        a,
        f"attempts/{a.attempt}/weights/node{a.node_rank}.json",
        {
            "status": "complete",
            "node": a.node_rank,
            "checkpoint_sha256": CHECKPOINT_SHA,
            "base_hashes": BASE_HASHES,
            "da3_sha256": sha256(Path(a.da3_bundle) / "da3_bundle.json"),
            "manifest_sha256": manifest_value["sha256"],
            "production_sha256": source_identity(),
            "dtu_sha256": digest(
                {p.relative_to(PROJECT).as_posix(): sha256(p) for p in source_files}
            ),
        },
    )


def ready(a):
    reports = wait_nodes(
        Storage(a.backend), a.root, a.attempt, "weights", a.nodes, a.timeout
    )
    identities = [
        {k: v for k, v in report.items() if k != "node"} for report in reports.values()
    ]
    if any(value != identities[0] for value in identities):
        raise ValueError("DTU staged model identities differ across nodes")


def score(a):
    import numpy as np

    from fvtr.dtu_eval.metrics import score as score_scene

    directory = Path(a.cell)
    manifest_value = json.loads((Path(a.local) / "manifest.json").read_text())
    records = {r["scene"]: r for r in manifest_value["rows"]}
    result = {
        "status": "complete",
        "model": a.model,
        "views": a.views,
        "node": a.node_rank,
        "nodes": a.nodes,
        "identity": a.identity,
        "manifest_sha256": manifest_value["sha256"],
        "protocol": protocol(a.views),
        "rows": [],
        "environments": [],
        "replicas": [],
    }
    for replica in range(8):
        worker_dir = directory / f"replica{replica}"
        worker = json.loads((worker_dir / "result.json").read_text())
        if worker.get("identity") != a.identity or worker["status"] not in (
            "complete",
            "capacity_limit",
        ):
            raise ValueError(
                f"DTU device worker failed/identity mismatch: replica={replica}: {worker}"
            )
        result["environments"].append(worker.get("environment"))
        result["replicas"].append({"replica": replica, "status": worker["status"]})
        for row in worker["rows"]:
            if row["status"] == "capacity_limit":
                result["rows"].append(row)
                continue
            path = worker_dir / row["path"]
            if sha256(path) != row["sha256"]:
                raise ValueError("DTU prediction changed before scoring")
            previous_path = worker_dir / f"{row['scene']}.metrics.json"
            if previous_path.exists():
                previous = json.loads(previous_path.read_text())
                reusable = (
                    previous.get("prediction_sha256") == row["sha256"]
                    and previous.get("identity") == a.identity
                )
            else:
                reusable = False
            if reusable:
                metrics = previous["metrics"]
            else:
                print(
                    f"DTU CPU surface metric: {a.model}/{a.views}v {row['scene']}",
                    flush=True,
                )
                with np.load(path, allow_pickle=False) as prediction:
                    metrics = score_scene(
                        prediction,
                        records[row["scene"]],
                        Assets(Storage(a.backend), a.cache),
                        Path(a.da3_bundle) / "source/src",
                        worker_dir / f"preview_{row['scene']}",
                    )
                atomic_json(
                    previous_path,
                    {
                        "prediction_sha256": row["sha256"],
                        "identity": a.identity,
                        "metrics": metrics,
                    },
                )
            prefix = f"artifacts/{a.identity}/{row['sha256']}/node{a.node_rank}/replica{replica}/{row['scene']}"
            artifacts = {
                "prediction": publish_file(
                    Storage(a.backend), a.root, path, prefix + "/prediction.npz"
                )
            }
            preview = worker_dir / f"preview_{row['scene']}"
            for file in sorted(preview.glob("*")):
                artifacts[file.name] = publish_file(
                    Storage(a.backend), a.root, file, prefix + "/" + file.name
                )
            result["rows"].append({**row, "metrics": metrics, "artifacts": artifacts})
    expected = list(SCENES[a.node_rank :: a.nodes])
    if sorted(r["scene"] for r in result["rows"]) != sorted(expected):
        raise ValueError("DTU per-node scene coverage mismatch")
    atomic_json(directory / "result.json", result)
    relative = f"evidence/{a.model}_{a.views}v/node{a.node_rank}.json"
    emit(a, relative, result)
    emit(a, f"attempts/{a.attempt}/{a.model}_{a.views}v/node{a.node_rank}.json", result)


def restore(a):
    relative = f"evidence/{a.model}_{a.views}v/node{a.node_rank}.json"
    previous = history(a, relative)
    if (
        previous
        and previous.get("status") == "complete"
        and previous.get("identity") == a.identity
    ):
        expected = sorted(SCENES[a.node_rank :: a.nodes])
        if sorted(row["scene"] for row in previous.get("rows", [])) != expected:
            raise ValueError("Historical DTU scene coverage differs")
        if any(
            row.get("status") not in ("complete", "capacity_limit")
            for row in previous["rows"]
        ):
            raise ValueError("Historical DTU contains failed scene")
        atomic_json(Path(a.cell) / "result.json", previous)
        emit(a, relative, previous)
        emit(
            a,
            f"attempts/{a.attempt}/{a.model}_{a.views}v/node{a.node_rank}.json",
            previous,
        )


def collect(a):
    import numpy as np

    reports = wait_nodes(
        Storage(a.backend),
        a.root,
        a.attempt,
        f"{a.model}_{a.views}v",
        a.nodes,
        a.timeout,
    )
    rows = [row for report in reports.values() for row in report["rows"]]
    identities = {r["identity"] for r in reports.values()}
    if (
        len(identities) != 1
        or a.identity not in identities
        or sorted(r["scene"] for r in rows) != sorted(SCENES)
    ):
        raise ValueError("DTU collection identity/coverage mismatch")
    complete = [r for r in rows if r["status"] == "complete"]
    result = {
        "status": "complete" if len(complete) == 22 else "capacity_limited",
        "identity": a.identity,
        "protocol": protocol(a.views),
        "model": a.model,
        "scans_complete": len(complete),
        "scans_total": 22,
        "rows": rows,
        "environments": {
            str(node): report["environments"] for node, report in reports.items()
        },
        "official_49_view_leaderboard": False,
        "summary": None,
    }
    # No partial-data aggregate that would reward dropping hard/capacity-limited scans.
    if len(complete) == 22:
        keys = [
            k for k, v in complete[0]["metrics"].items() if isinstance(v, (int, float))
        ]
        result["summary"] = {
            key: float(np.mean([r["metrics"][key] for r in complete])) for key in keys
        }
        if not all(np.isfinite(v) for v in result["summary"].values()):
            raise ValueError("Nonfinite DTU summary")
    atomic_json(Path(a.local) / f"summary_{a.model}_{a.views}v.json", result)
    if a.node_rank == 0:
        emit(a, f"summary/{a.model}_{a.views}v.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=(
            "audit",
            "manifest",
            "weights",
            "ready",
            "score",
            "restore",
            "collect",
            "init",
            "fail",
            "fatal",
        ),
    )
    for name in (
        "local",
        "cache",
        "attempt",
        "source",
        "owner",
        "deps",
        "da3-bundle",
        "da3-root",
    ):
        p.add_argument("--" + name, required=True)
    p.add_argument("--root", action="append", required=True)
    for name, default in (
        ("node-rank", 0),
        ("nodes", 3),
        ("views", 16),
        ("timeout", 7200),
        ("resume", 1),
    ):
        p.add_argument("--" + name, type=int, default=default)
    for name in ("mask-root", "obs-root", "cell", "identity", "model", "error"):
        p.add_argument("--" + name)
    p.add_argument("--backend", default="auto")
    a = p.parse_args()
    phase = "audit" if a.mode == "audit" else f"{a.model}_{a.views}v"
    try:
        if a.mode == "init":
            storage = Storage(a.backend)
            relative = f"attempts/{a.attempt}/claims/node{a.node_rank}.json"
            if any(
                storage.object_size(join(root, relative)) is not None for root in a.root
            ):
                raise ValueError(
                    "DTU attempt already exists; choose a fresh DTU_ATTEMPT_ID"
                )
            emit(
                a,
                relative,
                {"status": "started", "nodes": a.nodes, "node": a.node_rank},
            )
        elif a.mode in ("fail", "fatal"):
            if a.mode == "fatal":
                phase = "fatal"
            emit(
                a,
                f"attempts/{a.attempt}/{phase}/node{a.node_rank}.json",
                {"status": "failed", "error": a.error, "node": a.node_rank},
            )
        else:
            globals()[a.mode](a)
    except Exception as exc:
        if a.mode not in ("init", "fail", "fatal", "restore", "collect", "manifest"):
            emit(
                a,
                f"attempts/{a.attempt}/{phase}/node{a.node_rank}.json",
                {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
        if a.mode in ("weights", "audit", "manifest", "ready"):
            emit(
                a,
                f"attempts/{a.attempt}/fatal/node{a.node_rank}.json",
                {
                    "status": "failed",
                    "mode": a.mode,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
        raise


if __name__ == "__main__":
    main()
