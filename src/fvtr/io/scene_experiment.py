"""Distributed v8 preparation reuses the catalog and verifies new multiview windows."""

import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .artifacts import atomic_json, sha256, stage_checked
from .experiment import (
    cached_snapshot,
    fingerprint,
    input_files,
    publish_snapshot,
    resolve_ready,
    stage_snapshot,
)
from .preparation import PreparationExchange
from .storage import Storage, join


def ensure_scene_inputs(
    local,
    roots,
    recipe,
    deps,
    node_rank,
    build=False,
    backend="auto",
    workers=8,
    timeout=21600,
    interval=10,
    status_root=None,
    nodes=1,
):
    if not status_root or not recipe.get("reuse_snapshot"):
        raise ValueError(
            "Scene preparation requires a shared job status root and pinned catalog"
        )
    if recipe["multiview_evaluation"]["views"] != 8:
        raise ValueError("This builder verifies eight-view evaluation windows")
    local = Path(local)
    work = local.with_name(local.name + ".building")
    work.mkdir(parents=True, exist_ok=True)
    tag = work / "recipe.json"
    if tag.exists() and json.loads(tag.read_text(encoding="utf-8")) != recipe:
        raise ValueError("Build directory belongs to another scene recipe")
    atomic_json(tag, recipe)
    storage = Storage(backend)
    # Completed inputs bypass old job-plan markers on resume. Rank 0 repairs
    # both destinations before joining DDP; no optimizer step can precede it.
    ready = cached_snapshot(local, recipe) or resolve_ready(
        storage, roots, fingerprint(recipe)
    )
    if ready is not None:
        stage_snapshot(local, roots, ready, recipe, backend)
        if node_rank == 0:
            publish_snapshot(local, roots, recipe, storage)
        print("Scene experiment inputs reused:", ready["bundle_sha256"], flush=True)
        return ready
    exchange = PreparationExchange(
        storage, status_root, work / "exchange", recipe, nodes, timeout, interval
    )
    if node_rank == 0:
        ready = cached_snapshot(local, recipe) or resolve_ready(
            storage, roots, fingerprint(recipe)
        )
        if ready:
            stage_snapshot(local, roots, ready, recipe, backend)
            publish_snapshot(local, roots, recipe, storage)
            exchange.publish("plan", dict(mode="reuse", ready=ready))
        elif build:
            exchange.publish("plan", dict(mode="build"))
        else:
            raise FileNotFoundError("Scene inputs are not prepared")
    plan = exchange.wait("plan")["payload"]
    if plan["mode"] == "reuse":
        stage_snapshot(local, roots, plan["ready"], recipe, backend)
        return plan["ready"]
    if plan["mode"] != "build" or not build:
        raise ValueError("Scene preparation mode differs")
    reuse = recipe["reuse_snapshot"]
    files = input_files(recipe)
    for name, key in ((files[0], "manifest_sha256"), (files[1], "window_sha256")):
        path = work / name
        if not path.exists() or sha256(path) != reuse[key]:
            stage_checked(
                storage, path, [join(root, name) for root in reuse["roots"]], reuse[key]
            )
    from fvtr.data.scene_windows import verify_scene_windows, merge_scene_windows

    manifest = work / files[0]
    shard = work / "shards" / f"{nodes}-nodes" / f"node{node_rank}.json"
    verify_scene_windows(
        manifest,
        recipe["multiview_evaluation"],
        node_rank,
        nodes,
        shard,
        work / "scene-cache",
        backend,
        workers,
    )
    exchange.publish(f"multiview-node{node_rank}", files={"windows.json": shard})
    if node_rank == 0:
        reports = [
            json.loads(
                exchange.fetch(f"multiview-node{i}", work / "received" / f"node{i}")[
                    "windows.json"
                ].read_text(encoding="utf-8")
            )
            for i in range(nodes)
        ]
        protocol = merge_scene_windows(
            json.loads(manifest.read_text(encoding="utf-8")),
            sha256(manifest),
            recipe["multiview_evaluation"],
            reports,
        )
        atomic_json(work / files[4], protocol)
        project = Path(__file__).resolve().parents[3]

        def run(script, *args):
            subprocess.run(
                [sys.executable, str(project / "scripts" / script), *map(str, args)],
                check=True,
                cwd=project,
            )

        initialization = work / "initialization"
        metadata = initialization / "stage.json"
        weights = initialization / "stage.safetensors"
        old = (
            json.loads(metadata.read_text(encoding="utf-8"))
            if metadata.exists()
            else {}
        )
        if (
            not weights.exists()
            or old.get("sha256") != sha256(weights)
            or old.get("source_pointer", {}).get("sha256")
            != recipe["source_checkpoint_sha256"]
        ):
            temporary = work / ("stage-export-" + uuid.uuid4().hex)
            run(
                "export_stage.py",
                "--run-root",
                recipe["source_run"],
                "--pointer",
                "best",
                "--expected-sha256",
                recipe["source_checkpoint_sha256"],
                "--cache",
                work / "checkpoint-cache",
                "--output",
                temporary,
                "--backend",
                backend,
            )
            initialization.mkdir(exist_ok=True)
            for name in ("stage.safetensors", "stage.json"):
                os.replace(temporary / name, initialization / name)
            temporary.rmdir()
        run(
            "package_experiment.py",
            "--local",
            work,
            "--name",
            recipe["name"],
            "--recipe",
            tag,
        )
        ready = publish_snapshot(work, roots, recipe, storage)
        exchange.publish("release", dict(ready=ready))
    ready = exchange.wait("release")["payload"]["ready"]
    stage_snapshot(local, roots, ready, recipe, backend)
    print("Scene experiment inputs verified:", ready["bundle_sha256"], flush=True)
    return ready
