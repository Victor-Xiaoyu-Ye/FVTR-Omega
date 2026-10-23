"""Prepare or reuse pinned data, export the stage initializer, then publish twice."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from fvtr.io.artifacts import atomic_json, sha256, stage_checked
from fvtr.io.experiment import (
    cached_snapshot,
    fingerprint,
    publish_snapshot,
    read_recipe,
    resolve_ready,
    stage_snapshot,
    validate_payload,
    wait_ready,
)
from fvtr.io.storage import Storage, join
from fvtr.io.preparation import PreparationExchange, merge_audits, merge_verification


def build_inputs(local, deps, recipe, backend="auto", workers=16):
    local, deps = Path(local), Path(deps)
    work = local.with_name(local.name + ".building")
    work.mkdir(parents=True, exist_ok=True)
    tag = work / "recipe.json"
    if tag.exists() and json.loads(tag.read_text(encoding="utf-8")) != recipe:
        raise ValueError(
            "Build directory belongs to a different recipe; use a new version"
        )
    atomic_json(tag, recipe)
    pilot = deps / "manifests/dl3dv_pilot32.json"
    if not recipe.get("reuse_snapshot") and sha256(pilot) != recipe["pilot_sha256"]:
        raise ValueError("Pilot manifest changed")

    def run(script, *args):
        command = [sys.executable, str(PROJECT / "scripts" / script), *map(str, args)]
        print("Input preparation:", script, flush=True)
        subprocess.run(command, check=True, cwd=PROJECT)

    def step(name, outputs, action):
        receipt = work / "steps" / (name + ".json")
        if receipt.exists():
            old = json.loads(receipt.read_text(encoding="utf-8"))
            if all(
                p.exists() and sha256(p) == old.get(str(p.relative_to(work)))
                for p in outputs
            ):
                print("Reuse verified preparation step:", name, flush=True)
                return
        action()
        atomic_json(receipt, {str(p.relative_to(work)): sha256(p) for p in outputs})

    manifest = work / "manifests/dl3dv_full.json"
    windows = work / "manifests/dl3dv_eval_windows.json"
    report = work / "verification.json"
    if recipe.get("reuse_snapshot"):
        reuse = recipe["reuse_snapshot"]
        storage = Storage(backend)
        for path, digest in (
            (manifest, reuse["manifest_sha256"]),
            (windows, reuse["window_sha256"]),
        ):
            if not path.exists() or sha256(path) != digest:
                stage_checked(
                    storage,
                    path,
                    [
                        join(root, path.relative_to(work).as_posix())
                        for root in reuse["roots"]
                    ],
                    digest,
                )
        atomic_json(report, dict(status="reused_verified_snapshot", source=reuse))
        for name, outputs in (("audit", [manifest]), ("windows", [windows, report])):
            atomic_json(
                work / "steps" / (name + ".json"),
                {str(p.relative_to(work)): sha256(p) for p in outputs},
            )
    step(
        "audit",
        [manifest],
        lambda: run(
            "audit_dl3dv.py",
            "--rgb-cam-root",
            recipe["rgb_cam_root"],
            "--depth-root",
            recipe["depth_root"],
            "--output",
            manifest,
            "--max-scenes",
            0,
            "--groups",
            "auto",
            "--samples-per-scene",
            recipe["samples_per_scene"],
            "--resolution",
            *recipe["resolution"],
            "--workers",
            workers,
            "--backend",
            backend,
            "--cache-dir",
            work / "audit-cache",
            "--preserve-manifest",
            pilot,
        ),
    )
    data = json.loads(manifest.read_text(encoding="utf-8"))
    rows = [
        {k: s[k] for k in ("id", "split", "frames")}
        for s in sorted(data["scenes"], key=lambda s: s["id"])
    ]
    if fingerprint(rows) != recipe["catalog_sha256"]:
        raise ValueError(
            "Cluster catalog differs from audited v5 selection; inspect audit before changing recipe"
        )

    def verify_windows():
        run(
            "build_eval_windows.py",
            "--manifest",
            manifest,
            "--output",
            windows,
            "--views",
            recipe["views"],
            "--resolution",
            *recipe["resolution"],
            "--seed",
            recipe["seed"],
            "--max-stride",
            recipe["max_stride"],
            "--windows-per-scene",
            recipe["windows_per_scene"],
        )
        # The audited v5 window selection needs no repair. Do not replace it silently.
        run(
            "verify_eval_windows.py",
            "--manifest",
            manifest,
            "--windows",
            windows,
            "--report",
            report,
            "--backend",
            backend,
            "--workers",
            workers,
        )

    step("windows", [windows, report], verify_windows)

    initialization = work / "initialization"

    def export():
        temporary = work / ("adapter-export-" + uuid.uuid4().hex)
        run(
            "export_adapter.py",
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
            "--cpu-npu-export",
        )
        initialization.mkdir(exist_ok=True)
        for name in ("adapter.safetensors", "adapter.json"):
            os.replace(temporary / name, initialization / name)
        temporary.rmdir()

    step(
        "adapter",
        [initialization / "adapter.safetensors", initialization / "adapter.json"],
        export,
    )
    validate_payload(work, recipe)
    run("package_experiment.py", "--local", work, "--name", recipe["name"])
    return work


def ensure_parallel_inputs(
    local,
    roots,
    recipe,
    deps,
    node_rank,
    nodes,
    build,
    backend,
    workers,
    timeout,
    interval,
    status_root,
):
    if not status_root:
        raise ValueError(
            "Parallel preparation requires a shared job-scoped status root"
        )
    local, deps = Path(local), Path(deps)
    work = local.with_name(local.name + ".building")
    work.mkdir(parents=True, exist_ok=True)
    tag = work / "recipe.json"
    if tag.exists() and json.loads(tag.read_text(encoding="utf-8")) != recipe:
        raise ValueError("Build directory belongs to a different recipe")
    atomic_json(tag, recipe)
    storage = Storage(backend)
    exchange = PreparationExchange(
        storage, status_root, work / "exchange", recipe, nodes, timeout, interval
    )
    if node_rank == 0:
        ready = cached_snapshot(local, recipe) or resolve_ready(
            storage, roots, fingerprint(recipe)
        )
        if ready is not None:
            stage_snapshot(local, roots, ready, recipe, backend)
            publish_snapshot(local, roots, recipe, storage)
            exchange.publish("plan", dict(mode="reuse", ready=ready))
        else:
            if not build:
                raise FileNotFoundError(
                    "Inputs are not prepared; run train_full_adapter.sh first"
                )
            exchange.publish("plan", dict(mode="build"))
    plan = exchange.wait("plan")["payload"]
    if plan["mode"] == "reuse":
        ready = plan["ready"]
        stage_snapshot(local, roots, ready, recipe, backend)
        print("Experiment inputs verified:", ready["bundle_sha256"], flush=True)
        return ready
    if plan["mode"] != "build" or not build:
        raise ValueError("Preparation plan differs from launch mode")
    if recipe.get("reuse_snapshot"):
        if node_rank == 0:
            build_inputs(local, deps, recipe, backend, workers)
            ready = publish_snapshot(work, roots, recipe, storage)
            exchange.publish("release", dict(ready=ready))
        ready = exchange.wait("release")["payload"]["ready"]
        stage_snapshot(local, roots, ready, recipe, backend)
        print("Experiment inputs verified:", ready["bundle_sha256"], flush=True)
        return ready
    pilot = deps / "manifests/dl3dv_pilot32.json"
    if sha256(pilot) != recipe["pilot_sha256"]:
        raise ValueError("Pilot manifest changed")

    def run(script, *args):
        print(f"Input preparation node {node_rank}/{nodes}: {script}", flush=True)
        subprocess.run(
            [sys.executable, str(PROJECT / "scripts" / script), *map(str, args)],
            check=True,
            cwd=PROJECT,
        )

    shard_dir = work / "shards" / f"{nodes}-nodes" / f"node{node_rank}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    audit = shard_dir / "audit.json"
    run(
        "audit_dl3dv.py",
        "--rgb-cam-root",
        recipe["rgb_cam_root"],
        "--depth-root",
        recipe["depth_root"],
        "--output",
        audit,
        "--max-scenes",
        0,
        "--groups",
        "auto",
        "--samples-per-scene",
        recipe["samples_per_scene"],
        "--resolution",
        *recipe["resolution"],
        "--workers",
        workers,
        "--backend",
        backend,
        "--cache-dir",
        work / "audit-cache",
        "--preserve-manifest",
        pilot,
        "--shard-index",
        node_rank,
        "--num-shards",
        nodes,
    )
    exchange.publish(f"audit-node{node_rank}", files={"audit.json": audit})
    if node_rank == 0:
        shards = [
            json.loads(
                exchange.fetch(f"audit-node{i}", work / "received" / f"node{i}")[
                    "audit.json"
                ].read_text(encoding="utf-8")
            )
            for i in range(nodes)
        ]
        manifest = work / "manifests/dl3dv_full.json"
        windows = work / "manifests/dl3dv_eval_windows.json"
        atomic_json(manifest, merge_audits(shards, recipe))
        run(
            "build_eval_windows.py",
            "--manifest",
            manifest,
            "--output",
            windows,
            "--views",
            recipe["views"],
            "--resolution",
            *recipe["resolution"],
            "--seed",
            recipe["seed"],
            "--max-stride",
            recipe["max_stride"],
            "--windows-per-scene",
            recipe["windows_per_scene"],
        )
        exchange.publish(
            "catalog",
            files={"dl3dv_full.json": manifest, "dl3dv_eval_windows.json": windows},
        )
    # Separate copies prevent node 0's final verification metadata from changing
    # another node's pinned input while it is still decoding its shard.
    catalog = exchange.fetch("catalog", work / "verification-input")
    report = shard_dir / "verification.json"
    run(
        "verify_eval_windows.py",
        "--manifest",
        catalog["dl3dv_full.json"],
        "--windows",
        catalog["dl3dv_eval_windows.json"],
        "--report",
        report,
        "--backend",
        backend,
        "--workers",
        workers,
        "--shard-index",
        node_rank,
        "--num-shards",
        nodes,
        "--report-only",
    )
    exchange.publish(f"verified-node{node_rank}", files={"verification.json": report})
    if node_rank == 0:
        reports = [
            json.loads(
                exchange.fetch(f"verified-node{i}", work / "received" / f"node{i}")[
                    "verification.json"
                ].read_text(encoding="utf-8")
            )
            for i in range(nodes)
        ]
        protocol = json.loads(
            catalog["dl3dv_eval_windows.json"].read_text(encoding="utf-8")
        )
        atomic_json(
            windows,
            merge_verification(
                protocol, reports, sha256(catalog["dl3dv_eval_windows.json"])
            ),
        )
        verification = work / "verification.json"
        atomic_json(verification, dict(status="verified", nodes=nodes, shards=reports))
        # Reuse the existing adapter export, payload validation and dual publishing.
        for step, outputs in (
            ("audit", [manifest]),
            ("windows", [windows, verification]),
        ):
            atomic_json(
                work / "steps" / f"{step}.json",
                {str(p.relative_to(work)): sha256(p) for p in outputs},
            )
        build_inputs(local, deps, recipe, backend, workers)
        ready = publish_snapshot(work, roots, recipe, storage)
        # Followers proceed only after BOTH final destinations have been verified.
        exchange.publish("release", dict(ready=ready))
    ready = exchange.wait("release")["payload"]["ready"]
    stage_snapshot(local, roots, ready, recipe, backend)
    print("Experiment inputs verified:", ready["bundle_sha256"], flush=True)
    return ready


def ensure_inputs(
    local,
    roots,
    recipe,
    deps,
    node_rank,
    build=False,
    backend="auto",
    workers=16,
    timeout=21600,
    interval=10,
    builder=build_inputs,
    status_root=None,
    nodes=1,
):
    if recipe.get("builder_version") == 3:
        from fvtr.io.upsampling_experiment import ensure_upsampling_inputs

        return ensure_upsampling_inputs(
            local,
            roots,
            recipe,
            deps,
            node_rank,
            build,
            backend,
            workers,
            timeout,
            interval,
            status_root,
            nodes,
        )
    if recipe.get("builder_version") == 2:
        from fvtr.io.scene_experiment import ensure_scene_inputs

        return ensure_scene_inputs(
            local,
            roots,
            recipe,
            deps,
            node_rank,
            build,
            backend,
            workers,
            timeout,
            interval,
            status_root,
            nodes,
        )
    if nodes > 1:
        return ensure_parallel_inputs(
            local,
            roots,
            recipe,
            deps,
            node_rank,
            nodes,
            build,
            backend,
            workers,
            timeout,
            interval,
            status_root,
        )
    storage = Storage(backend)
    ready = cached_snapshot(local, recipe)
    if ready is None:
        ready = resolve_ready(storage, roots, fingerprint(recipe))
    if ready is None and not build:
        raise FileNotFoundError(
            "Inputs are not prepared; run train_full_adapter.sh or prepare_full_adapter_inputs.sh first"
        )
    if ready is None and node_rank == 0:
        work = builder(local, deps, recipe, backend, workers)
        ready = publish_snapshot(work, roots, recipe, storage)
    elif ready is None:
        ready = wait_ready(
            storage, roots, fingerprint(recipe), timeout, interval, status_root
        )
    stage_snapshot(local, roots, ready, recipe, backend)
    if node_rank == 0:
        # Repair/repopulate the current job's mirror from the pinned input version.
        publish_snapshot(local, roots, recipe, storage)
    print("Experiment inputs verified:", ready["bundle_sha256"], flush=True)
    return ready


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", action="append", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--deps", required=True)
    p.add_argument("--recipe", required=True)
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--build", action="store_true")
    p.add_argument("--backend", default="auto")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--timeout", type=int, default=21600)
    p.add_argument(
        "--status-root", help="Shared OBS preparation status prefix, unique to this job"
    )
    a = p.parse_args()
    if (
        not 0 <= a.node_rank < a.nodes
        or a.workers < 1
        or a.timeout < 1
        or len(set(a.root)) != 2
    ):
        p.error(
            "Require nonnegative node rank, positive workers/timeout, and two distinct input roots"
        )
    recipe, _ = read_recipe(a.recipe)

    def status(state, error=None):
        if a.status_root:
            from fvtr.io.storage import join

            target = Path(a.local).with_name(Path(a.local).name + ".status.json")
            atomic_json(
                target,
                dict(
                    status=state,
                    recipe_sha256=fingerprint(recipe),
                    error=error,
                    unix_time=time.time(),
                ),
            )
            storage = Storage(a.backend)
            storage.copy(
                str(target), join(a.status_root, f"node{a.node_rank}", "status.json")
            )
            if a.node_rank == 0:
                storage.copy(str(target), join(a.status_root, "status.json"))

    status("preparing")
    try:
        ensure_inputs(
            a.local,
            a.root,
            recipe,
            a.deps,
            a.node_rank,
            a.build,
            a.backend,
            a.workers,
            a.timeout,
            status_root=a.status_root,
            nodes=a.nodes,
        )
        status("complete")
    except Exception as exc:
        try:
            status("failed", str(exc))
        except Exception as publication_error:
            print(
                f"Could not publish preparation failure: {publication_error}",
                file=sys.stderr,
                flush=True,
            )
        raise


if __name__ == "__main__":
    main()
