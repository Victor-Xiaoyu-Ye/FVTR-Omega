"""DTU 22-scan audit, then four-view and optional sixteen-view model comparisons."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from paper_matrix_suite import cpu, record_process_exit, source_identity

from fvtr.dtu_eval.protocol import SOURCE, protocol
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.paper_eval.study import BASE_HASHES, CHECKPOINT_SHA, digest


def control(a, mode, *, model=None, views=4, identity=None, cell=None, error=None):
    command = [sys.executable, PROJECT / "scripts/dtu_control.py", mode]
    for name in (
        "local",
        "cache",
        "attempt",
        "source",
        "owner",
        "deps",
        "da3_bundle",
        "da3_root",
        "node_rank",
        "nodes",
        "resume",
        "backend",
        "mask_root",
        "obs_root",
    ):
        value = getattr(a, name)
        if value is not None:
            command.extend(["--" + name.replace("_", "-"), str(value)])
    for root in (a.owner_run, a.output_run):
        command.extend(["--root", root])
    for name, value in (
        ("model", model),
        ("views", views),
        ("identity", identity),
        ("cell", cell),
        ("error", error),
    ):
        if value is not None:
            command.extend(["--" + name, str(value)])
    cpu(a, "dtu-" + mode, command, seconds=a.cpu_timeout)


def workers(a, model, views, identity, directory):
    processes = []
    directory.mkdir(parents=True, exist_ok=True)
    try:
        for replica in range(8):
            out = directory / f"replica{replica}"
            out.mkdir(parents=True, exist_ok=True)
            for name in ("result.json", "progress.json"):
                (out / name).unlink(missing_ok=True)
            env = dict(
                os.environ,
                WORLD_SIZE="1",
                RANK="0",
                LOCAL_RANK=str(replica),
                LOCAL_WORLD_SIZE="1",
                PYTHONUNBUFFERED="1",
            )
            for key in (
                "MASTER_ADDR",
                "MASTER_PORT",
                "GROUP_RANK",
                "ROLE_RANK",
                "ROLE_WORLD_SIZE",
            ):
                env.pop(key, None)
            command = [
                sys.executable,
                PROJECT / "scripts/dtu_replica.py",
                "--output",
                out,
                "--manifest",
                Path(a.local) / "manifest.json",
                "--model",
                model,
                "--views",
                views,
                "--identity",
                identity,
                "--replica",
                replica,
            ]
            for name in (
                "cache",
                "deps",
                "da3_bundle",
                "node_rank",
                "nodes",
                "warmup",
                "iterations",
            ):
                command.extend(["--" + name.replace("_", "-"), getattr(a, name)])
            log = (out / "worker.log").open("w", encoding="utf-8")
            process = subprocess.Popen(
                list(map(str, command)),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=os.name == "posix",
            )
            processes.append((process, log, out, replica))
        deadline, last = time.monotonic() + a.cell_timeout, 0
        while any(p.poll() is None for p, _, _, _ in processes):
            if time.monotonic() > deadline:
                raise TimeoutError(f"DTU model cell exceeded {a.cell_timeout}s")
            if time.monotonic() - last > 30:
                print(
                    f"DTU {model}/{views}v node{a.node_rank}: "
                    f"replica exits={[p.poll() for p, _, _, _ in processes]}",
                    flush=True,
                )
                last = time.monotonic()
            time.sleep(2)
    finally:
        from run_cpu_job import stop_process

        for p, log, out, replica in processes:
            stop_process(p)
            log.close()
            record_process_exit(out, replica, p.returncode, "DTU worker")


def execute(a):
    if not 3 <= a.nodes <= 22 or not 0 <= a.node_rank < a.nodes:
        raise ValueError(
            "DTU requires 3..22 nodes and a valid node rank (at most one scan/device)"
        )
    if (
        not a.views
        or any(v not in (4, 16) for v in a.views)
        or len(a.views) != len(set(a.views))
    ):
        raise ValueError("DTU views must be unique 4 and/or 16")
    Path(a.local).mkdir(parents=True, exist_ok=True)
    control(a, "init")
    # Resolve real data before staging multi-GB weights or claiming readiness.
    try:
        control(a, "audit", views=max(a.views))
        control(a, "manifest", views=max(a.views))
        if a.audit_only:
            print(
                "DTU audit-only completed. No model inference was requested.",
                flush=True,
            )
            return
        control(a, "weights")
        control(a, "ready")
    except Exception as exc:
        control(a, "fatal", error=str(exc))
        raise
    files = sorted((PROJECT / "src/fvtr/dtu_eval").glob("*.py")) + sorted(
        (PROJECT / "scripts").glob("*dtu*.py")
    )
    code = {p.relative_to(PROJECT).as_posix(): sha256(p) for p in files}
    manifest = json.loads((Path(a.local) / "manifest.json").read_text())
    failures = []
    for views in a.views:
        for model in ("ours", "omega", "da3"):
            identity = digest(
                {
                    "model": model,
                    "protocol": protocol(views),
                    "manifest": manifest["sha256"],
                    "code": code,
                    "production": source_identity(),
                    "nodes": a.nodes,
                    "ours": CHECKPOINT_SHA,
                    "bases": BASE_HASHES,
                    "da3": sha256(Path(a.da3_bundle) / "da3_bundle.json"),
                    "warmup": a.warmup,
                    "iterations": a.iterations,
                }
            )
            directory = Path(a.local) / "cells" / f"{model}_{views}v"
            directory.mkdir(parents=True, exist_ok=True)
            args = {
                "model": model,
                "views": views,
                "identity": identity,
                "cell": directory,
            }
            try:
                if a.resume:
                    control(a, "restore", **args)
                saved = directory / "result.json"
                previous = json.loads(saved.read_text()) if saved.exists() else None
                if (
                    not previous
                    or previous.get("identity") != identity
                    or previous.get("status") != "complete"
                ):
                    workers(a, model, views, identity, directory)
                    control(a, "score", **args)
                else:
                    print(
                        f"DTU reused verified {model}/{views}v on node {a.node_rank}",
                        flush=True,
                    )
                control(a, "collect", **args)
            except Exception as exc:  # noqa: BLE001 -- isolate model cells, report overall failure.
                failures.append({"model": model, "views": views, "error": str(exc)})
                print(
                    f"DTU cell failed, preserving evidence and continuing: {failures[-1]}",
                    flush=True,
                )
                control(a, "fail", **args, error=str(exc))
    atomic_json(
        Path(a.local) / "suite.json",
        {"status": "failed" if failures else "complete", "failures": failures},
    )
    if failures:
        raise RuntimeError(
            f"DTU suite has {len(failures)} failed cells; see per-cell evidence"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "campaign",
        "attempt",
        "local",
        "cache",
        "deps",
        "da3-bundle",
        "da3-root",
        "owner",
        "owner-run",
        "output-run",
    ):
        p.add_argument("--" + name, required=True)
    p.add_argument("--source", default=SOURCE)
    p.add_argument("--mask-root")
    p.add_argument("--obs-root")
    p.add_argument("--backend", default="auto")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--views", nargs="+", type=int, default=[4, 16])
    for name, default in (
        ("nodes", 3),
        ("node-rank", 0),
        ("resume", 1),
        ("warmup", 3),
        ("iterations", 10),
        ("cell-timeout", 3600),
        ("cpu-timeout", 7200),
    ):
        p.add_argument("--" + name, type=int, default=default)
    execute(p.parse_args())


if __name__ == "__main__":
    main()
