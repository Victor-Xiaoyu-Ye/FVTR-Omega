"""Independent node lanes for final4096 / Omega / DA3, using all 64 cards."""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from fvtr.io.artifacts import atomic_json
from fvtr.paper_eval.study import digest, matrix


def cpu(a, label, command, seconds=7200):
    job = label + "-" + uuid.uuid4().hex[:10]
    directory = Path(a.local) / "cpu" / job
    relative = f"attempts/{a.attempt}/logs/node{a.node_rank}/{job}"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT / "scripts/run_cpu_job.py"),
            "--devices",
            "8",
            "--directory",
            str(directory),
            "--root",
            a.owner_run + "/" + relative,
            "--root",
            a.output_run + "/" + relative,
            "--max-runtime-seconds",
            str(seconds),
            "--publication-timeout-seconds",
            "300",
            "--",
            *map(str, command),
        ],
        check=True,
    )


def source_identity():
    from fvtr.io.artifacts import sha256
    from fvtr.training.longrun import source_fingerprint

    files = sorted((PROJECT / "src/fvtr/paper_eval").glob("*.py"))
    files += sorted((PROJECT / "scripts").glob("paper_matrix*.py"))
    files += [
        PROJECT / "scripts/prepare_paper_matrix.py",
        PROJECT / "scripts/prepare_da3.py",
    ]
    files += [
        PROJECT / "scripts/check_paper_dependencies.py",
        PROJECT / "third_party/da3/source_inventory.json",
    ]
    files += [
        PROJECT / "src/fvtr/benchmark.py",
        PROJECT / "src/fvtr/sp_benchmark.py",
        PROJECT / "src/fvtr/measurement_capacity.py",
        PROJECT / "requirements-da3.txt",
    ]
    return digest(
        {
            "production": source_fingerprint(PROJECT, scientific_only=True),
            "matrix": {p.relative_to(PROJECT).as_posix(): sha256(p) for p in files},
        }
    )


def record_process_exit(directory, replica, code, label):
    """A saved success cannot hide a native crash during device/SDK teardown."""
    receipt = Path(directory) / "result.json"
    if receipt.is_file() and code == 0:
        return
    value = (
        json.loads(receipt.read_text()) if receipt.is_file() else {"replica": replica}
    )
    value.update(
        status="failed",
        process_exit_code=code,
        process_error=f"{label} exited with {code}; inspect its log",
    )
    value.setdefault("error", value["process_error"])
    atomic_json(receipt, value)


def workers(a, case, model, directory):
    """Start independent processes; no inherited 64-rank launcher environment."""
    directory = Path(directory)
    processes = []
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
        log = (out / "worker.log").open("w", encoding="utf-8")
        command = [
            sys.executable,
            str(PROJECT / "scripts/paper_matrix_replica.py"),
            "--cache",
            a.cache,
            "--deps",
            a.deps,
            "--da3-bundle",
            a.da3_bundle,
            "--output",
            str(out),
            "--model",
            model,
            "--views",
            str(case["views"]),
            "--content-hw",
            *map(str, case["content_hw"]),
            "--replica",
            str(replica),
            "--warmup",
            str(a.warmup),
            "--iterations",
            str(a.iterations),
        ]
        processes.append(
            (
                subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=os.name == "posix",
                ),
                log,
                out,
            )
        )
    deadline = time.monotonic() + a.cell_timeout
    last_print = 0
    try:
        while any(p.poll() is None for p, _, _ in processes):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Cell exceeded {a.cell_timeout}s: {case['id']}/{model}"
                )
            if time.monotonic() - last_print >= 30:
                states = []
                for p, _, out in processes:
                    progress = out / "progress.json"
                    count = (
                        len(json.loads(progress.read_text())["rows"])
                        if progress.exists()
                        else 0
                    )
                    states.append(
                        {
                            "device": int(out.name.removeprefix("replica")),
                            "windows": count,
                            "exit": p.poll(),
                        }
                    )
                print(
                    json.dumps(
                        {
                            "event": "matrix_progress",
                            "case": case["id"],
                            "model": model,
                            "workers": states,
                        }
                    ),
                    flush=True,
                )
                last_print = time.monotonic()
            time.sleep(2)
    finally:
        from run_cpu_job import stop_process

        for p, log, out in processes:
            stop_process(p)
            log.close()
            record_process_exit(
                out, int(out.name.removeprefix("replica")), p.returncode, "worker"
            )


def execute(a):
    plan = matrix(a.nodes)
    cases = [case for case in plan["cases"] if case["node"] == a.node_rank]
    local = Path(a.local)
    local.mkdir(parents=True, exist_ok=True)
    plan["source_sha256"] = source_identity()
    plan["warmup"], plan["iterations"] = a.warmup, a.iterations
    atomic_json(local / "plan.json", plan)
    if a.resume:
        cpu(
            a,
            "restore",
            [
                sys.executable,
                PROJECT / "scripts/paper_matrix_restore.py",
                "--local",
                local,
                "--campaign",
                a.campaign,
                "--owner-run",
                a.owner_run,
                "--node-rank",
                a.node_rank,
            ],
            seconds=1800,
        )
    cpu(
        a,
        "prepare",
        [
            sys.executable,
            PROJECT / "scripts/prepare_paper_matrix.py",
            "--cache",
            a.cache,
            "--deps",
            a.deps,
            "--owner",
            a.owner,
            "--views",
            *sorted({case["views"] for case in cases}),
        ],
    )
    # Source ships with this checkout; weights are fetched only from OBS/local.
    command = [
        sys.executable,
        PROJECT / "scripts/prepare_da3.py",
        "--local",
        a.da3_bundle,
        "--weights-root",
        a.da3_root,
    ]
    cpu(a, "da3", command)
    cells = []
    for case in cases:
        for model in case["models"]:
            name = case["id"] + "_" + model
            identity = {
                "plan_sha256": digest(plan),
                "case": case,
                "model": model,
                "schema": plan["schema"],
                "campaign": a.campaign,
            }
            out = local / "cells" / name
            out.mkdir(parents=True, exist_ok=True)
            atomic_json(out / "identity.json", identity)
            # Successful immutable cells can be reused even across fresh attempts.
            receipt = out / "cell.json"
            reuse = json.loads(receipt.read_text()) if receipt.is_file() else None
            if not (
                a.resume
                and reuse
                and reuse["identity"] == identity
                and reuse["status"] in ("complete", "capacity_limit")
            ):
                try:
                    workers(a, case, model, out)
                except Exception as error:  # noqa: BLE001 - preserve each cell's failure evidence.
                    print(
                        f"Cell failed; retaining evidence and continuing independent cases: {error}",
                        flush=True,
                    )
            cpu(
                a,
                "publish-" + name,
                [
                    sys.executable,
                    PROJECT / "scripts/paper_matrix_publish.py",
                    "--directory",
                    out,
                    "--identity",
                    out / "identity.json",
                    "--root",
                    a.owner_run + "/cells/" + name,
                    "--root",
                    a.output_run + "/cells/" + name,
                ],
                seconds=900,
            )
            cells.append(name)
    if a.node_rank == plan["extra_sp8_node"]:
        name = plan["extra_sp8_case"] + "_ours_sp8"
        out = local / "cells" / name
        out.mkdir(parents=True, exist_ok=True)
        identity = {
            "plan_sha256": digest(plan),
            "case": plan["cases"][0],
            "model": "ours_sp8",
            "schema": plan["schema"],
            "campaign": a.campaign,
        }
        atomic_json(out / "identity.json", identity)
        receipt = out / "cell.json"
        reuse = json.loads(receipt.read_text()) if receipt.is_file() else None
        if not (
            a.resume
            and reuse
            and reuse["identity"] == identity
            and reuse["status"] == "complete"
        ):
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                "--nproc-per-node=8",
                str(PROJECT / "scripts/paper_matrix_sp.py"),
                "--cache",
                a.cache,
                "--deps",
                a.deps,
                "--output",
                str(out),
                "--warmup",
                str(a.warmup),
                "--iterations",
                str(a.iterations),
            ]
            with (out / "sp8.log").open("w", encoding="utf-8") as log:
                for replica in range(8):
                    (out / f"replica{replica}" / "result.json").unlink(missing_ok=True)
                process = subprocess.Popen(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=os.name == "posix",
                )
                try:
                    process.wait(timeout=a.cell_timeout)
                except subprocess.TimeoutExpired:
                    print(
                        "SP8 cell timed out; stopping its owned process group",
                        flush=True,
                    )
                finally:
                    from run_cpu_job import stop_process

                    stop_process(process)
                    for replica in range(8):
                        record_process_exit(
                            out / f"replica{replica}",
                            replica,
                            process.returncode,
                            "SP8 torchrun",
                        )
        cpu(
            a,
            "publish-sp8",
            [
                sys.executable,
                PROJECT / "scripts/paper_matrix_publish.py",
                "--directory",
                out,
                "--identity",
                out / "identity.json",
                "--timing-only",
                "--root",
                a.owner_run + "/cells/" + name,
                "--root",
                a.output_run + "/cells/" + name,
            ],
            seconds=900,
        )
        cells.append(name)
    atomic_json(
        local / "node.json",
        {
            "status": "complete",
            "node": a.node_rank,
            "plan_sha256": digest(plan),
            "cells": cells,
            "finished_unix": time.time(),
        },
    )
    cpu(
        a,
        "collect",
        [
            sys.executable,
            PROJECT / "scripts/paper_matrix_collect.py",
            "--local",
            local,
            "--owner-run",
            a.owner_run,
            "--output-run",
            a.output_run,
            "--node-rank",
            a.node_rank,
            "--nodes",
            a.nodes,
            "--attempt",
            a.attempt,
            "--timeout",
            a.wait_timeout,
        ],
        seconds=a.wait_timeout + 900,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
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
        p.add_argument("--" + key, required=True)
    p.add_argument("--nodes", type=int, default=8)
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--resume", type=int, choices=(0, 1), default=1)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--cell-timeout", type=int, default=5400)
    p.add_argument("--wait-timeout", type=int, default=86400)
    a = p.parse_args()
    if (
        not 0 <= a.node_rank < a.nodes
        or min(a.warmup, a.iterations, a.cell_timeout, a.wait_timeout) < 1
    ):
        p.error("Invalid node or timing configuration")
    try:
        execute(a)
    except Exception as error:  # noqa: BLE001 - publish failed node before propagating.
        # Publish an explicit failed node immediately, so other nodes never wait
        # until timeout for a peer that already exited during preparation.
        atomic_json(
            Path(a.local) / "node.json",
            {"status": "failed", "node": a.node_rank, "error": str(error)},
        )
        try:
            cpu(
                a,
                "failed-node",
                [
                    sys.executable,
                    PROJECT / "scripts/paper_matrix_collect.py",
                    "--local",
                    a.local,
                    "--owner-run",
                    a.owner_run,
                    "--output-run",
                    a.output_run,
                    "--node-rank",
                    a.node_rank,
                    "--nodes",
                    a.nodes,
                    "--attempt",
                    a.attempt,
                    "--publish-only",
                ],
                seconds=600,
            )
        finally:
            raise


if __name__ == "__main__":
    main()
