"""Matched native16 paper measurement, eight independent devices on node zero.

All other nodes wait under the launcher's CPU keepalive supervisor. The immutable
cell is double-published before either node zero or a waiting node may continue.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from fvtr.io.artifacts import Publisher, atomic_json, validate_checkpoint_pointer
from fvtr.io.storage import Storage, join
from fvtr.paper_eval.results import publish_cell
from fvtr.paper_eval.study import digest, input_spec
from fvtr.training.longrun import source_fingerprint
from ablation_stage import read_config
from check_main16_launch import config_identity
from paper_matrix_suite import record_process_exit
from run_cpu_job import stop_process


def identity(config, pin, attempt):
    cfg = read_config(config)
    mode = cfg["model"].get("module_ablation", {}).get("mode")
    if mode not in ("no_scene_context", "no_query_context", "no_spatial_recovery"):
        raise ValueError("Measurement must identify the trained ablation arm")
    raw = json.loads(Path(pin).read_text(encoding="utf-8"))
    pointer = validate_checkpoint_pointer(raw, raw.get("contract_sha256"))
    if pointer["step"] != 4096:
        raise ValueError("Ablation measurement requires its own completed final4096")
    return dict(
        schema="fvtr-ablation-paper-cell-v1", attempt=attempt, model="ours",
        module_ablation_mode=mode, checkpoint_sha256=pointer["sha256"],
        checkpoint_contract_sha256=pointer["contract_sha256"], checkpoint_step=4096,
        config_sha256=digest(config_identity(config)), source_tree=source_fingerprint(),
        case=dict(id="r1752x1168_16v", content_hw=[1168, 1752], views=16),
        window_sha256=input_spec(16)["files"]["manifests/scannetpp_eval_16v.json"],
        replicas=8, samples=48, scene_parallel_size=1,
        protocol="paper_matrix_gt_scale_aligned_visible_cloud_v1",
        timing_scope="resident RGB; depth_camera_points; SP1; no training throughput",
    )


def workers(args):
    directory = Path(args.directory)
    ident = identity(args.config, args.pin, args.attempt)
    directory.mkdir(parents=True, exist_ok=True)
    # This is a new allocation attempt, never silently reuse partially written workers.
    if (directory / "identity.json").exists():
        raise FileExistsError("Measurement attempt exists; set fresh ABLATION_ATTEMPT_ID")
    atomic_json(directory / "identity.json", ident)
    processes = []
    try:
        for replica in range(8):
            out = directory / f"replica{replica}"
            out.mkdir()
            env = dict(os.environ, WORLD_SIZE="1", RANK="0", LOCAL_RANK=str(replica),
                       LOCAL_WORLD_SIZE="1", PYTHONUNBUFFERED="1")
            for key in ("MASTER_ADDR", "MASTER_PORT", "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE"):
                env.pop(key, None)
            log = (out / "worker.log").open("w", encoding="utf-8")
            command = [
                sys.executable, str(PROJECT / "scripts/ablation_replica.py"),
                "--training-config", args.config, "--source-receipt", args.source_receipt,
                "--cache", args.cache, "--deps", args.deps, "--output", str(out),
                "--views", "16", "--content-hw", "1168", "1752",
                "--replica", str(replica), "--replicas", "8", "--device", "npu",
                "--warmup", "10", "--iterations", "50", "--cpu-threads", "4",
            ]
            try:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                           env=env, start_new_session=os.name == "posix")
            except BaseException:
                log.close()
                raise
            processes.append((process, log, out))
        deadline, progress = time.monotonic() + args.timeout, 0.0
        while any(p.poll() is None for p, _, _ in processes):
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("Ablation native16 measurement exceeded its bounded timeout")
            if now >= progress:
                print(json.dumps(dict(event="ablation_measurement_progress", mode=ident["module_ablation_mode"],
                                      exits=[p.poll() for p, _, _ in processes])), flush=True)
                progress = now + 30
            time.sleep(2)
    except BaseException as exc:
        atomic_json(directory / "worker_failure.json", dict(error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        for process, log, out in processes:
            stop_process(process)
            log.close()
            record_process_exit(out, int(out.name.removeprefix("replica")), process.returncode, "ablation replica")


def publish_checked(args, ident):
    directory = Path(args.directory)
    if json.loads((directory / "identity.json").read_text()) != ident:
        raise ValueError("Measurement source or configuration changed during execution")
    for replica in range(8):
        path = directory / f"replica{replica}/result.json"
        if not path.is_file():
            atomic_json(path, dict(replica=replica, status="failed", error="Worker never produced a report"))
        row = json.loads(path.read_text())
        if row.get("status") == "complete" and (
            row.get("model_identity") != ident["checkpoint_sha256"]
            or row.get("module_ablation_mode") != ident["module_ablation_mode"]
            or row.get("window_sha256") != ident["window_sha256"]
        ):
            raise ValueError(f"Measurement worker has a different checkpoint/policy/window: {replica}")
    result = publish_cell(directory, args.root, ident)
    if result["status"] == "failed":
        raise RuntimeError("Ablation paper measurement failed; see dual-published cell.json")
    print(f"Matched paper cell published: {result['status']}", flush=True)


def publish(args):
    ident = identity(args.config, args.pin, args.attempt)
    try:
        publish_checked(args, ident)
    except Exception as error:
        # Peers must learn about validation failures as well as native crashes.
        directory = Path(args.directory)
        atomic_json(directory / "cell.json", dict(
            identity=ident, status="failed", quality=None, timing=None,
            error=f"{type(error).__name__}: {error}",
        ))
        Publisher(directory, args.root).close(timeout_seconds=300)
        commit_publication(args, ident)
        raise
    commit_publication(args, ident)


def commit_publication(args, ident):
    """Node zero verifies both actual copies, then seals shared proof of each.

    OUTPUT_URL can be node-local. This receipt attests to node zero's verified
    platform copy; it does not claim another node can open that local directory.
    """
    storage = Storage()
    directory = Path(args.directory)
    payload = (directory / "cell.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    cell = json.loads(payload)
    destinations = []
    for root in args.root:
        actual = storage.read_control(join(root, "cell.json"))
        if hashlib.sha256(actual).hexdigest() != digest:
            raise IOError(f"Ablation cell readback differs: {root}")
        destinations.append(dict(root=root, sha256=digest, bytes=len(actual), verified=True))
    receipt = dict(
        schema="fvtr-ablation-paper-completion-v1", identity=ident, status=cell["status"],
        cell_sha256=digest, cell_bytes=len(payload), destinations=destinations,
        verifier_node_rank=0, verified_unix=time.time(),
    )
    local = directory / "completion.json"
    atomic_json(local, receipt)
    target = join(args.shared_root, "completion.json")
    storage.copy(str(local), target)
    if json.loads(storage.read_control(target)) != receipt:
        raise IOError("Shared ablation completion receipt readback differs")


def wait(args, *, storage=None, poll=5):
    storage = storage or Storage()
    expected = identity(args.config, args.pin, args.attempt)
    deadline, progress = time.monotonic() + args.timeout, 0.0
    while True:
        marker = join(args.shared_root, "completion.json")
        if storage.object_size(marker) is not None:
            proof = json.loads(storage.read_control(marker))
            if proof.get("identity") != expected:
                raise ValueError("Ablation measurement completion has a different identity")
            copies = proof.get("destinations", [])
            roots = [c.get("root") for c in copies]
            if (proof.get("schema") != "fvtr-ablation-paper-completion-v1"
                or proof.get("verifier_node_rank") != 0 or len(copies) != 2
                or len(set(roots)) != 2 or args.shared_root not in roots
                or any(c.get("verified") is not True or c.get("sha256") != proof.get("cell_sha256")
                       or c.get("bytes") != proof.get("cell_bytes") for c in copies)):
                raise ValueError("Completion lacks proof of two verified independent copies")
            payload = storage.read_control(join(args.shared_root, "cell.json"))
            if hashlib.sha256(payload).hexdigest() != proof.get("cell_sha256") or len(payload) != proof.get("cell_bytes"):
                raise ValueError("Shared cell differs from its dual-publication proof")
            row = json.loads(payload)
            if row.get("identity") != expected or row.get("status") != proof.get("status"):
                raise ValueError("Shared cell identity/status differs from completion")
            if row["status"] == "failed":
                raise RuntimeError("Ablation paper measurement failed on node zero")
            if row["status"] not in ("complete", "capacity_limit"):
                raise ValueError("Unknown ablation paper cell status")
            atomic_json(Path(args.directory) / "accepted.json", dict(identity=expected, status=row["status"], publication_proof=proof))
            print("Verified owner cell and node-zero proof of both publication copies", flush=True)
            return row
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError("Waiting for dual-published ablation paper cell timed out")
        if now >= progress:
            print("Waiting for shared proof of the two published paper cell copies", flush=True)
            progress = now + 30
        time.sleep(min(poll, deadline - now))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("workers", "publish", "wait"))
    for name in ("config", "pin", "directory", "attempt"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--root", action="append", default=[])
    parser.add_argument("--shared-root", required=True)
    parser.add_argument("--cache")
    parser.add_argument("--deps")
    parser.add_argument("--source-receipt")
    parser.add_argument("--timeout", type=float, default=5400)
    args = parser.parse_args()
    if args.timeout <= 0 or (args.command != "workers" and (len(set(args.root)) != 2 or args.shared_root not in args.root)):
        parser.error("Require positive timeout and two distinct publication roots")
    if args.command == "workers" and (not args.cache or not args.deps or not args.source_receipt):
        parser.error("Workers require staged cache and dependencies")
    {"workers": workers, "publish": publish, "wait": wait}[args.command](args)


if __name__ == "__main__":
    main()
