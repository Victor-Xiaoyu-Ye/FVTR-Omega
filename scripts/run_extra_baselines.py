"""Bounded, inference-only independent replicas; no distributed training setup."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from fvtr.io.artifacts import atomic_json
from fvtr.paper_eval.results import summarize


def wait_assets(a):
    """Wait only for a SHA-verified download receipt; callers supervise activity."""
    root = Path(a.assets) / a.models[0]
    deadline = time.monotonic() + a.wait_seconds
    while time.monotonic() < deadline:
        receipt = root / "download.json"
        if receipt.is_file():
            value = json.loads(receipt.read_text())
            if value.get("status") != "verified" or value.get("model") != a.models[0]:
                raise ValueError("Weight receipt identity differs")
            if not (root / "model.safetensors").is_file():
                raise ValueError("Receipt exists without its weights")
            return
        time.sleep(5)
    raise TimeoutError("Pinned model download did not finish within deadline")


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=20)


def publish(directory, root):
    if not root:
        return
    import moxing as mox

    directory = Path(directory)
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix in (".json", ".png", ".ply", ".npz", ".log"):
            mox.file.copy(
                str(path),
                root.rstrip("/") + "/" + path.relative_to(directory).as_posix(),
            )
    # Immutable cell summary is read back; data/model/window identities live inside it.
    if (directory / "cell.json").is_file():
        with mox.file.File(root.rstrip("/") + "/cell.json", "rb") as stream:
            actual = stream.read()
        if (
            hashlib.sha256(actual).hexdigest()
            != hashlib.sha256((directory / "cell.json").read_bytes()).hexdigest()
        ):
            raise OSError("Published inference summary readback mismatch")


def publish_bounded(directory, root, *, attempts=3):
    """Keep computed results available even when the output service is transient."""
    errors = []
    for attempt in range(attempts):
        try:
            publish(directory, root)
            atomic_json(
                Path(directory) / "publication.json",
                {"status": "published", "root": root},
            )
            return True
        except Exception as error:  # noqa: BLE001 -- SDK exception types vary by installed MoXing.
            errors.append(f"{type(error).__name__}: {error}")
            atomic_json(
                Path(directory) / "publication.json",
                {"status": "pending", "root": root, "errors": errors},
            )
            print(
                json.dumps(
                    {
                        "event": "publication_retry",
                        "cell": str(directory),
                        "attempt": attempt + 1,
                        "error": errors[-1],
                    }
                ),
                flush=True,
            )
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True)
    p.add_argument("--data-sha256", required=True)
    p.add_argument("--source-root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--obs-root")
    p.add_argument(
        "--models",
        nargs="+",
        choices=["vggt", "pi3x", "mapanything", "pi3", "streamvggt"],
        required=True,
    )
    p.add_argument("--views", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--content-hw", nargs=2, type=int, default=[1168, 1752])
    p.add_argument("--wait-seconds", type=int, default=14400)
    p.add_argument("--cell-seconds", type=int, default=3600)
    p.add_argument("--wait-only", action="store_true")
    p.add_argument("--with-timing", action="store_true")
    p.add_argument("--no-keepalive", action="store_true")
    p.add_argument("--deadline-unix", type=float, default=0)
    a = p.parse_args()
    if tuple(a.content_hw) not in ((584, 876), (876, 1314), (1168, 1752)):
        p.error("Use one of the three established paper content resolutions")
    if a.wait_only:
        wait_assets(a)
        return
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "launch.json").exists():
        raise ValueError("Use a fresh inference attempt directory")
    atomic_json(output / "launch.json", vars(a))
    pending_publications = []
    for model in a.models:
        if a.deadline_unix and time.time() >= a.deadline_unix:
            break
        waiting = [
            sys.executable,
            str(PROJECT / "scripts/run_cpu_job.py"),
            "--devices",
            "8",
            "--directory",
            str(output / f"prepare_{model}"),
            "--max-runtime-seconds",
            str(a.wait_seconds + 600),
            *(["--no-keepalive"] if a.no_keepalive else []),
            "--",
            sys.executable,
            __file__,
            "--wait-only",
            "--assets",
            a.assets,
            "--data-sha256",
            a.data_sha256,
            "--source-root",
            a.source_root,
            "--output",
            str(output),
            "--models",
            model,
            "--wait-seconds",
            str(a.wait_seconds),
        ]
        subprocess.run(waiting, check=True)
        if model in ("vggt", "pi3x", "pi3", "streamvggt"):
            if model == "vggt":
                from fvtr.paper_eval.vggt_assets import write_bundle
            elif model == "pi3x":
                from fvtr.paper_eval.pi3_assets import write_bundle
            elif model == "pi3":
                from fvtr.paper_eval.pi3_original_assets import write_bundle
            else:
                from fvtr.paper_eval.streamvggt_assets import write_bundle
            write_bundle(Path(a.assets) / model)
        for views in a.views:
            if a.deadline_unix and time.time() >= a.deadline_unix:
                break
            height, width = a.content_hw
            cell = output / f"r{width}x{height}_{views}v_{model}"
            cell.mkdir()
            processes, logs = [], []
            started = time.monotonic()
            case_error = None
            try:
                for replica in range(8):
                    target = cell / f"replica{replica}"
                    target.mkdir()
                    log = (target / "worker.log").open("w")
                    logs.append(log)
                    env = dict(
                        os.environ,
                        LOCAL_RANK=str(replica),
                        RANK="0",
                        WORLD_SIZE="1",
                        OMP_NUM_THREADS="4",
                        OPENBLAS_NUM_THREADS="1",
                        MKL_NUM_THREADS="4",
                    )
                    command = [
                        sys.executable,
                        str(PROJECT / "scripts/measure_extra_baselines.py"),
                        "--model",
                        model,
                        "--bundle",
                        str(Path(a.assets) / model),
                        "--data-bundle",
                        str(Path(a.assets) / "data"),
                        "--data-sha256",
                        a.data_sha256,
                        "--source-root",
                        a.source_root,
                        "--views",
                        str(views),
                        "--content-hw",
                        str(height),
                        str(width),
                        "--replica",
                        str(replica),
                        "--output",
                        str(target),
                    ]
                    if not a.with_timing:
                        command.append("--quality-only")
                    processes.append(
                        subprocess.Popen(
                            command,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    )
                while any(process.poll() is None for process in processes):
                    if time.monotonic() - started > a.cell_seconds or (
                        a.deadline_unix and time.time() >= a.deadline_unix
                    ):
                        raise TimeoutError(
                            "Inference cell exceeded its explicit deadline"
                        )
                    time.sleep(2)
            except (OSError, TimeoutError, ValueError) as error:
                case_error = f"{type(error).__name__}: {error}"
            finally:
                for process in processes:
                    stop(process)
                for log in logs:
                    log.close()
            reports = []
            for replica in range(8):
                path = cell / f"replica{replica}/result.json"
                if not path.is_file():
                    atomic_json(
                        path,
                        {
                            "status": "failed",
                            "replica": replica,
                            "error": case_error
                            or "Worker exited without an inference result",
                            "exit_code": processes[replica].returncode
                            if replica < len(processes)
                            else None,
                        },
                    )
                reports.append(json.loads(path.read_text()))
            try:
                summary = summarize(reports, quality_only=not a.with_timing)
            except ValueError as error:
                summary = {
                    "status": "failed",
                    "quality": None,
                    "timing": None,
                    "error": str(error),
                    "replicas": reports,
                }
            summary.update(
                model=model,
                views=views,
                content_hw=a.content_hw,
                measurement_scope="quality_and_timing"
                if a.with_timing
                else "quality_only",
                elapsed_seconds=time.monotonic() - started,
            )
            atomic_json(cell / "cell.json", summary)
            print(
                json.dumps(
                    {
                        k: summary[k]
                        for k in ("model", "views", "status", "elapsed_seconds")
                    }
                ),
                flush=True,
            )
            remote = a.obs_root.rstrip("/") + "/" + cell.name if a.obs_root else None
            if not publish_bounded(cell, remote):
                pending_publications.append((cell, remote))
            # A failed/capacity-limited case retains its receipt. Independent
            # cases still run, as requested for this bounded inference campaign.
    still_pending = []
    for cell, remote in pending_publications:
        if (a.deadline_unix and time.time() >= a.deadline_unix) or not publish_bounded(
            cell, remote
        ):
            still_pending.append(str(cell))
    atomic_json(
        output / "complete.json",
        {
            "status": "queue_finished",
            "models": a.models,
            "views": a.views,
            "pending_publications": still_pending,
            "deadline_reached": bool(
                a.deadline_unix and time.time() >= a.deadline_unix
            ),
        },
    )


if __name__ == "__main__":
    main()
