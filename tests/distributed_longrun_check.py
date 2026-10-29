"""Explicit two-process CPU/Gloo check of longrun publication and exact resume.

Run with a new --output directory. This exercises the real trainer with tiny
test-only data/model fixtures; it is not an Ascend, BF16 or performance test.
"""

import argparse
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import numpy as np
import torch
import torch.multiprocessing as mp

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.training.trainer import train
from test_scene_training import SceneData
from test_training_resume import TinyModel


class TracedSceneData(SceneData):
    def __init__(self, **kwargs):
        self.training_split = kwargs.get("split") == "train"
        super().__init__(**kwargs)

    def __getitem__(self, index):
        if self.training_split:
            rank = int(os.environ["RANK"])
            if os.environ.get("FVTR_TEST_FAIL_DATA") == "1" and rank == 1:
                raise ValueError("Injected rank-one DataLoader geometry failure")
            sample, views = index if isinstance(index, tuple) else (index, self.views)
            with (Path(os.environ["FVTR_TEST_TRACE"]) / f"rank{rank}.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(json.dumps(dict(sample_index=sample, views=views)) + "\n")
        return super().__getitem__(index)


def configuration(root, name, resume=False):
    return dict(
        model=dict(
            name="test-only",
            encoder_checkpoint=str(root / "input.pt"),
            omega_checkpoint=str(root / "input.pt"),
        ),
        data=dict(
            manifest="unused",
            resolution=[16, 16],
            views=2,
            view_counts=[2, 4, 8, 16],
            seed=42,
            max_stride=1,
            backend="local",
            io_retries=3,
        ),
        evaluation=dict(
            at_start=True,
            scene_preview=False,
            pose_selection=dict(
                metric="camera_relative_rotation_deg", max_depth_absrel=10.0
            ),
            additional=[dict(name="8v", views=8, windows="fixed-8", every=2)],
        ),
        train=dict(
            seed=42,
            steps=4,
            warmup_steps=1,
            learning_rate=0.01,
            weight_decay=0.0,
            accumulation_steps=2,
            scenes_per_rank=1,
            workers=0,
            bf16=False,
            gradient_clip=1.0,
            save_every=2,
            eval_every=2,
            loss_weights=dict(depth=1, camera=1, gradient=0.1, point=0.5),
            pose_metrics=True,
            sample_offset=120000,
            parameter_groups=[
                dict(
                    name="tiny",
                    prefixes=["value"],
                    learning_rate=0.01,
                    expected_parameters=1,
                )
            ],
        ),
        longrun=dict(
            version=1,
            local_keep_last=2,
            minimum_free_gib=0,
            publication_timeout_seconds=60,
            max_device_memory_fraction=0.85,
        ),
        runtime=dict(
            device="cpu",
            output_dir=str(root / name),
            destinations=[str(root / (name + "-a")), str(root / (name + "-b"))],
            require_dual_write=True,
            sync_seconds=60,
            resume=resume,
        ),
    )


def worker(rank, root_text, phase, port):
    root = Path(root_text)
    name = "split" if phase in ("paused", "resumed") else phase
    trace = root / (name + "-trace")
    trace.mkdir(exist_ok=True)
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        USE_LIBUV="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TORCHELASTIC_RESTART_COUNT="0",
        FVTR_TEST_TRACE=str(trace),
        FVTR_TEST_FAIL_DATA="1" if phase == "fault" else "0",
    )
    torch.set_num_threads(1)
    result = dict(rank=rank, phase=phase)
    stdout = root / f"{phase}-rank{rank}.log"
    with stdout.open("w", encoding="utf-8") as log:
        import contextlib

        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                with (
                    patch("fvtr.training.trainer.create_dataset", TracedSceneData),
                    patch("fvtr.training.trainer.build_model", lambda cfg: TinyModel()),
                ):
                    train(
                        configuration(root, name, resume=phase == "resumed"),
                        stop_after=2 if phase == "paused" else 0,
                    )
                result["status"] = "completed"
            except Exception as exc:
                traceback.print_exc()
                result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    atomic_json(root / f"{phase}-rank{rank}.json", result)


def run_phase(root, phase, deadline):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    context = mp.spawn(worker, args=(str(root), phase, port), nprocs=2, join=False)
    try:
        while any(process.is_alive() for process in context.processes):
            if time.monotonic() >= deadline:
                raise TimeoutError("Distributed longrun check exceeded total timeout")
            for process in context.processes:
                process.join(timeout=0.1)
        context.join()
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
    rows = [
        json.loads((root / f"{phase}-rank{rank}.json").read_text()) for rank in range(2)
    ]
    expected = "failed" if phase == "fault" else "completed"
    if any(row["status"] != expected for row in rows):
        raise AssertionError(rows)
    if phase == "fault" and any(
        "Injected rank-one" not in row["error"] for row in rows
    ):
        raise AssertionError(rows)
    print(json.dumps(dict(phase=phase, ranks=rows)), flush=True)
    return rows


def identical(first, second, path="state"):
    if isinstance(first, torch.Tensor):
        torch.testing.assert_close(first, second, rtol=0, atol=0, msg=path)
    elif isinstance(first, np.ndarray):
        if first.dtype != second.dtype or not np.array_equal(first, second):
            raise AssertionError(path)
    elif isinstance(first, dict):
        if first.keys() != second.keys():
            raise AssertionError(path)
        for key in first:
            identical(first[key], second[key], f"{path}.{key}")
    elif isinstance(first, (tuple, list)):
        if type(first) is not type(second) or len(first) != len(second):
            raise AssertionError(path)
        for index, (a, b) in enumerate(zip(first, second)):
            identical(a, b, f"{path}[{index}]")
    elif first != second:
        raise AssertionError(f"{path}: {first!r} != {second!r}")


def checkpoint(root, name):
    pointer = json.loads((root / name / "latest.json").read_text())
    payload = root / name / pointer["path"]
    if sha256(payload) != pointer["sha256"]:
        raise AssertionError("Checkpoint checksum differs")
    return pointer, torch.load(str(payload), weights_only=False, map_location="cpu")


def verify(root, paused_pointer):
    _, full = checkpoint(root, "full")
    pointer, resumed = checkpoint(root, "split")
    keys = (
        "model",
        "optimizer",
        "scheduler",
        "rng_by_rank",
        "consumed_samples",
        "consumed_microbatches",
        "contract_sha256",
        "trainability_sha256",
        "best",
        "best_pose",
    )
    for key in keys:
        identical(full[key], resumed[key], key)
    if resumed["step"] != 4 or resumed["consumed_samples"] != 120016:
        raise AssertionError("Wrong final step/sample counters")
    if resumed["contract"]["schema"] != "fvtr-training-v7":
        raise AssertionError("Wrong longrun contract")
    for rank in range(2):
        identical(
            (root / "full-trace" / f"rank{rank}.jsonl").read_text().splitlines(),
            (root / "split-trace" / f"rank{rank}.jsonl").read_text().splitlines(),
            f"consumed rank {rank} sample stream",
        )
    receipts = []
    for rank in range(2):
        local = root / "split" if rank == 0 else root / "split/workers/rank1"
        receipt = json.loads((local / "resume_receipt.json").read_text())
        if (
            receipt["checkpoint_sha256"] != paused_pointer["sha256"]
            or receipt["step"] != 2
        ):
            raise AssertionError("Ranks did not restore the pinned step-two checkpoint")
        receipts.append(receipt)
        for suffix in ("-a", "-b"):
            dest = root / ("split" + suffix)
            if rank:
                dest /= "workers/rank1"
            status = json.loads((dest / "publication_status.json").read_text())
            rank_status = json.loads((dest / "rank_status.json").read_text())
            if status["status"] != "synced" or rank_status["status"] != "complete":
                raise AssertionError("Incomplete rank publication")
    if receipts[0]["source"] != receipts[1]["source"]:
        raise AssertionError("Node workers did not share the staged checkpoint")
    cache = root / "split/.checkpoint-cache"
    cached = list(cache.glob("*.pt"))
    if len(cached) != 1 or cached[0].name != paused_pointer["sha256"] + ".pt":
        raise AssertionError("Unexpected shared checkpoint cache")
    for suffix in ("-a", "-b"):
        dest = root / ("split" + suffix)
        identical(json.loads((dest / "latest.json").read_text()), pointer)
        if sha256(dest / pointer["path"]) != pointer["sha256"]:
            raise AssertionError("Destination payload SHA differs")
    return dict(
        exact_state_keys=list(keys),
        consumed_samples=resumed["consumed_samples"],
        restored_checkpoint_sha256=paused_pointer["sha256"],
        final_checkpoint_sha256=pointer["sha256"],
        ranks=2,
        shared_cache_files=len(cached),
        dual_rank_publications=4,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "input.pt").write_bytes(b"test-only fake dependency identity")
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    start = time.monotonic()
    deadline = start + args.timeout
    report = dict(status="failed", device="cpu", backend="gloo", real_model=False)
    try:
        run_phase(root, "full", deadline)
        run_phase(root, "paused", deadline)
        paused_pointer, _ = checkpoint(root, "split")
        run_phase(root, "resumed", deadline)
        report.update(verify(root, paused_pointer))
        report["failure_propagation"] = run_phase(root, "fault", deadline)
        report["status"] = "passed"
    finally:
        report["seconds"] = time.monotonic() - start
        atomic_json(root / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
