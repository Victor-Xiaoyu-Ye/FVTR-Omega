"""Actual trainer: owner-only reads, SP loss, DDP accumulation and exact resume."""

import copy
import json
import os
from pathlib import Path
import socket
import time
from unittest.mock import patch

import torch
import torch.multiprocessing as mp
from test_capacity_preflight import TinySPModel
from test_training_resume import TinyData

from fvtr.training.trainer import train


class OwnerData(TinyData):
    frame_partition = None

    def __getitem__(self, index):
        row = super().__getitem__(index)
        if self.frame_partition is not None:
            rank, size = self.frame_partition
            assert size == 2
            row["global_frame_ids"] = row["frame_ids"]
            row["frame_ids"] = row["frame_ids"][rank : rank + 1]
            row["reader_frame_partition"] = torch.tensor([rank, size])
            for key in ("images", "depth", "valid", "intrinsics", "camera_to_world"):
                row[key] = row[key][rank : rank + 1]
            row["bytes_read"] //= size
        return row


class OwnerModel(TinySPModel):
    def forward(self, images):
        # Training receives one owner frame, SP1 evaluation receives both.
        assert images.shape[1] == (1 if self.scene_parallel is not None else 2)
        return super().forward(images)


def _worker(rank, config, port, name, stop_after, resume):
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        USE_LIBUV="0",
    )
    torch.set_num_threads(1)
    with (
        patch("fvtr.training.trainer.create_dataset", OwnerData),
        patch("fvtr.training.trainer.build_model", lambda cfg: OwnerModel()),
    ):
        root = Path(config["runtime"]["output_dir"])
        cfg = copy.deepcopy(config)
        cfg["runtime"].update(
            output_dir=str(root / name),
            resume=resume,
            destinations=[str(root / (name + "-a")), str(root / (name + "-b"))],
        )
        train(cfg, stop_after)


def test_owner_only_sp_trainer_exact_resume(tmp_path):
    weights = tmp_path / "input.pt"
    weights.write_bytes(b"test-only-placeholder")
    config = dict(
        model=dict(
            name="test-only",
            scene_parallel_size=2,
            encoder_checkpoint=str(weights),
            omega_checkpoint=str(weights),
        ),
        data=dict(
            manifest="unused",
            resolution=[16, 16],
            views=2,
            seed=42,
            max_stride=1,
            backend="local",
        ),
        evaluation=dict(execution="replicated_sp1"),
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
            eval_samples_per_rank=1,
            ddp_gradient_as_bucket_view=True,
            release_gradients_after_step=True,
            loss_weights=dict(depth=1.0, camera=1.0, gradient=0.1),
        ),
        runtime=dict(
            device="cpu",
            output_dir=str(tmp_path),
            require_dual_write=True,
            sync_seconds=60,
            resume=False,
        ),
    )
    # Like the launcher, each pilot/resume is a fresh distributed process group.
    for name, stop_after, resume in (
        ("full", 0, False),
        ("split", 2, False),
        ("split", 0, True),
    ):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        context = mp.spawn(
            _worker, args=(config, port, name, stop_after, resume), nprocs=2, join=False
        )
        deadline = time.monotonic() + 90
        try:
            while not context.join(timeout=1):
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"SP trainer did not finish: {name}, resume={resume}"
                    )
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=3)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=3)

    def checkpoint(name):
        pointer = json.loads((tmp_path / name / "latest.json").read_text())
        return torch.load(tmp_path / name / pointer["path"], weights_only=False)

    full, resumed = checkpoint("full"), checkpoint("split")
    for key in ("model", "optimizer", "scheduler", "consumed_microbatches"):
        torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
    assert resumed["step"] == 4 and resumed["consumed_microbatches"] == 8
    assert len(resumed["rng_by_rank"]) == 2
    for rank in range(2):
        torch.testing.assert_close(
            full["rng_by_rank"][rank]["torch"],
            resumed["rng_by_rank"][rank]["torch"],
            rtol=0,
            atol=0,
        )
        relative = "" if rank == 0 else "workers/rank1/"
        execution = json.loads(
            (tmp_path / "split" / relative / "scene_execution.json").read_text()
        )
        assert execution["reference_owner_rank"] == 0
        assert execution["data_parallel_world"] == 1
        assert execution["scene_parallel_rank"] == rank
    rows = [
        json.loads(line)
        for line in (tmp_path / "split/metrics.jsonl").read_text().splitlines()
    ]
    updates = [row for row in rows if row["phase"] == "train"]
    assert [row["step"] for row in updates] == [1, 2, 3, 4]
    for row in updates:
        assert row["patch_tokens_per_step_per_rank"] == 2
        assert abs(row["global_images_per_second"] * row["seconds"] - 4) < 1e-5
    for suffix in ("a", "b"):
        assert (tmp_path / f"split-{suffix}/metrics.jsonl").read_bytes() == (
            tmp_path / "split/metrics.jsonl"
        ).read_bytes()
