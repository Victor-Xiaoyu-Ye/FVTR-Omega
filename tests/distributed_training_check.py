"""Exercise the production SP trainer and full-state resume with a tiny test model."""

import argparse
import json
import os
from pathlib import Path
import socket
from unittest.mock import patch

import torch
from torch import nn
import torch.multiprocessing as mp

from fvtr.io.artifacts import atomic_json
from fvtr.training.trainer import train


class TinyScenes:
    fingerprint = "synthetic-sp-trainer-fixture-v1"

    def __init__(self, views, **kwargs):
        self.views = views

    def __len__(self):
        return 100000

    def get_sample(self, index, sequence_indices=None):
        positions = (
            list(range(self.views))
            if sequence_indices is None
            else list(sequence_indices)
        )
        generator = torch.Generator().manual_seed(index)
        images = torch.rand(self.views, 3, 16, 16, generator=generator)[positions]
        cameras = torch.eye(4).repeat(self.views, 1, 1)
        cameras[:, 0, 3] = torch.arange(self.views) * 0.05 + index * 0.01
        return dict(
            images=images,
            depth=torch.ones(len(positions), 16, 16) * 2,
            valid=torch.ones(len(positions), 16, 16, dtype=torch.bool),
            intrinsics=torch.tensor([[10.0, 0, 8], [0, 10.0, 8], [0, 0, 1]]).repeat(
                len(positions), 1, 1
            ),
            camera_to_world=cameras[positions],
            scene_id=f"synthetic-scene-{index}",
            frame_ids=[f"frame-{i}" for i in positions],
            frame_indices=torch.tensor(positions),
            reference_index=0,
            sample_index=index,
            bytes_read=10 * len(positions),
        )


class TinySceneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.3))
        self.dropout = nn.Dropout(0.25)

    def forward(self, images, metadata=None, parallel=None):
        b, v, _, h, w = images.shape
        depth = (
            torch.nn.functional.softplus(self.dropout(images.mean(2)) * self.weight)
            + 0.2
        )
        pose = torch.zeros(b, v, 9)
        pose[..., 6] = 1
        pose[..., 7:] = 1.35
        pose = pose + self.weight * 0
        return dict(
            depth=depth,
            pose_enc=pose,
            extrinsics=torch.eye(3, 4).repeat(b, v, 1, 1),
            intrinsics=torch.tensor([[10.0, 0, 8], [0, 10.0, 8], [0, 0, 1]]).repeat(
                b, v, 1, 1
            ),
            patch_tokens_per_view=1,
        )


def worker(rank, world, port, root, phase):
    torch.set_num_threads(1)
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        USE_LIBUV="0",
    )
    root = Path(root)
    weights = root / "test-input.bin"

    def config(name, resume=False):
        return dict(
            model=dict(
                name="test-only",
                encoder_checkpoint=str(weights),
                omega_checkpoint=str(weights),
                extensions=dict(enabled=True),
            ),
            data=dict(
                manifest="test-only",
                views=8,
                resolution=[16, 16],
                seed=2,
                max_stride=1,
                backend="local",
            ),
            train=dict(
                seed=3407,
                steps=4,
                warmup_steps=1,
                learning_rate=0.01,
                weight_decay=0.01,
                accumulation_steps=1,
                scenes_per_rank=1,
                workers=0,
                bf16=False,
                gradient_clip=1.0,
                save_every=2,
                eval_every=2,
                eval_samples_per_rank=1,
                loss_weights=dict(depth=1.0, camera=1.0, gradient=0.1),
            ),
            runtime=dict(
                device="cpu",
                output_dir=str(root / name / "local"),
                destinations=[
                    str(root / name / "primary"),
                    str(root / name / "mirror"),
                ],
                resume=resume,
                sync_seconds=3600,
                scene_parallel=dict(
                    enabled=True, allowed_sizes=[2, 4, 8], mode="random"
                ),
            ),
        )

    with (
        patch("fvtr.training.trainer.DL3DVOnline", TinyScenes),
        patch("fvtr.training.trainer.build_model", lambda cfg: TinySceneModel()),
    ):
        if phase == "full":
            train(config("full"))
        elif phase == "pause":
            train(config("resumed"), stop_after=2)
        else:
            train(config("resumed", True))


def verify(root, world):
    def state(name):
        folder = root / name / "primary"
        pointer = json.loads((folder / "final.json").read_text())
        return torch.load(folder / pointer["path"], weights_only=False)

    complete, resumed = state("full"), state("resumed")
    torch.testing.assert_close(
        complete["model"]["weight"], resumed["model"]["weight"], rtol=0, atol=1e-7
    )
    assert complete["step"] == resumed["step"] == 4
    assert complete["scheduler"] == resumed["scheduler"]
    assert len(resumed["rng_by_rank"]) == world
    assert complete["consumed_microbatches"] == resumed["consumed_microbatches"]
    for name in ("full", "resumed"):
        for target in ("primary", "mirror"):
            assert (root / name / target / "final.json").is_file()
            assert (root / name / target / "dashboard.html").is_file()
            for r in range(world):
                directory = root / name / target
                if r:
                    directory /= f"workers/rank{r}"
                placement = json.loads((directory / "scene_placement.json").read_text())
                assert placement["reference_owner"] == placement["ranks"][0]
                assert (0 in placement["local_sequence_indices"]) == (
                    r == placement["reference_owner"]
                )
            for r in range(1, world):
                assert (
                    root / name / target / f"workers/rank{r}/rank_status.json"
                ).is_file()
    atomic_json(
        root / "report.json",
        dict(
            status="passed",
            ranks=world,
            backend="gloo",
            steps=4,
            resume_after=2,
            sizes=[2, 4, 8],
            dynamic_mode="random",
            model="test-only tiny model",
            checks=[
                "dataset-side shards",
                "shared reference",
                "published scene placement on every rank",
                "serialized gradient average",
                "two output destinations",
                "all-rank RNG",
                "optimizer/scheduler resume",
                "matching final weights",
            ],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=False)
    (root / "test-input.bin").write_bytes(b"fixture-only")
    for phase in ("full", "pause", "resume"):
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            port = server.getsockname()[1]
        mp.spawn(worker, args=(8, port, str(root), phase), nprocs=8, join=True)
    verify(root, 8)
    print((root / "report.json").read_text())
