"""Exercise the real trainer with a tiny test-only differentiable model."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import Dataset
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from fvtr.training.trainer import train


class TinyData(Dataset):
    fingerprint = "fixed-test-manifest"

    def __init__(self, **kwargs):
        pass

    def __len__(self):
        return 100000

    def __getitem__(self, index):
        rng = torch.Generator().manual_seed(index)
        return dict(
            images=torch.rand(2, 3, 16, 16, generator=rng),
            depth=torch.ones(2, 16, 16) * 2,
            valid=torch.ones(2, 16, 16, dtype=torch.bool),
            intrinsics=torch.tensor(
                [[10.0, 0, 8.0], [0, 10.0, 8.0], [0, 0, 1.0]]
            ).repeat(2, 1, 1),
            camera_to_world=torch.eye(4).repeat(2, 1, 1),
            scene_id="test_scene",
            frame_ids=["a", "b"],
            reference_index=0,
            bytes_read=10,
        )


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.tensor(0.3))
        self.dropout = nn.Dropout(0.25)

    def forward(self, images):
        b, v, _, h, w = images.shape
        depth = (
            torch.nn.functional.softplus(
                self.dropout(torch.ones(b, v, h, w)) * self.value
            )
            + 0.2
        )
        pose = torch.zeros(b, v, 9)
        pose[..., 6] = 1
        pose[..., 7:] = 1.35
        pose = pose + self.value * 0
        k = torch.tensor([[10.0, 0, 8.0], [0, 10.0, 8.0], [0, 0, 1.0]]).repeat(
            b, v, 1, 1
        )
        return dict(
            depth=depth,
            pose_enc=pose,
            extrinsics=torch.eye(3, 4).repeat(b, v, 1, 1),
            intrinsics=k,
            patch_tokens_per_view=1,
        )


class ResumeTest(unittest.TestCase):
    def test_exact_rng_optimizer_scheduler_and_history_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root / "input.pt"
            weights.write_bytes(b"test-only-placeholder")

            def config(name):
                return dict(
                    model=dict(
                        name="test-only",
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
                        loss_weights={"depth": 1.0, "camera": 1.0, "gradient": 0.1},
                    ),
                    runtime=dict(
                        device="cpu",
                        output_dir=str(root / name),
                        destinations=[
                            str(root / (name + "-a")),
                            str(root / (name + "-b")),
                        ],
                        require_dual_write=True,
                        sync_seconds=60,
                        resume=False,
                    ),
                )

            with (
                patch("fvtr.training.trainer.create_dataset", TinyData),
                patch("fvtr.training.trainer.build_model", lambda cfg: TinyModel()),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
            ):
                full = config("full")
                train(full)
                split = config("split")
                train(split, stop_after=2)
                split["runtime"]["resume"] = True
                train(split)

            def checkpoint(name):
                p = json.loads((root / name / "latest.json").read_text())
                return torch.load(root / name / p["path"], weights_only=False)

            a, b = checkpoint("full"), checkpoint("split")
            self.assertEqual(a["step"], 4)
            self.assertEqual(b["consumed_microbatches"], 8)
            for key in a["model"]:
                torch.testing.assert_close(
                    a["model"][key], b["model"][key], rtol=0, atol=0
                )
            torch.testing.assert_close(
                a["rng_by_rank"][0]["torch"], b["rng_by_rank"][0]["torch"]
            )
            self.assertEqual(a["scheduler"], b["scheduler"])
            rows = [
                json.loads(x)
                for x in (root / "split/metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [r["step"] for r in rows if r["phase"] == "train"], [1, 2, 3, 4]
            )
            for row in rows:
                if row["phase"] != "train":
                    self.assertNotIn("DI_throughput", row)
                    continue
                # Two accumulated microbatches, each with two views and one token.
                self.assertEqual(row["patch_tokens_per_step_per_rank"], 4)
                self.assertAlmostEqual(row["DI_throughput"] * row["seconds"], 4)
                self.assertEqual(row["DI_throughput_unit"], "tokens/s/cpu")
                self.assertEqual(row["DI_token_basis"], "encoder_patch_tokens")
                self.assertAlmostEqual(
                    row["global_images_per_second"] * row["seconds"], 4
                )
            self.assertEqual(stdout.getvalue().count("DI_throughput: "), 8)
            self.assertRegex(
                stdout.getvalue(), r"step=4 DI_throughput: \d+\.\d{2} tokens/s/cpu"
            )
            events = EventAccumulator(str(root / "full/tb")).Reload()
            self.assertEqual(
                [event.step for event in events.Scalars("DI_throughput")],
                [1, 2, 3, 4],
            )
            for destination in ("split-a", "split-b"):
                self.assertEqual(
                    (root / destination / "metrics.jsonl").read_text(),
                    (root / "split/metrics.jsonl").read_text(),
                )
                self.assertIn(
                    "DI_throughput (tokens/s/cpu)",
                    (root / destination / "dashboard.html").read_text(encoding="utf-8"),
                )
            self.assertTrue((root / "split-a/dashboard.html").is_file())
            self.assertTrue((root / "split-b/final.json").is_file())
            self.assertEqual(len(list((root / "full/checkpoints").glob("*.pt"))), 2)
            self.assertEqual(len(list((root / "split/checkpoints").glob("*.pt"))), 2)
            self.assertEqual(
                json.loads((root / "full/final.json").read_text()),
                json.loads((root / "full/latest.json").read_text()),
            )


if __name__ == "__main__":
    unittest.main()
