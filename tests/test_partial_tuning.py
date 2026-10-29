"""Partial tuning selection, pose conventions and exact grouped-optimizer resume."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import yaml

from fvtr.losses import reconstruction_loss
from fvtr.models.trainability import configure_partial, partial_train_mode
from fvtr.pose_metrics import pose_diagnostics, quaternion_product, relative_pose
from fvtr.training.optimizer import build_optimizer, group_statistics
from fvtr.training.trainer import IndexedBatches, train
from test_training_resume import TinyData, TinyModel

ROOT = Path(__file__).resolve().parents[1]


class PartialTuningTest(unittest.TestCase):
    def test_real_omega_parameter_counts_and_modes(self):
        from fvtr.models.backend import TokenAggregator
        from vggt_omega.models.heads import CameraHead, DenseHead

        with torch.device("meta"):
            model = nn.Module()
            model.encoder = nn.Linear(1, 1)
            model.adapter = nn.Sequential(
                nn.LayerNorm(1536), nn.Linear(1536, 1024), nn.LayerNorm(1024)
            )
            model.backend = nn.Module()
            model.backend.aggregator = TokenAggregator()
            model.backend.camera_head = CameraHead(dim_in=2048)
            model.backend.dense_head = DenseHead(dim_in=2048, patch_size=16)
        model.freeze_encoder, model.freeze_backend = True, False
        for variant, count in (("partial_omega", 154845193), ("camera_only", 54056969)):
            cfg = yaml.safe_load(
                (ROOT / f"configs/dl3dv_{variant}_v7.yaml").read_text()
            )
            policy = cfg["model"]["partial_unfreeze"]
            configure_partial(model, policy)
            partial_train_mode(model, policy, True)
            _, audit = build_optimizer(model, cfg["train"])
            self.assertEqual(audit["trainable_parameters"], count)
            from fvtr.models.stage_initialization import stage_tensor_names

            exported = set(stage_tensor_names(model.state_dict(), cfg["model"]))
            buffers = set(dict(model.named_buffers()))
            trainable = {
                name for name, p in model.named_parameters() if p.requires_grad
            }
            self.assertEqual(exported - buffers, trainable)
            self.assertEqual(
                len(exported & buffers), 9 if variant == "partial_omega" else 1
            )
            for i, block in enumerate(model.backend.aggregator.frame_blocks):
                self.assertEqual(block.training, variant == "partial_omega" and i >= 20)
            self.assertFalse(model.backend.dense_head.training)
            self.assertFalse(model.backend.camera_head.trunk[2].training)
            self.assertTrue(model.backend.camera_head.trunk[3].training)
            self.assertFalse(model.backend.aggregator.camera_token.requires_grad)
            self.assertFalse(model.backend.aggregator.register_token.requires_grad)
            partial_train_mode(model, policy, False)
            self.assertFalse(any(m.training for m in model.backend.modules()))

    def test_frozen_operations_transmit_gradients_and_group_coverage_is_strict(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
        model[1].requires_grad_(False).eval()
        cfg = dict(
            weight_decay=0,
            parameter_groups=[
                dict(
                    name="front",
                    prefixes=["0."],
                    expected_parameters=6,
                    learning_rate=0.01,
                )
            ],
        )
        optimizer, _ = build_optimizer(model, cfg)
        frozen = model[1].weight.detach().clone()
        model(torch.ones(3, 2)).sum().backward()
        stats = group_statistics(optimizer)
        self.assertGreater(float(stats["gradient_norm_front"]), 0)
        optimizer.step()
        torch.testing.assert_close(frozen, model[1].weight, rtol=0, atol=0)
        cfg["parameter_groups"][0]["prefixes"] = ["missing."]
        with self.assertRaisesRegex(ValueError, "exactly one"):
            build_optimizer(model, cfg)

    def test_relative_pose_convention_and_metric_does_not_change_loss(self):
        q90 = torch.tensor([0.0, 0.0, 2**-0.5, 2**-0.5])
        target = torch.zeros(1, 2, 9)
        target[..., 6] = 1
        prediction = target.clone()
        prediction[:, 1, 3:7] = q90
        self.assertAlmostEqual(
            float(pose_diagnostics(prediction, target)["camera_relative_rotation_deg"]),
            90,
            places=4,
        )
        self.assertEqual(
            float(
                pose_diagnostics(prediction, target)["camera_reference_rotation_deg"]
            ),
            0,
        )
        prediction[..., 3:7] *= -1
        self.assertAlmostEqual(
            float(pose_diagnostics(prediction, target)["camera_relative_rotation_deg"]),
            90,
            places=4,
        )
        # All cameras undergo the same world rotation/translation; relative pose is invariant.
        prediction[:, 0, :3] = torch.tensor([1.0, 2.0, 0.0])
        prediction[:, 1, :3] = torch.tensor([3.0, 1.0, 0.0])
        rel, trans = relative_pose(prediction)
        from vggt_omega.utils.rotation import quat_to_mat

        transformed = prediction.clone()
        transformed[..., 3:7] = quaternion_product(prediction[..., 3:7], q90)
        transformed[..., :3] += torch.einsum(
            "bvij,j->bvi",
            quat_to_mat(prediction[..., 3:7]),
            torch.tensor([2.0, -3.0, 1.0]),
        )
        rel2, trans2 = relative_pose(transformed)
        torch.testing.assert_close(rel, rel2, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(trans, trans2, atol=1e-6, rtol=1e-6)
        model = TinyModel().eval()
        batch = torch.utils.data.default_collate([TinyData()[0]])
        a, _, _ = reconstruction_loss(model(batch["images"]), batch)
        ga = torch.autograd.grad(a, model.value)[0]
        b, metrics, _ = reconstruction_loss(
            model(batch["images"]), batch, pose_metrics=True
        )
        gb = torch.autograd.grad(b, model.value)[0]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(ga, gb, rtol=0, atol=0)
        self.assertIn("camera_fov_l1", metrics)

    def test_offset_partition_for_different_world_sizes(self):
        for world in (1, 8, 24):
            ids = [
                i
                for rank in range(world)
                for batch in IndexedBatches(0, 3, 2, rank, world, 72000)
                for i in batch
            ]
            self.assertEqual(sorted(ids), list(range(72000, 72000 + 3 * 2 * world)))
            remaining = [
                i
                for rank in range(world)
                for batch in IndexedBatches(1, 3, 2, rank, world, 72000)
                for i in batch
            ]
            self.assertEqual(
                sorted(remaining), list(range(72000 + 2 * world, 72000 + 6 * world))
            )

    def test_grouped_resume_aliases_depth_gate_and_sample_offset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weight = root / "weight"
            weight.write_bytes(b"test-only")
            cfg = dict(
                model=dict(
                    encoder_checkpoint=str(weight), omega_checkpoint=str(weight)
                ),
                data=dict(
                    resolution=[16, 16], views=2, seed=42, max_stride=1, backend="local"
                ),
                train=dict(
                    seed=42,
                    steps=4,
                    warmup_steps=1,
                    weight_decay=0,
                    accumulation_steps=2,
                    scenes_per_rank=1,
                    workers=0,
                    bf16=False,
                    gradient_clip=1,
                    save_every=2,
                    eval_every=2,
                    eval_samples_per_rank=1,
                    loss_weights=dict(depth=1, camera=1, gradient=0.1),
                    pose_metrics=True,
                    sample_offset=72000,
                    parameter_groups=[
                        dict(
                            name="adapter",
                            prefixes=["value"],
                            expected_parameters=1,
                            learning_rate=0.01,
                        )
                    ],
                ),
                evaluation=dict(
                    at_start=True,
                    pose_selection=dict(
                        metric="camera_relative_rotation_deg", max_depth_absrel=10
                    ),
                ),
                runtime=dict(
                    device="cpu", require_dual_write=True, sync_seconds=60, resume=False
                ),
            )

            def setup(name):
                c = copy.deepcopy(cfg)
                c["runtime"].update(
                    output_dir=str(root / name),
                    destinations=[str(root / (name + "a")), str(root / (name + "b"))],
                )
                return c

            def state(name):
                pointer = json.loads((root / name / "latest.json").read_text())
                return torch.load(root / name / pointer["path"], weights_only=False)

            with (
                patch("fvtr.training.trainer.create_dataset", TinyData),
                patch("fvtr.training.trainer.build_model", lambda cfg: TinyModel()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train(setup("full"))
                split = setup("split")
                train(split, stop_after=2)
                # A new cluster allocation has no local run files or best aliases.
                (root / "split").rename(root / "first-session")
                split["runtime"]["resume"] = True
                train(split)
                gated = setup("gated")
                gated["evaluation"]["pose_selection"]["max_depth_absrel"] = 0
                train(gated)
                split["train"]["sample_offset"] += 1
                with self.assertRaisesRegex(IOError, "refusing fresh"):
                    train(split)
            a, b = state("full"), state("split")
            torch.testing.assert_close(a["model"], b["model"], rtol=0, atol=0)
            torch.testing.assert_close(
                a["optimizer"]["state"], b["optimizer"]["state"], rtol=0, atol=0
            )
            self.assertEqual(
                a["optimizer"]["param_groups"], b["optimizer"]["param_groups"]
            )
            self.assertEqual(a["scheduler"], b["scheduler"])
            self.assertEqual(b["consumed_samples"], 72008)
            self.assertEqual(b["contract"]["schema"], "fvtr-training-v4")
            self.assertEqual(a["best_pose"], b["best_pose"])
            for alias in ("best_depth", "best_pose"):
                self.assertTrue((root / "splita" / (alias + ".json")).exists())
                self.assertTrue((root / "splitb" / (alias + ".json")).exists())
            self.assertFalse((root / "gated/best_pose.json").exists())
            rows = [json.loads(line) for line in b["metrics_history"].splitlines()]
            self.assertEqual(
                [r["step"] for r in rows if r["phase"] == "train"], [1, 2, 3, 4]
            )
            for row in rows:
                self.assertIn("camera_relative_translation_l1", row)
                if row["phase"] == "train":
                    self.assertIn("gradient_norm_adapter", row)
                    self.assertAlmostEqual(row["DI_throughput"] * row["seconds"], 4)


if __name__ == "__main__":
    unittest.main()
