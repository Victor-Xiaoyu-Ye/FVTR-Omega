"""Mixed-frame sampling, scene geometry gradients and exact stage initialization."""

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
from torch.utils.data import DataLoader
from safetensors.torch import load_file, save_file

from fvtr.data.dl3dv import DL3DVOnline
from fvtr.data.view_schedule import views_for_update
from fvtr.geometry import normalize_targets
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.losses import reconstruction_loss, scene_points
from fvtr.models.stage_initialization import (
    export_stage,
    initialize_stage,
    stage_tensor_names,
)
from fvtr.training.trainer import IndexedBatches, train
from test_training_resume import TinyData, TinyModel
from test_geometry_sampling import manifest
from vggt_omega.utils.pose_enc import extri_intri_to_pose_encoding


class SceneData(TinyData):
    def __init__(self, **kwargs):
        self.views = kwargs.get("views", 2)
        self.resolution = kwargs.get("resolution", [16, 16])
        self.windows = (
            [dict(scene_id="test_scene")] * 2 if kwargs.get("split") == "val" else None
        )
        self.window_fingerprint = f"fixed-{self.views}" if self.windows else None

    def __len__(self):
        return 2 if self.windows else 100000

    def __getitem__(self, index):
        index, views = index if isinstance(index, tuple) else (index, self.views)
        base = super().__getitem__(index)
        for key in ("images", "depth", "valid", "intrinsics", "camera_to_world"):
            base[key] = base[key][:1].repeat(views, *([1] * (base[key].ndim - 1)))
        base["frame_ids"] = [f"frame-{i}" for i in range(views)]
        base["camera_to_world"][:, 0, 3] = torch.arange(views) * 0.1
        return base


class SceneProbe(DL3DVOnline):
    def _load_window(self, scene, ids, index):
        sample = SceneData()[(index, len(ids))]
        sample.update(
            scene_id=scene["id"],
            frame_ids=[scene["frames"][i] for i in ids],
            sample_index=index,
        )
        return sample


def partial_fixture():
    model = nn.Module()
    model.encoder = nn.Linear(1, 1)
    model.adapter = nn.Linear(1, 1)
    model.backend = nn.Module()
    model.backend.aggregator = nn.Module()
    for stack in ("frame_blocks", "inter_frame_blocks"):
        setattr(
            model.backend.aggregator,
            stack,
            nn.ModuleList([nn.Linear(1, 1) for _ in range(24)]),
        )
    model.backend.camera_head = nn.Module()
    camera = model.backend.camera_head
    camera.trunk = nn.ModuleList([nn.Linear(1, 1) for _ in range(4)])
    for name in ("camera_branch", "token_norm", "trunk_norm"):
        setattr(camera, name, nn.Linear(1, 1))
    model.backend.dense_head = nn.Linear(1, 1)
    config = dict(
        freeze_encoder=True,
        freeze_backend=False,
        partial_unfreeze=dict(aggregator_last_pairs=4, camera_last_blocks=1),
    )
    return model, config


class SceneTrainingTest(unittest.TestCase):
    def test_rank_accumulation_resume_and_worker_view_identity(self):
        arguments = dict(
            start=0,
            total=12,
            batch=1,
            world=3,
            sample_offset=120000,
            view_counts=[2, 4, 8, 16],
            view_seed=3407,
            accumulation_steps=2,
        )
        ranks = [list(IndexedBatches(rank=r, **arguments)) for r in range(3)]
        for micro in range(12):
            self.assertEqual(
                {r[micro][0][1] for r in ranks},
                {views_for_update(micro // 2, [2, 4, 8, 16], 3407)},
            )
            self.assertEqual(len({r[micro][0][0] for r in ranks}), 3)
        self.assertEqual([ranks[0][i][0][1] for i in (0, 2, 4, 6)], [2, 4, 8, 16])
        self.assertEqual(
            list(IndexedBatches(rank=1, **dict(arguments, start=4))), ranks[1][4:]
        )
        with tempfile.TemporaryDirectory() as temp:
            dataset = SceneProbe(
                manifest(Path(temp)), "train", view_counts=[2, 4, 8, 16]
            )
            results = []
            for workers in (0, 2):
                loader = DataLoader(
                    dataset,
                    batch_sampler=IndexedBatches(rank=0, **arguments),
                    num_workers=workers,
                )
                results.append(
                    [
                        (
                            row["images"].shape[1],
                            row["frame_ids"],
                            row["sample_index"].tolist(),
                        )
                        for row in loader
                    ]
                )
            self.assertEqual(*results)
            with self.assertRaisesRegex(ValueError, "requires"):
                dataset[0]
            with self.assertRaisesRegex(ValueError, "training-only"):
                SceneProbe(manifest(Path(temp)), "val", view_counts=[2, 8])

    def test_scene_loss_uses_predicted_cameras_and_backpropagates_to_depth_pose_intrinsics(
        self,
    ):
        batch = torch.utils.data.default_collate([SceneData(views=8)[0]])
        target = normalize_targets(batch)
        pose = extri_intri_to_pose_encoding(
            target["extrinsics"], target["intrinsics"], (16, 16)
        )
        predicted = dict(
            depth=target["depth"].clone(),
            extrinsics=target["extrinsics"].clone(),
            intrinsics=target["intrinsics"].clone(),
            pose_enc=pose,
        )
        loss, metrics, _ = reconstruction_loss(
            predicted, batch, dict(depth=0, camera=0, gradient=0, point=1)
        )
        self.assertLess(loss.item(), 1e-6)
        torch.testing.assert_close(
            scene_points(
                predicted["depth"], predicted["extrinsics"], predicted["intrinsics"]
            ),
            target["points"],
        )
        predicted["depth"] = (target["depth"] + 0.03).requires_grad_()
        predicted["extrinsics"][..., 0, 3] += 0.1
        predicted["extrinsics"].requires_grad_()
        predicted["intrinsics"].requires_grad_()
        loss, metrics, _ = reconstruction_loss(
            predicted, batch, dict(depth=0, camera=0, gradient=0, point=1)
        )
        loss.backward()
        self.assertGreater(metrics["scene_point_l2"], 0)
        for key in ("depth", "extrinsics", "intrinsics"):
            self.assertTrue(torch.isfinite(predicted[key].grad).all())
            self.assertGreater(predicted[key].grad.abs().sum(), 0)

    def test_stage_export_restores_all_changed_tensors_and_preserves_frozen_base(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, config = partial_fixture()
            source = copy.deepcopy(base)
            names = stage_tensor_names(source.state_dict(), config)
            with torch.no_grad():
                for name, tensor in source.state_dict().items():
                    if name in names:
                        tensor.add_(3)
            weights = root / "base.pt"
            weights.write_bytes(b"test base identity")
            hashes = dict(encoder_sha256=sha256(weights), omega_sha256=sha256(weights))
            pointer = dict(step=2000, contract_sha256="contract", sha256="source")
            state = dict(
                step=2000,
                contract_sha256="contract",
                consumed_microbatches=2000,
                consumed_samples=120000,
                model=source.state_dict(),
                contract=dict(
                    model=config,
                    **hashes,
                    train=dict(sample_offset=72000, scenes_per_rank=1),
                    world_size=24,
                ),
            )
            metadata = export_stage(state, pointer, "own-run", root / "export")
            self.assertEqual(metadata["source_consumed_samples"], 120000)
            self.assertEqual(metadata["tensor_names"], names)
            initialize_stage(base, root / "export/stage.json", {}, hashes)
            for name, tensor in base.state_dict().items():
                torch.testing.assert_close(
                    tensor, source.state_dict()[name], rtol=0, atol=0
                )
            payload = load_file(str(root / "export/stage.safetensors"))
            del payload[names[-1]]
            save_file(payload, str(root / "export/stage.safetensors"))
            metadata["sha256"] = sha256(root / "export/stage.safetensors")
            atomic_json(root / "export/stage.json", metadata)
            with self.assertRaisesRegex(ValueError, "tensor set"):
                initialize_stage(base, root / "export/stage.json", {}, hashes)

    def test_real_trainer_mixed_views_point_loss_extra_eval_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights = root / "input.pt"
            weights.write_bytes(b"test-only")

            def config(name):
                return dict(
                    model=dict(
                        name="test",
                        encoder_checkpoint=str(weights),
                        omega_checkpoint=str(weights),
                    ),
                    data=dict(
                        manifest="unused",
                        resolution=[16, 16],
                        views=2,
                        view_counts=[2, 4, 8, 16],
                        seed=42,
                        max_stride=1,
                        backend="local",
                    ),
                    evaluation=dict(
                        at_start=True,
                        scene_preview=True,
                        additional=[
                            dict(name="8v", views=8, windows="fixed-8", every=2)
                        ],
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
                        loss_weights=dict(
                            depth=1.0, camera=1.0, gradient=0.1, point=0.5
                        ),
                        pose_metrics=True,
                        sample_offset=120000,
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
                patch("fvtr.training.trainer.create_dataset", SceneData),
                patch("fvtr.training.trainer.build_model", lambda cfg: TinyModel()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train(config("full"))
                split = config("split")
                train(split, stop_after=2)
                split["runtime"]["resume"] = True
                train(split)
                bad = copy.deepcopy(split)
                bad["data"]["view_counts"] = [2, 8]
                with self.assertRaisesRegex(
                    (ValueError, IOError), "contract|artifact|candidate"
                ):
                    train(bad)

            def state(name):
                pointer = json.loads((root / name / "latest.json").read_text())
                return torch.load(root / name / pointer["path"], weights_only=False)

            a, b = state("full"), state("split")
            self.assertEqual(a["contract"]["schema"], "fvtr-training-v5")
            self.assertEqual(b["consumed_samples"], 120008)
            for key in a["model"]:
                torch.testing.assert_close(
                    a["model"][key], b["model"][key], atol=0, rtol=0
                )
            self.assertEqual(a["scheduler"], b["scheduler"])
            rows = [
                json.loads(x)
                for x in (root / "full/metrics.jsonl").read_text().splitlines()
            ]
            train_rows = [r for r in rows if r["phase"] == "train"]
            self.assertEqual([r["views_per_scene"] for r in train_rows], [2, 4, 8, 16])
            for row in train_rows:
                self.assertAlmostEqual(
                    row["DI_throughput"] * row["seconds"], 2 * row["views_per_scene"]
                )
                self.assertIn("scene_point_l2", row)
            self.assertEqual(
                [r["step"] for r in rows if r["phase"] == "val_8v"], [0, 2, 4]
            )
            import numpy as np

            with np.load(
                root / "full/samples/8v/step_00000004/geometry.npz"
            ) as geometry:
                self.assertEqual(geometry["depth"].shape[0], 8)
                self.assertEqual(geometry["extrinsics"].shape[0], 8)
            for destination in ("full-a", "full-b"):
                self.assertTrue(
                    (
                        root
                        / destination
                        / "samples/8v/step_00000004/predicted_scene.ply"
                    ).exists()
                )
                self.assertIn(
                    "val_8v",
                    (root / destination / "dashboard.html").read_text(encoding="utf-8"),
                )


if __name__ == "__main__":
    unittest.main()
