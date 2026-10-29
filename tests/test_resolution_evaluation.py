"""Single/multiframe protocols, detail masks and durable new-stage gates."""

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from fvtr.io.artifacts import atomic_json
from fvtr.training.campaign import assess_metrics
from fvtr.training.depth_detail import detail_policy, detail_sums, detail_values
from fvtr.training.evaluation_specs import (
    config_for_evaluation,
    contract_evaluations,
    evaluation_specs,
)
from fvtr.training.evaluation_protocol import evaluation_protocol
from fvtr.training.evaluation import evaluate
from fvtr.training.runtime import Runtime
from fvtr.training.trainer import train
from fvtr.training.trainer import move
from test_longrun_training import contract as old_contract, rows as old_rows
from test_scene_training import SceneData
from test_training_resume import TinyModel
import test_run_completion
import test_reconstruction_comparison


def config(views=2):
    return dict(
        data=dict(views=views, resolution=[256, 448]),
        evaluation=dict(
            protocol_version=2,
            windows="primary.json",
            additional=[
                dict(name=f"{v}v", views=v, windows=f"{v}.json", every=1000)
                for v in (1, 2, 4, 8, 16)
                if v != views
            ],
        ),
        train=dict(
            pose_metrics=views > 1, eval_every=1000, loss_weights=dict(point=0.5)
        ),
    )


class ResolutionEvaluationTest(unittest.TestCase):
    def test_numeric_evaluation_and_saved_identity_cover_one_through_sixteen_views(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            for views in (1, 2, 4, 8, 16):
                with self.subTest(views=views):
                    root = Path(directory) / str(views)
                    publisher = SimpleNamespace(source=root, lock=threading.RLock())
                    runtime = Runtime("cpu")
                    model = TinyModel()
                    dataset = SceneData(split="val", views=views, resolution=[16, 16])
                    cfg = dict(
                        train=dict(
                            bf16=False,
                            pose_metrics=views >= 2,
                            loss_weights=dict(
                                depth=1.0, camera=1.0, gradient=0.1, point=0.5
                            ),
                        ),
                        evaluation=dict(
                            protocol_version=2,
                            label=f"{views}v",
                            detail_metrics=dict(log_edge_threshold=0.05),
                            synchronized_errors=True,
                        ),
                    )
                    metrics = evaluate(model, dataset, cfg, runtime, publisher, 3, move)
                    self.assertEqual(metrics["eval_views"], views)
                    self.assertEqual(
                        "camera_relative_rotation_deg" in metrics, views >= 2
                    )
                    report = json.loads(
                        (
                            root / "evaluations" / f"{views}v" / "step_00000003.json"
                        ).read_text()
                    )
                    self.assertEqual(len(report["samples"][0]["frame_ids"]), views)
                    self.assertGreater(metrics["depth_valid_neighbor_pairs"], 0)
                    self.assertTrue(model.training)

    def test_scene_frame_digest_matches_across_resolution_but_not_changed_frames(self):
        data = SimpleNamespace(
            fingerprint="manifest",
            window_fingerprint="lr-windows",
            views=2,
            resolution=[256, 448],
            min_valid_fraction=0.01,
            windows=[dict(scene_id="a", frame_ids=["0", "1"])],
        )

        class Fixed:
            def __len__(self):
                return len(self.windows)

        fixed = Fixed()
        fixed.__dict__.update(data.__dict__)
        low = evaluation_protocol(fixed, config(), "omega")
        fixed.resolution = [512, 896]
        fixed.window_fingerprint = "hr-windows"
        high = evaluation_protocol(fixed, config(), "omega")
        self.assertEqual(low["scene_frame_ids_sha256"], high["scene_frame_ids_sha256"])
        self.assertNotEqual(low["window_sha256"], high["window_sha256"])
        fixed.windows[0]["frame_ids"] = ["0", "2"]
        different = evaluation_protocol(fixed, config(), "omega")
        self.assertNotEqual(
            low["scene_frame_ids_sha256"], different["scene_frame_ids_sha256"]
        )

    def test_explicit_protocols_and_local_singleframe_pose_policy(self):
        cfg = config()
        specs = evaluation_specs(cfg)
        self.assertEqual(
            [s["phase"] for s in specs],
            ["val", "val_1v", "val_4v", "val_8v", "val_16v"],
        )
        single = config_for_evaluation(cfg, specs[1])
        self.assertFalse(single["train"]["pose_metrics"])
        self.assertTrue(cfg["train"]["pose_metrics"])
        for mutation in (
            lambda c: c["evaluation"]["additional"][0].update(name="../../1v"),
            lambda c: c["evaluation"]["additional"][0].update(name="2v", views=2),
            lambda c: c["evaluation"]["additional"][0].update(every=True),
            lambda c: c["data"].update(views=1),
        ):
            altered = copy.deepcopy(cfg)
            mutation(altered)
            with self.assertRaises(ValueError):
                evaluation_specs(altered)
        legacy = copy.deepcopy(cfg)
        legacy["evaluation"].pop("protocol_version")
        with self.assertRaisesRegex(ValueError, "8v"):
            evaluation_specs(legacy)

    def test_measurement_cadence_is_optional_without_weakening_training(self):
        cfg = config()
        for extra in cfg["evaluation"]["additional"]:
            extra.pop("every")
        original = copy.deepcopy(cfg)
        specs = evaluation_specs(cfg, scheduled=False)
        self.assertEqual([spec["every"] for spec in specs[1:]], [1, 1, 1, 1])
        self.assertEqual(cfg, original)
        with self.assertRaisesRegex(ValueError, "scheduled"):
            evaluation_specs(cfg)
        cfg["evaluation"]["additional"][0]["every"] = 0
        with self.assertRaisesRegex(ValueError, "scheduled"):
            evaluation_specs(cfg, scheduled=False)

    def test_detail_masks_exclude_invalid_borders_and_keep_empty_edges_unavailable(
        self,
    ):
        policy = detail_policy(dict(log_edge_threshold=0.05))
        gt = torch.tensor([[[[1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 2.0, 2.0]]]])
        valid = torch.ones_like(gt, dtype=torch.bool)
        target = dict(depth=gt, valid=valid)
        exact = detail_values(detail_sums(dict(depth=gt), target, policy))
        self.assertEqual(exact["depth_log_gradient_mae"], 0)
        self.assertEqual(exact["depth_edge_absrel"], 0)
        self.assertEqual(exact["depth_edge_pixels"], 4)
        self.assertEqual(exact["depth_valid_neighbor_pairs"], 10)
        blur = torch.full_like(gt, 1.5)
        blurred = detail_values(detail_sums(dict(depth=blur), target, policy))
        self.assertGreater(blurred["depth_log_gradient_mae"], 0)
        self.assertGreater(blurred["depth_edge_absrel"], 0)
        valid[..., 2:] = False
        masked = detail_values(detail_sums(dict(depth=blur), target, policy))
        self.assertEqual(masked["depth_edge_pixels"], 0)
        self.assertIsNone(masked["depth_edge_absrel"])
        valid.zero_()
        empty = detail_values(detail_sums(dict(depth=blur), target, policy))
        self.assertIsNone(empty["depth_log_gradient_mae"])
        self.assertEqual(empty["depth_valid_neighbor_pairs"], 0)

    def test_gate_uses_singleframe_and_declared_extra_without_inventing_pose(self):
        cfg = old_contract()
        cfg.update(schema="fvtr-training-v8", views=1, view_counts=[])
        cfg["train"].update(pose_metrics=False, loss_weights=dict(point=0.5))
        cfg["evaluation"] = dict(
            protocol_version=2, additional=[dict(name="2v", views=2)]
        )
        rows = old_rows(1000)
        for row in rows:
            row.pop("camera_relative_rotation_deg", None)
            if row["phase"] == "train":
                row["views_per_scene"] = 1
            elif row["phase"] == "val_8v":
                row["phase"] = "val_2v"
        result = assess_metrics(
            rows, 1000, cfg, [dict(estimated_checkpoint_bytes=10)], 1000
        )
        self.assertEqual(set(result["quality"]), {"val", "val_2v"})
        self.assertNotIn("camera_relative_rotation_deg", result["quality"]["val_2v"])
        rows[-1]["scene_point_l1"] = 1
        with self.assertRaisesRegex(ValueError, "val_2v/scene_point_l1"):
            assess_metrics(rows, 1000, cfg, [dict(estimated_checkpoint_bytes=10)], 1000)
        self.assertEqual(
            [p for p, _ in contract_evaluations(old_contract())], ["val", "val_8v"]
        )

    def test_complete_v8_rejects_missing_configured_sixteen_view_evaluation(self):
        fixture = test_run_completion.RunCompletionTest(
            "test_valid_dual_roots_without_checkpoint_download"
        )
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        contract = fixture.contract
        contract.update(
            schema="fvtr-training-v8",
            views=1,
            evaluation=dict(
                protocol_version=2, additional=[dict(name="16v", views=16)]
            ),
        )
        contract["train"].update(pose_metrics=False, loss_weights=dict(point=0.5))
        digest = hashlib.sha256(
            json.dumps(contract, sort_keys=True).encode()
        ).hexdigest()
        for root in map(Path, fixture.roots):
            for alias in ("final", "latest"):
                pointer = dict(fixture.pointer, contract_sha256=digest)
                atomic_json(root / (alias + ".json"), pointer)
            for path in root.rglob("run.json"):
                value = json.loads(path.read_text())
                value.update(contract=contract, contract_sha256=digest)
                atomic_json(path, value)
        with self.assertRaisesRegex(ValueError, "val_16v"):
            fixture.read()
        fixture.rows[-1]["phase"] = "val_16v"
        for row in fixture.rows[-2:]:
            row.pop("camera_relative_rotation_deg")
        fixture.write_metrics()
        self.assertEqual(fixture.read()["status"], "passed")

    def test_measurement_accepts_singleframe_but_rejects_resolution_mismatch(self):
        compare = test_reconstruction_comparison.entry
        document = test_reconstruction_comparison.measurement()
        for rank in document["all_ranks"]:
            rank["timing"] = [r for r in rank["timing"] if r["protocol"] == "2v"]
            for row in rank["timing"]:
                row.update(protocol="1v", frame_ids=row["frame_ids"][:1])
                row["input_shape"][1] = 1
        quality = document["quality"].pop("2v")
        quality["protocol"]["views"] = 1
        quality["protocol"]["train"]["pose_metrics"] = False
        quality["metrics"].pop("camera_relative_rotation_deg")
        document["quality"] = {"1v": quality}
        output = compare.compare(dict(a=document, b=copy.deepcopy(document)), "a")
        self.assertIsNone(
            output["summaries"]["b"]["1v"]["quality"]["camera_relative_rotation_deg"]
        )
        altered = copy.deepcopy(document)
        altered["all_ranks"][0]["timing"][0]["input_shape"][-1] *= 2
        with self.assertRaises(ValueError):
            compare.compare(dict(a=document, b=altered), "a")

    def test_singleframe_training_exact_resume_and_all_configured_evaluations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weight = root / "base.pt"
            weight.write_bytes(b"placeholder")
            cfg = dict(
                model=dict(
                    encoder_checkpoint=str(weight), omega_checkpoint=str(weight)
                ),
                data=dict(
                    manifest="unused",
                    resolution=[16, 16],
                    views=1,
                    seed=42,
                    max_stride=1,
                    backend="local",
                ),
                evaluation=dict(
                    protocol_version=2,
                    at_start=True,
                    synchronized_errors=True,
                    detail_metrics=dict(log_edge_threshold=0.05),
                    additional=[dict(name="2v", views=2, windows="unused", every=2)],
                ),
                train=dict(
                    seed=42,
                    steps=4,
                    warmup_steps=1,
                    learning_rate=0.01,
                    weight_decay=0,
                    accumulation_steps=1,
                    scenes_per_rank=1,
                    workers=0,
                    bf16=False,
                    gradient_clip=1,
                    save_every=2,
                    eval_every=2,
                    loss_weights=dict(depth=1, camera=1, gradient=0.1, point=0.5),
                    sample_offset=0,
                    pose_metrics=False,
                    parameter_groups=[
                        dict(
                            name="adapter",
                            prefixes=["value"],
                            expected_parameters=1,
                            learning_rate=0.01,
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
                    device="cpu", require_dual_write=True, sync_seconds=60, resume=False
                ),
            )

            def setup(name):
                value = copy.deepcopy(cfg)
                value["runtime"].update(
                    output_dir=str(root / name),
                    destinations=[str(root / (name + x)) for x in ("a", "b")],
                )
                return value

            def load(name):
                pointer = json.loads((root / name / "latest.json").read_text())
                return torch.load(
                    str(root / name / pointer["path"]), weights_only=False
                )

            with (
                patch("fvtr.training.trainer.create_dataset", SceneData),
                patch("fvtr.training.trainer.build_model", lambda _: TinyModel()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train(setup("full"))
                resumed = setup("resumed")
                train(resumed, stop_after=2)
                resumed["runtime"]["resume"] = True
                train(resumed)
            full, resumed = load("full"), load("resumed")
            self.assertEqual(resumed["contract"]["schema"], "fvtr-training-v8")
            self.assertTrue(resumed["contract"]["evaluation"]["synchronized_errors"])
            self.assertEqual(resumed["consumed_samples"], 4)
            torch.testing.assert_close(full["model"], resumed["model"], rtol=0, atol=0)
            torch.testing.assert_close(
                full["optimizer"]["state"],
                resumed["optimizer"]["state"],
                rtol=0,
                atol=0,
            )
            rows = [json.loads(row) for row in resumed["metrics_history"].splitlines()]
            final = [r for r in rows if r["step"] == 4 and r["phase"].startswith("val")]
            self.assertEqual({r["phase"] for r in final}, {"val", "val_2v"})
            self.assertTrue(
                all("camera_relative_rotation_deg" not in row for row in final)
            )
            self.assertTrue(all("depth_edge_pixels" in row for row in final))


if __name__ == "__main__":
    unittest.main()
