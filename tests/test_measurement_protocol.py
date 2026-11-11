"""Exercise measurement orchestration with real CPU geometry, no model downloads."""

import copy
import argparse
import importlib.util
import json
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from torch import nn

from fvtr.geometry import unproject
from fvtr.training.runtime import Runtime

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_reconstruction.py"
_SPEC = importlib.util.spec_from_file_location("measurement_entry_under_test", _SCRIPT)
entry = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(entry)


class TinyDataset:
    def __init__(self, split, views, resolution, window_manifest, **_kwargs):
        if split != "val":
            raise AssertionError("Measurement must use validation windows")
        self.views = views
        self.resolution = resolution
        self.fingerprint = "manifest-test-sha"
        self.window_fingerprint = f"windows-{views}-test-sha"
        self.min_valid_fraction = 0.01
        self.windows = [0, 1, 2]
        self.root = window_manifest

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        h, w = self.resolution
        k = torch.tensor([[8.0, 0.0, w / 2], [0.0, 8.0, h / 2], [0.0, 0.0, 1.0]])
        return {
            "images": torch.full((self.views, 3, h, w), 0.5),
            "depth": torch.full((self.views, h, w), 2.0),
            "valid": torch.ones(self.views, h, w, dtype=torch.bool),
            "intrinsics": k.expand(self.views, 3, 3).clone(),
            "camera_to_world": torch.eye(4).expand(self.views, 4, 4).clone(),
            "scene_id": f"scene-{index}",
            "frame_ids": [f"frame-{index}-{i}" for i in range(self.views)],
            "sample_index": index,
        }


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.fail_at = None

    def forward(self, images):
        self.calls += 1
        b, v, _, h, w = images.shape
        k = torch.tensor([[8.0, 0.0, w / 2], [0.0, 8.0, h / 2], [0.0, 0.0, 1.0]])
        k = k.expand(b, v, 3, 3).clone()
        depth = torch.full((b, v, h, w), 2.0)
        scale = unproject(depth, k).norm(dim=-1).mean()
        depth = depth / scale
        if self.calls == self.fail_at:
            depth.fill_(float("nan"))
        pose = torch.zeros(b, v, 9)
        pose[..., 6] = 1
        pose[..., 7] = 2 * torch.atan(torch.tensor(h / 16))
        pose[..., 8] = 2 * torch.atan(torch.tensor(w / 16))
        return {
            "depth": depth,
            "confidence": torch.ones_like(depth),
            "pose_enc": pose,
            "extrinsics": torch.eye(4).expand(b, v, 4, 4)[..., :3, :].clone(),
            "intrinsics": k,
            "patch_tokens_per_view": 1,
        }


class MeasurementProtocolTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.base = self.root / "omega.pt"
        self.base.write_bytes(b"tiny fake checkpoint; builder is mocked")
        self.cfg = {
            "model": {"name": "omega_reference", "omega_checkpoint": str(self.base)},
            "data": {
                "manifest": "unused-manifest.json",
                "views": 2,
                "resolution": [8, 8],
                "backend": "local",
                "view_counts": [2, 4, 8, 16],
                "view_scene_policy": "eligible_by_views",
            },
            "evaluation": {
                "windows": "windows-2v.json",
                "additional": [
                    {"name": "8v", "views": 8, "windows": "windows-8v.json"}
                ],
            },
            "train": {
                "seed": 4,
                "bf16": False,
                "pose_metrics": True,
                "loss_weights": {
                    "depth": 1,
                    "camera": 1,
                    "gradient": 0.1,
                    "point": 0.5,
                },
            },
            "runtime": {
                "device": "cpu",
                "output_dir": str(self.root / "measurement"),
                "destinations": [str(self.root / "primary"), str(self.root / "mirror")],
            },
        }
        self.model = TinyModel()
        self.publishers = []
        self.runtime = Runtime("cpu")
        self.runtime_closed = False
        self.old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, self.old_threads)

    def run_entry(
        self,
        *,
        timing_only=False,
        receipt=False,
        dataset=TinyDataset,
        profile=False,
        sp_size=1,
        native_capacity=False,
    ):
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
        args = [
            str(_SCRIPT),
            "--config",
            str(config),
            "--windows-per-protocol",
            "1",
            "--warmup",
            "1",
            "--iterations",
            "2",
            "--cpu-threads",
            "1",
        ]
        if timing_only:
            args.append("--timing-only")
        if native_capacity:
            args.append("--record-native-capacity-limit")
        if profile:
            args.append("--profile-components")
        args.extend(["--scene-parallel-size", str(sp_size)])
        if receipt:
            source = self.root / "receipt.json"
            source.write_text(json.dumps({"pointer": {"sha256": "a" * 64}}))
            args.extend(["--source-receipt", str(source)])
        owner = self

        class Publisher:
            def __init__(self, source, destinations, *_args):
                self.source = Path(source)
                self.source.mkdir(parents=True, exist_ok=True)
                self.destinations = destinations
                self.lock = threading.RLock()
                self.started = False
                self.closed = False
                owner.publishers.append(self)

            def start(self):
                self.started = True

            def close(self):
                self.closed = True

        original_benchmark = entry.benchmark_model

        def benchmark(*args, **kwargs):
            self.assertFalse(self.publishers[0].started, "Publication overlaps timing")
            if native_capacity:
                raise torch.OutOfMemoryError("NPU out of memory: explicit test fixture")
            return original_benchmark(*args, **kwargs)

        def closed():
            self.runtime_closed = True

        with ExitStack() as stack:
            stack.enter_context(patch.object(entry.sys, "argv", args))
            stack.enter_context(
                patch.object(entry, "Runtime", return_value=self.runtime)
            )
            stack.enter_context(patch.object(self.runtime, "close", side_effect=closed))
            stack.enter_context(patch.object(entry, "Publisher", Publisher))
            stack.enter_context(patch.object(entry, "create_dataset", dataset))
            stack.enter_context(
                patch.object(entry, "build_model", return_value=self.model)
            )
            stack.enter_context(
                patch.object(entry, "benchmark_model", side_effect=benchmark)
            )
            stack.enter_context(
                patch.object(
                    entry,
                    "source_fingerprint",
                    return_value={"sha256": "source-test-sha"},
                )
            )
            stack.enter_context(
                patch.object(
                    entry,
                    "load_inference_weights",
                    return_value={
                        "kind": "trained_checkpoint",
                        "step": 7,
                        "sha256": "a" * 64,
                        "contract_sha256": "b" * 64,
                    },
                )
            )
            stack.enter_context(patch("fvtr.training.evaluation.preview"))
            stack.enter_context(patch("builtins.print"))
            entry.main()
        name = "capacity_limit.json" if native_capacity else "measurement.json"
        return json.loads((self.root / "measurement" / name).read_text())

    def test_native_oom_publishes_evidence_without_fabricating_measurement(self):
        self.cfg["evaluation"]["additional"] = []
        self.cfg["model"]["name"] = "omega_reference"
        result = self.run_entry(native_capacity=True)
        self.assertEqual(result["status"], "capacity_limited")
        self.assertTrue(result["errors"][0]["device_oom"])
        self.assertFalse((self.root / "measurement/measurement.json").exists())
        status = json.loads((self.root / "measurement/rank_status.json").read_text())
        self.assertEqual(status["status"], "capacity_limited")
        self.assertTrue(self.publishers[0].closed)

    def test_protocols_strip_training_schedule_without_mutation(self):
        original = copy.deepcopy(self.cfg)
        protocols = entry.protocols(self.cfg)
        self.assertEqual([row[0] for row in protocols], ["2v", "8v"])
        self.assertEqual([row[1]["views"] for row in protocols], [2, 8])
        for _, data, _ in protocols:
            self.assertNotIn("view_counts", data)
            self.assertNotIn("view_scene_policy", data)
        self.assertEqual(self.cfg, original)

    def test_sp8_measures_both_compatible_protocols_with_local_frames(self):
        class FixedData(TinyDataset):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.windows = [
                    dict(
                        scene_id=f"scene-{i}",
                        frame_ids=[f"frame-{i}-{v}" for v in range(self.views)],
                    )
                    for i in range(3)
                ]

        self.cfg["model"]["scene_parallel_size"] = 8
        self.cfg["data"]["views"] = 16
        self.cfg["evaluation"].update(
            protocol_version=2,
            windows="windows-16v.json",
            additional=[
                dict(name=f"{views}v", views=views, windows=f"windows-{views}v.json")
                for views in (8, 4, 2, 1)
            ],
        )
        parallel = SimpleNamespace(
            size=8,
            rank=0,
            ranks=tuple(range(8)),
            frame_slice=lambda views: slice(0, views // 8),
        )
        with (
            patch("fvtr.parallel.create_scene_parallel", return_value=parallel),
            patch.object(self.model, "set_scene_parallel", create=True),
            patch(
                "fvtr.sp_benchmark.benchmark_scene_parallel",
                side_effect=lambda model, images, runtime, **kwargs: (
                    entry.benchmark_model(
                        model,
                        images,
                        runtime,
                        **{k: v for k, v in kwargs.items() if k != "parallel"},
                    )
                ),
            ),
        ):
            result = self.run_entry(timing_only=True, sp_size=8, dataset=FixedData)
        self.assertEqual([row["protocol"] for row in result["timing"]], ["16v", "8v"])
        self.assertEqual([row["input_shape"][1] for row in result["timing"]], [2, 1])
        self.assertEqual([len(row["frame_ids"]) for row in result["timing"]], [16, 8])

    def test_node_local_paths_do_not_change_setup_but_science_and_timing_do(self):
        identities = []
        for node in range(3):
            cfg = copy.deepcopy(self.cfg)
            cfg["model"]["omega_checkpoint"] = f"/cache/node{node}/omega.pt"
            args = argparse.Namespace(
                config=f"/runs/launcher/node{node}/quality.yaml",
                source_receipt=f"/runs/launcher/node{node}/inference-source.json",
                warmup=20,
                iterations=100,
                timing_only=True,
                cpu_threads=4,
                windows_per_protocol=3,
                output_tasks="depth_camera_points",
            )
            identities.append(
                entry.measurement_setup(
                    cfg, {"omega_sha256": "a" * 64}, {"sha256": "b" * 64}, args
                )
            )
        with patch.object(self.runtime, "all_objects", return_value=identities):
            entry.require_setup_consensus(self.runtime, identities[0])
        for field, changed in [
            ("precision", "bf16"),
            ("seed", 123),
            ("hashes", {"omega_sha256": "c" * 64}),
            ("source", {"sha256": "d" * 64}),
            ("arguments", {"iterations": 50}),
            ("model", {"name": "another_model"}),
            ("trained_checkpoint", False),
        ]:
            wrong = copy.deepcopy(identities)
            wrong[2][field] = changed
            with (
                self.subTest(field=field),
                patch.object(self.runtime, "all_objects", return_value=wrong),
            ):
                with self.assertRaisesRegex(ValueError, "rank.*2.*" + field):
                    entry.require_setup_consensus(self.runtime, identities[0])

    def test_protocols_reject_wrong_view_counts_and_duplicates(self):
        for additional in (
            [{"name": "4v", "views": 4, "windows": "bad"}],
            [{"name": "8v", "views": 2, "windows": "bad"}],
            self.cfg["evaluation"]["additional"] * 2,
        ):
            config = copy.deepcopy(self.cfg)
            config["evaluation"]["additional"] = additional
            with self.assertRaises(ValueError):
                entry.protocols(config)
        self.cfg["data"]["views"] = 4
        with self.assertRaises(ValueError):
            entry.protocols(self.cfg)

    def test_selected_indices_cover_endpoints_without_duplicates(self):
        self.assertEqual(entry.selected_indices(11, 3), [0, 5, 10])
        self.assertEqual(entry.selected_indices(11, 1), [0])
        self.assertEqual(entry.selected_indices(3, 3), [0, 1, 2])
        for size, count in ((0, 1), (3, 0), (3, 4)):
            with self.assertRaises(ValueError):
                entry.selected_indices(size, count)

    def test_timing_input_transfers_only_rgb_without_supervision(self):
        dataset = TinyDataset("val", 2, (8, 8), "unused")
        batch = entry.timing_input(dataset, 0, torch.device("cpu"))
        self.assertEqual(set(batch), {"images", "scene_id", "frame_ids"})
        self.assertEqual(tuple(batch["images"].shape), (1, 2, 3, 8, 8))
        self.assertEqual(batch["scene_id"], "scene-0")
        self.assertEqual(batch["frame_ids"], ["frame-0-0", "frame-0-1"])

    def test_quality_and_timing_keep_window_and_model_identities(self):
        result = self.run_entry()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["model_identity"]["kind"], "pretrained_base")
        self.assertEqual(set(result["quality"]), {"2v", "8v"})
        self.assertEqual(result["quality"]["2v"]["metrics"]["eval_samples"], 3)
        self.assertLess(result["quality"]["8v"]["metrics"]["scene_point_l1"], 1e-6)
        self.assertEqual(len(result["timing"]), 2)
        for views, row in zip((2, 8), result["timing"]):
            self.assertEqual(row["window_sha256"], f"windows-{views}-test-sha")
            self.assertEqual(row["scene_id"], "scene-0")
            self.assertEqual(row["frame_ids"], [f"frame-0-{i}" for i in range(views)])
            self.assertEqual(row["input_shape"], [1, views, 3, 8, 8])
            self.assertEqual(row["output_tasks"], "depth_camera_points")
            self.assertEqual(len(row["warm_seconds"]["samples"]), 2)
        self.assertTrue(result["timing"][0]["process_first_model_invocation"])
        self.assertFalse(result["timing"][1]["process_first_model_invocation"])
        self.assertEqual(len(self.publishers[0].destinations), 2)
        self.assertTrue(self.publishers[0].closed)
        self.assertTrue(self.runtime_closed)

    def test_timing_only_does_not_invent_quality(self):
        with patch.object(entry, "evaluate") as quality:
            result = self.run_entry(timing_only=True)
        quality.assert_not_called()
        self.assertFalse(result["quality_enabled"])
        self.assertEqual(result["quality"], {})

    def test_component_profile_runs_after_timing_without_publication_or_quality(self):
        def profile(model, images, runtime, **kwargs):
            self.assertIs(model, self.model)
            self.assertFalse(self.publishers[0].started)
            self.assertEqual(images.ndim, 5)
            return {"median_ms": {"backend.dense_head": 0.1}}

        with patch.object(
            entry, "profile_components", side_effect=profile
        ) as profiling:
            result = self.run_entry(timing_only=True, profile=True)
        self.assertEqual(profiling.call_count, 2)
        self.assertTrue(all("component_profile" in row for row in result["timing"]))
        self.assertEqual(result["quality"], {})

    def test_trained_identity_propagates_to_measurement(self):
        self.cfg["model"]["name"] = "fastvithd_omega"
        result = self.run_entry(receipt=True, timing_only=True)
        self.assertEqual(result["model_identity"]["step"], 7)
        self.assertEqual(result["model_identity"]["sha256"], "a" * 64)

    def test_random_adapter_cannot_be_reported_as_trained(self):
        self.cfg["model"]["name"] = "fastvithd_omega"
        with self.assertRaisesRegex(ValueError, "trained weights"):
            self.run_entry(timing_only=True)
        status = json.loads(
            (self.root / "measurement" / "rank_status.json").read_text()
        )
        self.assertEqual(status["status"], "failed")
        self.assertFalse((self.root / "measurement" / "measurement.json").exists())
        self.assertTrue(self.runtime_closed)

    def test_input_failure_is_not_published_as_complete(self):
        class Broken(TinyDataset):
            def __getitem__(self, index):
                raise OSError("fixed frame read failed")

        with self.assertRaisesRegex(RuntimeError, "fixed frame read failed"):
            self.run_entry(dataset=Broken)
        status = json.loads(
            (self.root / "measurement" / "rank_status.json").read_text()
        )
        self.assertEqual(status["status"], "failed")
        self.assertFalse((self.root / "measurement" / "measurement.json").exists())
        self.assertTrue(self.publishers[0].closed)

    def test_quality_nan_after_successful_timing_fails(self):
        # Two protocols each run cold + one warmup + two measured forwards.
        self.model.fail_at = 9
        with self.assertRaisesRegex(RuntimeError, "Nonfinite"):
            self.run_entry()
        status = json.loads(
            (self.root / "measurement" / "rank_status.json").read_text()
        )
        self.assertEqual(status["status"], "failed")
        self.assertTrue((self.root / "measurement" / "timing.json").exists())
        self.assertFalse((self.root / "measurement" / "measurement.json").exists())
        self.assertTrue(self.publishers[0].closed)

    def test_expected_protocol_mismatch_cannot_be_silently_ignored(self):
        self.cfg["evaluation"]["expected_protocol"] = {"window_sha256": "wrong-sha"}
        with self.assertRaisesRegex(ValueError, "pinned reference"):
            self.run_entry()
        self.assertEqual(self.model.calls, 0)
        self.assertFalse((self.root / "measurement" / "measurement.json").exists())

    def test_synchronized_quality_rounds_pad_without_duplicate_samples(self):
        from types import SimpleNamespace

        from fvtr.training.evaluation import evaluation_rounds

        dataset = TinyDataset("val", 2, (8, 8), "unused")
        a = list(evaluation_rounds(dataset, SimpleNamespace(rank=0, world=2), 2, True))
        b = list(evaluation_rounds(dataset, SimpleNamespace(rank=1, world=2), 2, True))
        self.assertEqual(a, [0, 2])
        self.assertEqual(b, [1, None])
        self.assertEqual(sorted(i for i in a + b if i is not None), [0, 1, 2])

    def test_fresh_guard_runs_before_publisher_creation(self):
        output = self.root / "measurement"
        output.mkdir()
        previous = output / "measurement.json"
        previous.write_text("old measurement")
        with self.assertRaisesRegex(RuntimeError, "fresh measurement"):
            self.run_entry()
        self.assertEqual(self.publishers, [])
        self.assertEqual(previous.read_text(), "old measurement")
        self.assertTrue(self.runtime_closed)

    def test_nonzero_rank_also_rejects_local_residual_outputs(self):
        self.runtime.rank = 1
        output = self.root / "measurement" / "workers" / "rank1"
        output.mkdir(parents=True)
        (output / "timing.json").write_text("old worker")
        with self.assertRaisesRegex(RuntimeError, "fresh measurement"):
            self.run_entry()
        self.assertEqual(self.publishers, [])
        self.assertTrue(self.runtime_closed)

    def test_metadata_write_failure_propagates_and_cleans_up(self):
        original = entry.atomic_json

        def write(path, payload):
            if Path(path).name == "run.json":
                raise OSError("disk full writing metadata")
            return original(path, payload)

        with patch.object(entry, "atomic_json", side_effect=write):
            with self.assertRaisesRegex(RuntimeError, "Run metadata write failed"):
                self.run_entry(timing_only=True)
        self.assertTrue(self.publishers[0].closed)
        self.assertTrue(self.runtime_closed)
        self.assertEqual(self.model.calls, 0)

    def test_status_write_failure_cannot_skip_resource_cleanup(self):
        original = entry.atomic_json

        def write(path, payload):
            if Path(path).name == "rank_status.json":
                raise OSError("status disk full")
            return original(path, payload)

        with patch.object(entry, "atomic_json", side_effect=write):
            with self.assertRaisesRegex(OSError, "status disk full"):
                self.run_entry(timing_only=True)
        self.assertTrue(self.publishers[0].closed)
        self.assertTrue(self.runtime_closed)


if __name__ == "__main__":
    unittest.main()
