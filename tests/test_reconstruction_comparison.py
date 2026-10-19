"""Reject incompatible benchmark comparisons and preserve unavailable quality."""

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_reconstruction.py"
_SPEC = importlib.util.spec_from_file_location("comparison_entry_under_test", _SCRIPT)
entry = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(entry)


def measurement(scale=1.0, quality=True, patches=448, prefix=17):
    environment = {
        "rank": 0,
        "device_name": "Ascend910B",
        "device_type": "npu",
        "torch_version": "2.7.1",
        "torch_npu_version": "2.7.1",
        "local_world_size": 2,
        "world_size": 2,
        "cpu_threads": 4,
    }
    ranks = []
    for rank in range(2):
        timing = []
        for views in (2, 8):
            for index in (0, 9):
                samples = [scale * 0.01, scale * 0.02, scale * 0.03]
                timing.append(
                    {
                        "schema": "fvtr-inference-benchmark-v1",
                        "protocol": f"{views}v",
                        "sample_index": index,
                        "scene_id": f"scene-{index}",
                        "frame_ids": [f"frame-{i}" for i in range(views)],
                        "window_sha256": f"window-{views}-sha",
                        "input_shape": [1, views, 3, 256, 448],
                        "precision": "bf16",
                        "input_dtype": "torch.float32",
                        "model_parameter_dtypes": ["torch.float32"],
                        "output_tasks": "depth_camera_points",
                        "warmup": 10,
                        "iterations": 3,
                        "scope": {"timing": "synchronized_host_wall_clock_per_device"},
                        "warm_seconds": {
                            "samples": samples,
                            "mean": scale * 0.02,
                            "p50": scale * 0.02,
                            "p90": scale * 0.028,
                        },
                        "memory": {
                            "peak_allocated_bytes": 1000 + rank,
                            "peak_reserved_bytes": 2000 + rank,
                        },
                        "native_encoder_patch_tokens_per_view": patches,
                        "patch_tokens_per_view": patches,
                        "prefix_tokens_per_view": prefix,
                        "total_tokens_per_view": patches + prefix,
                    }
                )
        ranks.append({"environment": {**environment, "rank": rank}, "timing": timing})
    qualities = {}
    if quality:
        for views in (2, 8):
            qualities[f"{views}v"] = {
                "protocol": {
                    "manifest_sha256": "manifest-sha",
                    "window_sha256": f"window-{views}-sha",
                    "resolution": [256, 448],
                    "views": views,
                    "min_valid_fraction": 0.01,
                    "metric_protocol": "raw_shared_scene_scale_v1",
                    "train": {
                        "bf16": True,
                        "loss_weights": {"depth": 1, "point": 0.5},
                        "pose_metrics": True,
                        "learning_rate": 1e-5,
                    },
                },
                "metrics": {
                    "depth_absrel": 0.2,
                    "depth_delta1": 0.7,
                    "camera_relative_rotation_deg": 2.0,
                    "scene_point_l1": 0.1,
                },
            }
    return {
        "schema": "fvtr-reconstruction-measurement-v1",
        "status": "complete",
        "environment": environment,
        "output_tasks": "depth_camera_points",
        "all_ranks": ranks,
        "quality_enabled": quality,
        "quality": qualities,
        "model_identity": {"kind": "trained_checkpoint", "sha256": "a" * 64},
    }


class ReconstructionComparisonTest(unittest.TestCase):
    def test_all_ranks_pooled_speedup_and_total_tokens(self):
        result = entry.compare(
            {"omega": measurement(), "fastvit": measurement(0.5, patches=28)}, "omega"
        )
        summary = result["summaries"]["fastvit"]["2v"]
        self.assertEqual(summary["cases"], 4)
        self.assertEqual(summary["samples"], 12)
        self.assertAlmostEqual(summary["p50_ms"], 10.0)
        self.assertAlmostEqual(summary["p90_ms"], 15.0)
        self.assertAlmostEqual(summary["speedup_vs_baseline_p50"], 2.0)
        self.assertAlmostEqual(summary["images_per_second_per_device"], 200.0)
        self.assertEqual(summary["peak_allocated_bytes"], 1001)
        self.assertEqual(summary["total_tokens_per_view"], 45)
        self.assertEqual(
            result["summaries"]["omega"]["2v"]["total_tokens_per_view"], 465
        )
        self.assertEqual(len(result["cases"]), 16)
        candidate_cases = [
            case for case in result["cases"] if case["model"] == "fastvit"
        ]
        self.assertTrue(
            all(case["speedup_vs_baseline_p50"] == 2 for case in candidate_cases)
        )

    def test_optimizer_fields_do_not_change_quality_protocol(self):
        candidate = measurement()
        for quality in candidate["quality"].values():
            quality["protocol"]["train"].update(
                learning_rate=9.0, optimizer="AdamW", steps=9999
            )
        entry.compare({"base": measurement(), "candidate": candidate}, "base")

    def test_quality_geometry_and_metric_settings_must_match(self):
        for key, value in (
            ("manifest_sha256", "different"),
            ("min_valid_fraction", 0.1),
            ("metric_protocol", "median_aligned"),
            ("views", 4),
            ("window_sha256", "different"),
            ("resolution", [512, 896]),
        ):
            with self.subTest(key=key):
                candidate = measurement()
                candidate["quality"]["2v"]["protocol"][key] = value
                with self.assertRaises(ValueError):
                    entry.compare(
                        {"base": measurement(), "candidate": candidate}, "base"
                    )
        for key, value in (
            ("bf16", False),
            ("loss_weights", {"depth": 1}),
            ("pose_metrics", False),
        ):
            candidate = measurement()
            candidate["quality"]["2v"]["protocol"]["train"][key] = value
            with self.assertRaises(ValueError):
                entry.compare({"base": measurement(), "candidate": candidate}, "base")

    def test_hardware_software_and_concurrency_must_match(self):
        for field, value in (
            ("device_name", "other"),
            ("device_type", "cuda"),
            ("torch_version", "2.8"),
            ("torch_npu_version", "other"),
            ("local_world_size", 1),
            ("cpu_threads", 8),
        ):
            candidate = measurement()
            candidate["environment"][field] = value
            for rank in candidate["all_ranks"]:
                rank["environment"][field] = value
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "hardware/software"),
            ):
                entry.compare({"base": measurement(), "candidate": candidate}, "base")

    def test_every_timing_identity_and_precision_field_is_checked(self):
        changes = {
            "scene_id": "other-scene",
            "frame_ids": ["other-0", "other-1"],
            "window_sha256": "other",
            "precision": "fp32",
            "warmup": 11,
            "input_shape": [1, 2, 3, 128, 224],
            "input_dtype": "torch.bfloat16",
            "model_parameter_dtypes": ["torch.bfloat16"],
            "output_tasks": "depth_camera",
            "scope": {"timing": "unsynchronized"},
        }
        for field, value in changes.items():
            candidate = measurement(quality=False)
            for rank in candidate["all_ranks"]:
                rank["timing"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                entry.compare({"base": measurement(), "candidate": candidate}, "base")

    def test_missing_duplicate_ranks_and_cases_fail(self):
        for mutation in (
            lambda doc: doc["all_ranks"].pop(),
            lambda doc: doc["all_ranks"].append(copy.deepcopy(doc["all_ranks"][0])),
            lambda doc: doc["all_ranks"][1]["timing"].pop(),
            lambda doc: doc["all_ranks"][0]["timing"].append(
                copy.deepcopy(doc["all_ranks"][0]["timing"][0])
            ),
        ):
            candidate = measurement()
            mutation(candidate)
            with self.assertRaises(ValueError):
                entry.compare({"base": measurement(), "candidate": candidate}, "base")

    def test_raw_samples_are_authoritative_and_must_be_finite(self):
        for field, value in (
            ("p50", 999.0),
            ("mean", float("nan")),
            ("samples", [0.01, 0.02]),
        ):
            candidate = measurement()
            candidate["all_ranks"][0]["timing"][0]["warm_seconds"][field] = value
            with self.assertRaises(ValueError):
                entry.compare({"base": measurement(), "candidate": candidate}, "base")

    def test_timing_only_missing_quality_stays_null(self):
        result = entry.compare(
            {"base": measurement(), "candidate": measurement(quality=False)}, "base"
        )
        quality = result["summaries"]["candidate"]["2v"]["quality"]
        self.assertTrue(all(value is None for value in quality.values()))
        self.assertEqual(
            result["summaries"]["base"]["2v"]["quality"]["depth_absrel"], 0.2
        )

    def test_cpu_memory_unavailable_is_not_zero(self):
        document = measurement()
        document["environment"].update(
            device_type="cpu", device_name="test CPU", torch_npu_version=None
        )
        for record in document["all_ranks"]:
            record["environment"].update(
                device_type="cpu", device_name="test CPU", torch_npu_version=None
            )
            for case in record["timing"]:
                case["memory"] = {
                    "peak_allocated_bytes": None,
                    "peak_reserved_bytes": None,
                }
        result = entry.compare(
            {"base": document, "candidate": copy.deepcopy(document)}, "base"
        )
        self.assertIsNone(
            result["summaries"]["candidate"]["2v"]["peak_allocated_bytes"]
        )

    def test_html_escapes_user_labels(self):
        label = "<script>alert('bad')</script>"
        result = entry.compare({"base": measurement(), label: measurement()}, "base")
        page = entry.render_html(result)
        self.assertNotIn(label, page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("Peak allocated bytes", page)

    def test_cli_writes_offline_report_and_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = [root / "base.json", root / "candidate.json"]
            for path, value in zip(files, (measurement(), measurement(0.5))):
                path.write_text(json.dumps(value), encoding="utf-8")
            args = [
                str(_SCRIPT),
                "--input",
                f"base={files[0]}",
                "--input",
                f"candidate={files[1]}",
                "--baseline",
                "base",
                "--output",
                str(root / "report"),
            ]
            with patch("sys.argv", args), patch("builtins.print"):
                entry.main()
            result = json.loads((root / "report" / "comparison.json").read_text())
            self.assertEqual(result["sources"]["base"], str(files[0].resolve()))
            self.assertTrue((root / "report" / "report.html").is_file())

    def test_invalid_baseline_failed_measurement_and_nan_quality_rejected(self):
        with self.assertRaises(ValueError):
            entry.compare({"base": measurement()}, "base")
        with self.assertRaises(ValueError):
            entry.compare(
                {"base": measurement(), "candidate": measurement()}, "missing"
            )
        for mutate in (
            lambda doc: doc.update(status="failed"),
            lambda doc: doc["quality"]["2v"]["metrics"].update(
                depth_absrel=float("nan")
            ),
            lambda doc: doc["all_ranks"][0]["timing"][0].update(
                total_tokens_per_view=448
            ),
        ):
            candidate = measurement()
            mutate(candidate)
            with self.assertRaises(ValueError):
                entry.compare({"base": measurement(), "candidate": candidate}, "base")


if __name__ == "__main__":
    unittest.main()
