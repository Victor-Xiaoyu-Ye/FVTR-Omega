"""Compare four learned-decoder runs while rejecting falsely paired HR/LR results."""

import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_reconstruction_comparison import measurement

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_upsampling.py"
SPEC = importlib.util.spec_from_file_location("upsampling_comparison", SCRIPT)
entry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(entry)


def learned_measurement(arm):
    family = arm[:2]
    resolution = entry.RESOLUTIONS[family]
    result = measurement(
        scale=1 if family == "lr" else 2, patches=28 if family == "lr" else 112
    )
    train_views = entry.TRAIN_VIEWS[arm]
    data = dict(views=train_views[0], resolution=resolution)
    if arm == "lr_multi":
        data["view_counts"] = train_views
    result["config"] = dict(
        model=dict(
            name="fastvithd_omega",
            depth_upsampler=dict(type="pixelshuffle", scale=4),
            encoder_checkpoint="/local/base.safetensors",
            omega_checkpoint="/local/omega.pt",
        ),
        data=data,
    )
    result["base_hashes"] = dict(encoder_sha256="e" * 64, omega_sha256="f" * 64)
    result["source_tree"] = dict(sha256="a" * 64, files=100, version=1)
    result["model_identity"].update(
        step=6000,
        sha256=hashlib.sha256(arm.encode()).hexdigest(),
        contract_sha256="b" * 64,
        training_manifest_sha256="manifest-sha",
        training_config=dict(steps=6000, seed=3407, pose_metrics=arm != "hr1"),
        training_data=data,
    )
    templates = copy.deepcopy(result["quality"]["2v"])
    result["quality"] = {}
    for name in entry.PROTOCOLS[family]:
        views = int(name[:-1])
        row = copy.deepcopy(templates)
        row["protocol"].update(
            resolution=resolution,
            views=views,
            window_sha256=f"{family}-window-{views}",
            protocol_version=2,
            scene_frame_ids_sha256=hashlib.sha256(name.encode()).hexdigest(),
            eval_samples=10,
            detail_metrics=dict(
                version=1,
                log_edge_threshold=0.05,
                mask_policy="both_valid_adjacent_endpoints",
            ),
            spatial_protocol=dict(
                paired_anchor_sha256="d" * 64,
                crop_policy="calibrated_principal_point_center_crop_no_source_upsampling_v1",
                crop_aspect_ratio_hw=[256, 448],
            ),
        )
        row["protocol"]["train"]["pose_metrics"] = views > 1
        row["metrics"].update(
            depth_log_gradient_mae=0.1,
            depth_edge_absrel=0.2,
            depth_valid_neighbor_pairs=100,
            depth_edge_pixels=12,
        )
        if views == 1:
            row["metrics"].pop("camera_relative_rotation_deg")
        result["quality"][name] = row
    for record in result["all_ranks"]:
        original = [row for row in record["timing"] if row["protocol"] == "2v"]
        record["timing"] = []
        for name in entry.PROTOCOLS[family]:
            views = int(name[:-1])
            for template in original:
                row = copy.deepcopy(template)
                row.update(
                    protocol=name,
                    frame_ids=[f"frame-{index}" for index in range(views)],
                    window_sha256=f"{family}-window-{views}",
                    input_shape=[1, views, 3, *resolution],
                )
                record["timing"].append(row)
    return result


class UpsamplingComparisonTest(unittest.TestCase):
    def documents(self):
        return {arm: learned_measurement(arm) for arm in entry.ARMS}

    def test_complete_report_preserves_unavailable_pose_and_has_no_cross_resolution_speedup(
        self,
    ):
        result = entry.compare_upsampling(self.documents())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["missing_arms"], [])
        self.assertEqual(sum(map(len, result["summaries"].values())), 14)
        self.assertEqual(len(result["cross_resolution_pairing"]), 8)
        self.assertEqual(
            set(result["matched_same_resolution"]), {"lr2_vs_lr_multi", "hr1_vs_hr2"}
        )
        for arm, protocols in result["summaries"].items():
            self.assertIsNone(
                protocols["1v"]["quality"]["camera_relative_rotation_deg"]
            )
            self.assertNotIn("speedup_vs_baseline_p50", protocols["2v"])
            self.assertEqual(
                result["model_identities"][arm]["training_views_source"],
                "checkpoint_contract",
            )
        html = entry.render_html(result)
        self.assertIn("不计算同输入加速比", html)
        self.assertIn("—", html)

    def test_partial_report_marks_missing_arms(self):
        result = entry.compare_upsampling({"lr2": learned_measurement("lr2")})
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["missing_arms"], ["lr_multi", "hr1", "hr2"])

    def test_full_window_identity_required_even_when_timing_cases_match(self):
        for value in (None, "c" * 64):
            documents = self.documents()
            documents["hr2"]["quality"]["1v"]["protocol"]["scene_frame_ids_sha256"] = (
                value
            )
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "identity|required|scene_frame"),
            ):
                entry.compare_upsampling(documents)

    def test_cross_resolution_scene_mismatch_is_rejected(self):
        documents = self.documents()
        for rank in documents["hr2"]["all_ranks"]:
            for case in rank["timing"]:
                case["scene_id"] = "other-scene"
        with self.assertRaisesRegex(ValueError, "scene_id"):
            entry.compare_upsampling(documents)

    def test_architecture_catalog_checkpoint_and_resolution_mismatches_fail(self):
        mutations = (
            lambda doc: doc["config"]["model"]["depth_upsampler"].update(scale=2),
            lambda doc: doc["model_identity"].update(training_manifest_sha256="other"),
            lambda doc: doc["config"]["data"].update(resolution=[448, 768]),
            lambda doc: doc["model_identity"].update(sha256="unverified"),
            lambda doc: doc.update(status="failed"),
            lambda doc: doc["model_identity"]["training_data"].update(views=16),
        )
        for mutate in mutations:
            documents = self.documents()
            mutate(documents["hr2"])
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                entry.compare_upsampling(documents)

    def test_missing_protocol_and_same_resolution_quality_mismatch_fail(self):
        documents = self.documents()
        documents["lr_multi"]["quality"].pop("16v")
        with self.assertRaises(ValueError):
            entry.compare_upsampling(documents)
        documents = self.documents()
        documents["hr1"]["quality"]["2v"]["protocol"]["train"]["pose_metrics"] = False
        with self.assertRaisesRegex(ValueError, "quality protocol"):
            entry.compare_upsampling(documents)

    def test_missing_source_training_data_or_crop_contract_is_rejected(self):
        documents = self.documents()
        documents["hr1"]["model_identity"].pop("training_data")
        with self.assertRaisesRegex(ValueError, "training_data"):
            entry.compare_upsampling(documents)
        for key, value in (
            ("paired_anchor_sha256", "f" * 64),
            ("crop_aspect_ratio_hw", [448, 768]),
            ("crop_policy", "upscale"),
        ):
            documents = self.documents()
            documents["hr1"]["quality"]["1v"]["protocol"]["spatial_protocol"][key] = (
                value
            )
            with self.subTest(field=key), self.assertRaises(ValueError):
                entry.compare_upsampling(documents)

    def test_cli_writes_json_and_html_without_mutating_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arguments = [str(SCRIPT), "--output", str(root / "report")]
            before = {}
            for arm, document in self.documents().items():
                path = root / f"{arm}.json"
                before[path] = json.dumps(document)
                path.write_text(before[path], encoding="utf-8")
                arguments += ["--input", f"{arm}={path}"]
            with patch("sys.argv", arguments):
                entry.main()
            result = json.loads(
                (root / "report/comparison.json").read_text(encoding="utf-8")
            )
            self.assertEqual(result["status"], "complete")
            self.assertTrue((root / "report/report.html").is_file())
            for path, content in before.items():
                self.assertEqual(path.read_text(encoding="utf-8"), content)


if __name__ == "__main__":
    unittest.main()
