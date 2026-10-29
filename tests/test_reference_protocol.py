import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from fvtr.io.artifacts import sha256
from fvtr.training.evaluation_protocol import (
    check_expected_protocol,
    evaluation_protocol,
)
from test_training_resume import TinyData, TinyModel


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReferenceData(TinyData):
    windows = [0, 1]
    window_fingerprint = "fixed-two"
    resolution = (16, 16)
    views = 2
    min_valid_fraction = 0.01

    def __len__(self):
        return 2


class ReferenceProtocolTest(unittest.TestCase):
    def test_scene_overlap_normalizes_separator_and_preserves_split(self):
        module = script("audit_dl3dv_overlap")
        first, second = "1K/" + "a" * 64, "2K/" + "b" * 64
        result = module.audit(
            {
                "scenes": [
                    {"id": first, "split": "train"},
                    {"id": second, "split": "val"},
                ]
            },
            [first.replace("/", "_"), ""],
        )
        self.assertEqual(result["splits"]["train"]["listed"], 1)
        self.assertEqual(result["splits"]["val"]["not_listed_scene_ids"], [second])
        self.assertIn("does not imply unseen", result["interpretation"])

    def test_bad_or_duplicate_scene_ids_fail(self):
        module = script("audit_dl3dv_overlap")
        key = "1K/" + "a" * 64
        for lines in [[], ["unknown"], [key, key.replace("/", "_")]]:
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                module.audit({"scenes": []}, lines)
        with self.assertRaisesRegex(ValueError, "Duplicate manifest"):
            module.audit({"scenes": [{"id": key, "split": "val"}] * 2}, [key])

    def test_metric_and_data_changes_fail_protocol_check(self):
        actual = evaluation_protocol(
            ReferenceData(), {"train": {"bf16": True}}, "omega"
        )
        check_expected_protocol(actual, actual)
        check_expected_protocol(
            actual, {}
        )  # Existing unpinned entry remains supported.
        for key, value in {
            "manifest_sha256": "changed",
            "window_sha256": "changed",
            "omega_sha256": "changed",
            "eval_samples": 3,
            "resolution": [32, 32],
            "views": 3,
            "min_valid_fraction": 0.001,
            "train": {"bf16": False},
            "metric_protocol": "aligned",
            "unknown": None,
        }.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_expected_protocol(actual, {key: value})

    def run_entry(self, mismatch=False):
        module = script("evaluate")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            root = Path(temp)
            weights = root / "input.pt"
            weights.write_bytes(b"test-only")
            cfg = dict(
                model={"name": "test-only", "omega_checkpoint": str(weights)},
                data={"manifest": "unused", "backend": "local"},
                evaluation={"windows": "unused"},
                train={
                    "seed": 1,
                    "bf16": False,
                    "loss_weights": {"depth": 1.0, "camera": 1.0, "gradient": 0.1},
                },
                runtime={
                    "device": "cpu",
                    "output_dir": str(root / "run"),
                    "destinations": [str(root / "a"), str(root / "b")],
                },
            )
            expected = evaluation_protocol(ReferenceData(), cfg, sha256(weights))
            if mismatch:
                expected["omega_sha256"] = "wrong"
            cfg["evaluation"]["expected_protocol"] = expected
            config = root / "config.yaml"
            config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with (
                patch.object(sys, "argv", ["evaluate.py", "--config", str(config)]),
                patch.object(module, "create_dataset", ReferenceData),
                patch.object(module, "build_model", return_value=TinyModel()) as build,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                if mismatch:
                    with self.assertRaisesRegex(ValueError, "omega_sha256"):
                        module.main()
                    build.assert_not_called()
                    for destination in ["a", "b"]:
                        status = json.loads(
                            (root / destination / "rank_status.json").read_text()
                        )
                        self.assertEqual(status["status"], "failed")
                        self.assertFalse((root / destination / "result.json").exists())
                else:
                    module.main()
                    results = [
                        json.loads((root / d / "result.json").read_text())
                        for d in ["a", "b"]
                    ]
                    self.assertEqual(results[0], results[1])
                    self.assertEqual(results[0]["eval_samples"], 2)
                    self.assertEqual(results[0]["evaluation_protocol"], expected)
                    rows = json.loads(
                        (root / "a/evaluations/step_00000000.json").read_text()
                    )
                    self.assertEqual(
                        [s["sample_index"] for s in rows["samples"]], [0, 1]
                    )

    def test_reference_entry_publishes_fixed_results_to_both_destinations(self):
        self.run_entry()

    def test_reference_mismatch_prevents_model_loading_and_records_failure(self):
        self.run_entry(mismatch=True)
