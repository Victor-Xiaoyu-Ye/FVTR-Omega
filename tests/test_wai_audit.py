"""Decode real synthetic EXRs and exercise cold/cross-topology audit recovery."""

import hashlib
import importlib.util
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from fvtr.data.wai_audit import audit_frame, decode_exr, nearest_mask
from fvtr.io.storage import Storage
from fvtr.io.wai_audit import (
    audit_contract,
    audit_scene,
    build_audit_context,
    select_scenes,
    select_shard,
    scale_diagnostics,
    validate_recipe,
    validate_report_roots,
)
from fvtr.io.wai_audit_reports import AuditReports
from fvtr.io.wai_repair import REQUIRED

ROOT = Path(__file__).resolve().parents[1]


def fixture(root, scenes=1, frames=3):
    import OpenEXR

    target = root / "data"
    names = [f"scene{i:03d}" for i in range(scenes)]
    for scene in names:
        directory = target / scene
        directory.mkdir(parents=True)
        metadata = dict(
            scene_name=scene,
            dataset_name="dl3dv",
            camera_model="PINHOLE",
            camera_convention="opencv",
            scale_type="colmap",
            shared_intrinsics=True,
            fl_x=10,
            fl_y=11,
            cx=3,
            cy=2,
            h=4,
            w=6,
            frame_modalities={key: dict(frame_key=key) for key in REQUIRED},
            frames=[],
        )
        for i in range(frames):
            frame = dict(
                frame_name=f"f{i:03d}",
                image=f"f{i}.png",
                mvsanywhere_depth=f"d{i}.exr",
                mvsanywhere_depth_confidence=f"c{i}.exr",
                moge2_mask=f"m{i}.png",
                transform_matrix=np.eye(4).tolist(),
            )
            Image.fromarray(np.full((4, 6, 3), 128, np.uint8)).save(
                directory / frame["image"]
            )
            Image.fromarray(np.ones((4, 6), np.uint8) * 255).save(
                directory / frame["moge2_mask"]
            )
            for key, shape, value in (
                ("mvsanywhere_depth", (8, 10), 2),
                ("mvsanywhere_depth_confidence", (3, 5), 0.8),
            ):
                with OpenEXR.File({}, {"Y": np.full(shape, value, np.float32)}) as exr:
                    exr.write(str(directory / frame[key]))
            metadata["frames"].append(frame)
        (directory / "scene_meta.json").write_text(json.dumps(metadata))
    raw = pickle.dumps(list(reversed(names)))
    (target / "sequence_list.pkl").write_bytes(raw)
    recipe = dict(
        schema="fvtr-wai-audit-recipe-v1",
        target=str(target),
        sequence_sha256=hashlib.sha256(raw).hexdigest(),
        input_revision="fixture-v1",
    )
    return recipe, names


def metadata(recipe, scene="scene000"):
    path = Path(recipe["target"]) / scene
    return path, json.loads((path / "scene_meta.json").read_text())


@unittest.skipUnless(
    importlib.util.find_spec("OpenEXR"),
    "optional OpenEXR audit dependency is not installed",
)
class WAIFrameAuditTest(unittest.TestCase):
    def test_scale_collapse_is_relative_heuristic_not_unit_threshold(self):
        rows = [
            dict(frame_index=i, frame_name=f"f{i}", positive_depth_median=value)
            for i, value in enumerate([4.0, 1e-7, 3.0, None])
        ]
        report = scale_diagnostics(rows, [1e-4, 1e4])
        self.assertEqual(
            [row["frame_index"] for row in report["suspicious_frames"]], [1]
        )
        self.assertFalse(report["changes_rejection_status"])
        tiny = [
            dict(frame_index=i, frame_name=f"f{i}", positive_depth_median=value)
            for i, value in enumerate([1e-7, 1.1e-7, 1.2e-7])
        ]
        self.assertFalse(scale_diagnostics(tiny, [1e-4, 1e4])["suspicious_frames"])

    def test_shapes_are_diagnostics_reference_resize_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            recipe, _ = fixture(Path(temp), frames=1)
            path, meta = metadata(recipe)
            row = audit_frame(
                Storage("local", retries=1),
                str(path),
                "scene000",
                meta["frames"][0],
                0,
                scene_meta=meta,
            )
            self.assertEqual(row["status"], "content_candidate")
            self.assertEqual(row["candidate_positive_depth_pixels"], 80)
            self.assertEqual(row["reference_assumption"]["valid_count"], 80)
            self.assertTrue(row["reference_assumption"]["same_full_fov_assumed"])
            self.assertFalse(row["alignment_verified"])
            self.assertFalse(row["training_ready"])
            self.assertFalse(row["shape_diagnostics"]["all_shapes_equal"])
            self.assertTrue(row["shape_diagnostics"]["rgb_matches_declared_camera"])
            self.assertEqual(row["camera"]["K"][0][0], 10)
            np.testing.assert_array_equal(
                nearest_mask(np.array([[0, 1], [2, 3]]), (3, 3)),
                [[0, 0, 1], [0, 0, 1], [2, 2, 3]],
            )

    def test_nonfinite_zero_negative_depth_and_unbounded_confidence(self):
        import OpenEXR

        with tempfile.TemporaryDirectory() as temp:
            recipe, _ = fixture(Path(temp), frames=1)
            path, meta = metadata(recipe)
            frame = meta["frames"][0]
            values = np.array([[np.nan, np.inf, -np.inf], [0, -2, 7]], np.float32)
            with OpenEXR.File({}, {"Y": values}) as exr:
                exr.write(str(path / frame["mvsanywhere_depth"]))
            with OpenEXR.File({}, {"Y": np.ones((2, 3), np.float32) * 3}) as exr:
                exr.write(str(path / frame["mvsanywhere_depth_confidence"]))
            row = audit_frame(
                Storage("local", retries=1),
                str(path),
                "scene000",
                frame,
                0,
                scene_meta=meta,
            )
            self.assertEqual(row["status"], "content_candidate")
            stats = row["modalities"]["mvsanywhere_depth"]["statistics"]
            self.assertEqual(
                [
                    stats[k]
                    for k in (
                        "nan",
                        "positive_infinity",
                        "negative_infinity",
                        "zero",
                        "negative_finite",
                        "positive_finite",
                    )
                ],
                [1] * 6,
            )
            self.assertEqual(
                row["modalities"]["mvsanywhere_depth_confidence"]["above_one"], 6
            )
            with OpenEXR.File({}, {"Y": np.full((2, 3), np.nan, np.float32)}) as exr:
                exr.write(str(path / frame["mvsanywhere_depth"]))
            row = audit_frame(
                Storage("local", retries=1),
                str(path),
                "scene000",
                frame,
                0,
                scene_meta=meta,
            )
            self.assertEqual(row["status"], "rejected")
            self.assertIn("invalid_depth", {r["category"] for r in row["reasons"]})
            json.dumps(row, allow_nan=False)

    def test_structural_decode_camera_and_io_are_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            recipe, _ = fixture(Path(temp), frames=1)
            path, meta = metadata(recipe)
            frame = meta["frames"][0]
            missing = dict(frame)
            missing.pop("mvsanywhere_depth_confidence")
            row = audit_frame(
                Storage("local", retries=1),
                str(path),
                "scene000",
                missing,
                0,
                scene_meta=meta,
            )
            self.assertTrue(row["terminal"])
            self.assertIn("missing_labels", {r["category"] for r in row["reasons"]})
            (path / frame["image"]).write_bytes(b"not an image")
            frame["transform_matrix"][0][0] = -1
            row = audit_frame(
                Storage("local", retries=1),
                str(path),
                "scene000",
                frame,
                0,
                scene_meta=meta,
            )
            self.assertEqual(row["status"], "rejected")
            self.assertEqual(
                {r["category"] for r in row["reasons"]},
                {"invalid_camera", "decode_error"},
            )
            (path / frame["image"]).unlink()
            row = audit_frame(
                Storage("local", retries=1),
                str(path),
                "scene000",
                frame,
                0,
                scene_meta=meta,
            )
            self.assertEqual(row["status"], "io_error")
            self.assertFalse(row["terminal"])

    def test_one_channel_exr_and_zero_reference_mask(self):
        import OpenEXR

        with tempfile.TemporaryDirectory() as temp:
            recipe, _ = fixture(Path(temp), frames=1)
            path, meta = metadata(recipe)
            frame = meta["frames"][0]
            Image.fromarray(np.zeros((4, 6), np.uint8)).save(path / frame["moge2_mask"])
            row = audit_frame(
                Storage("local", retries=1),
                str(path),
                "scene000",
                frame,
                0,
                scene_meta=meta,
            )
            self.assertEqual(row["reference_assumption"]["valid_count"], 0)
            self.assertEqual(row["status"], "rejected")
            exr_path = path / "channels.exr"
            with OpenEXR.File(
                {}, {"A": np.ones((2, 2), np.float32), "B": np.ones((2, 2), np.float32)}
            ) as exr:
                exr.write(str(exr_path))
            with self.assertRaisesRegex(ValueError, "one EXR channel"):
                decode_exr(exr_path.read_bytes())


@unittest.skipUnless(
    importlib.util.find_spec("OpenEXR"),
    "optional OpenEXR audit dependency is not installed",
)
class WAIResumptionTest(unittest.TestCase):
    def setup_reports(self, root, recipe, chunk_frames=2, storage=None):
        contract = audit_contract(
            recipe, validate_recipe(recipe), chunk_frames=chunk_frames
        )
        roots = [str(root / "a"), str(root / "b")]
        return AuditReports(
            storage or Storage("local", retries=1), root / "scratch", roots, contract
        )

    def test_corrupt_mirror_fallback_stale_rejection_and_double_write(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root, frames=1)
            reports = self.setup_reports(root, recipe)
            reports.write("chunk.json", dict(scene_id="scene000", terminal_frames=1))
            pointer = json.loads((Path(reports.roots[0]) / "chunk.json").read_text())
            (Path(reports.roots[0]) / pointer["path"]).write_bytes(b"corrupt")
            self.assertEqual(
                reports.read("chunk.json", dict(scene_id="scene000"))[
                    "terminal_frames"
                ],
                1,
            )
            with self.assertRaisesRegex(IOError, "both roots"):
                reports.read("chunk.json", require_both=True)
            with self.assertRaisesRegex(IOError, "Stale"):
                reports.read("chunk.json", dict(scene_id="wrong"))
            (Path(reports.roots[1]) / pointer["path"]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(IOError, "SHA256"):
                reports.read("chunk.json")
            self.assertIsNone(reports.read("missing.json"))

    def test_publication_attempts_both_and_rejects_readback_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root, frames=1)
            storage = Storage("local", retries=1)
            reports = self.setup_reports(root, recipe, storage=storage)
            original = storage.copy

            def broken(source, destination):
                original(source, destination)
                if (
                    destination.startswith(reports.roots[0])
                    and "/objects/" in destination
                ):
                    Path(destination).write_bytes(b"bad")

            storage.copy = broken
            with self.assertRaisesRegex(IOError, "double publication"):
                reports.write("chunk.json", dict(scene_id="scene000"))
            self.assertTrue((Path(reports.roots[1]) / "chunk.json").is_file())
            self.assertEqual(reports.read("chunk.json")["scene_id"], "scene000")

    def test_io_frame_retried_on_cold_restart_terminal_rows_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root)
            reports = self.setup_reports(root, recipe)
            path, meta = metadata(recipe)
            lost = path / meta["frames"][2]["image"]
            body = lost.read_bytes()
            lost.unlink()
            first = audit_scene(reports.storage, reports, recipe["target"], "scene000")
            self.assertFalse(first["complete"])
            self.assertEqual(first["terminal_frames"], 2)
            lost.write_bytes(body)
            shutil.rmtree(root / "scratch")
            second_reports = self.setup_reports(root, recipe)
            checker = Mock(wraps=audit_frame)
            second = audit_scene(
                second_reports.storage,
                second_reports,
                recipe["target"],
                "scene000",
                checker=checker,
            )
            self.assertTrue(second["complete"])
            self.assertEqual(second["reused_frames"], 2)
            self.assertEqual(checker.call_count, 1)
            self.assertEqual(checker.call_args.args[4], 2)
            self.assertEqual(first["metadata_sha256"], second["metadata_sha256"])

    def test_chunk_commit_bounds_rework_after_publication_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root, frames=5)
            reports = self.setup_reports(root, recipe)
            original = reports.write

            def fail_second(relative, value):
                if relative.endswith("chunks/00000002.json"):
                    raise IOError("injected publication outage")
                return original(relative, value)

            reports.write = fail_second
            with self.assertRaisesRegex(IOError, "outage"):
                audit_scene(reports.storage, reports, recipe["target"], "scene000")
            reports.write = original
            checker = Mock(wraps=audit_frame)
            result = audit_scene(
                reports.storage, reports, recipe["target"], "scene000", checker=checker
            )
            self.assertEqual(result["reused_frames"], 2)
            self.assertEqual(checker.call_count, 3)
            self.assertEqual(result["frames"], 5)
            self.assertTrue(result["complete"])

    def test_first_io_stops_payload_reads_marks_pending_and_later_resumes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root, frames=5)
            path, meta = metadata(recipe)
            missing = path / meta["frames"][0]["image"]
            raw = missing.read_bytes()
            missing.unlink()
            storage = Storage("local", retries=1)
            original = storage.read_bytes
            storage.read_bytes = Mock(wraps=original)
            reports = self.setup_reports(root, recipe, storage=storage)
            first = audit_scene(storage, reports, recipe["target"], "scene000")
            self.assertFalse(first["complete"])
            self.assertEqual(first["examined_frames"], 1)
            self.assertEqual(first["remaining_not_audited"], 4)
            self.assertEqual(first["statuses"], {"io_error": 1, "pending": 1})
            payload_reads = [
                call.args[0]
                for call in storage.read_bytes.call_args_list
                if call.args[0]
                .replace("\\", "/")
                .startswith(str(path).replace("\\", "/"))
                and not call.args[0].endswith("scene_meta.json")
            ]
            self.assertEqual(len(payload_reads), 1)
            missing.write_bytes(raw)
            second = audit_scene(storage, reports, recipe["target"], "scene000")
            self.assertTrue(second["complete"])
            self.assertEqual(second["remaining_not_audited"], 0)
            self.assertEqual(second["statuses"], {"content_candidate": 5})
            stop = threading.Event()
            stop.set()
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                audit_scene(
                    storage, reports, recipe["target"], "scene000", stop_event=stop
                )

    def test_cli_io_failure_publishes_failed_and_does_not_schedule_all_scenes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root, scenes=3, frames=1)
            path, meta = metadata(recipe)
            (path / meta["frames"][0]["image"]).unlink()
            recipe_file = root / "recipe.json"
            recipe_file.write_text(json.dumps(recipe))
            command = [
                sys.executable,
                str(ROOT / "scripts/audit_wai_dataset.py"),
                "--recipe",
                str(recipe_file),
                "--local",
                str(root / "cache"),
                "--report-root",
                str(root / "a"),
                "--report-root",
                str(root / "b"),
                "--backend",
                "local",
                "--workers",
                "1",
                "--job-id",
                "io-failure",
            ]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            reports = self.setup_reports(root, recipe, chunk_frames=32)
            final = reports.read(
                "attempts/io-failure/node0/summary.json", require_both=True
            )
            self.assertEqual(final["phase"], "failed")
            self.assertTrue(final["finished"])
            self.assertFalse(final["complete"])
            self.assertEqual(final["processed"], 1)
            self.assertEqual(final["scenes"][0]["status"], "io_error")

    def test_cold_resume_restores_chunks_into_new_output_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root)
            reports = self.setup_reports(root, recipe)
            first = audit_scene(reports.storage, reports, recipe["target"], "scene000")
            resumed = AuditReports(
                reports.storage,
                root / "new-cache",
                [str(root / "new-output"), str(root / "b")],
                reports.contract,
            )
            checker = Mock(
                side_effect=AssertionError(
                    "completed raw frames must not be decoded again"
                )
            )
            second = audit_scene(
                resumed.storage, resumed, recipe["target"], "scene000", checker=checker
            )
            self.assertEqual(second["chunk_objects"], first["chunk_objects"])
            self.assertEqual(second["reused_frames"], 3)
            for pointer in second["chunk_objects"]:
                for destination in resumed.roots:
                    self.assertEqual(
                        reports.storage.checksum(
                            str(Path(destination) / pointer["path"])
                        ),
                        {key: pointer[key] for key in ("sha256", "bytes")},
                    )
                self.assertTrue(
                    resumed.read(pointer["relative"], require_both=True)["complete"]
                )
            checker.assert_not_called()

    def test_missing_declared_labels_are_terminal_without_payload_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root)
            path, meta = metadata(recipe)
            del meta["frame_modalities"]["mvsanywhere_depth"]
            (path / "scene_meta.json").write_text(json.dumps(meta))
            reports = self.setup_reports(root, recipe)
            checker = Mock(
                side_effect=AssertionError("must not decode missing supervision")
            )
            result = audit_scene(
                reports.storage, reports, recipe["target"], "scene000", checker=checker
            )
            self.assertTrue(result["complete"])
            self.assertEqual(result["status"], "rejected")
            self.assertEqual(result["category_counts"], {"missing_labels": 3})
            self.assertEqual(result["terminal_frames"], 3)
            checker.assert_not_called()

    def test_catalog_coverage_policy_identity_and_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, names = fixture(root, scenes=7, frames=1)
            contract, selected = build_audit_context(
                recipe, Storage("local", retries=1)
            )
            self.assertEqual(selected, names)
            self.assertEqual(
                select_scenes(selected, max_scenes=3), [names[0], names[3], names[-1]]
            )
            for nodes in (1, 3):
                shards = [select_shard(names, nodes, rank) for rank in range(nodes)]
                self.assertEqual(sorted(sum(shards, [])), names)
                self.assertEqual(sum(map(len, shards)), len(names))
            other = dict(recipe, input_revision="fixture-v2")
            self.assertNotEqual(contract, audit_contract(other, validate_recipe(other)))
            with self.assertRaisesRegex(ValueError, "input_revision"):
                validate_recipe(dict(recipe, input_revision=""))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                validate_report_roots(
                    recipe["target"],
                    [str(Path(recipe["target"]) / "reports"), str(root / "b")],
                )

    def test_cli_three_nodes_then_one_node_cold_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, names = fixture(root, scenes=3, frames=1)
            recipe_file = root / "recipe.json"
            recipe_file.write_text(json.dumps(recipe))
            for nodes, job in ((3, "first"), (1, "resumed")):
                for rank in range(nodes):
                    command = [
                        sys.executable,
                        str(ROOT / "scripts/audit_wai_dataset.py"),
                        "--recipe",
                        str(recipe_file),
                        "--local",
                        str(root / f"cache-{job}-{rank}"),
                        "--report-root",
                        str(root / "a"),
                        "--report-root",
                        str(root / "b"),
                        "--backend",
                        "local",
                        "--nodes",
                        str(nodes),
                        "--node-rank",
                        str(rank),
                        "--workers",
                        "2",
                        "--job-id",
                        job,
                    ]
                    result = subprocess.run(
                        command, capture_output=True, text=True, timeout=30
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
            reports = self.setup_reports(root, recipe, chunk_frames=32)
            summary = reports.read(
                "attempts/resumed/node0/summary.json", require_both=True
            )
            self.assertEqual(summary["phase"], "complete")
            self.assertEqual(summary["processed"], 3)
            self.assertEqual([row["scene_id"] for row in summary["scenes"]], names)
            self.assertEqual(sum(row["reused_frames"] for row in summary["scenes"]), 3)
            self.assertFalse(summary["training_ready"])


if __name__ == "__main__":
    unittest.main()
