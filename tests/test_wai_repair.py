"""Repair must pin metadata, preserve splits, and verify each newly written object."""

import hashlib
import importlib.util
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage
from fvtr.io.wai_repair import read_index, repair_scene, safe_relative

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "repair_cli", ROOT / "scripts/repair_wai_dataset.py"
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def fixture(root):
    source, target, reports = [root / name for name in ("source", "target", "reports")]
    frame = dict(
        frame_name="f1",
        image="images/f1.jpg",
        moge2_mask="mask/f1.png",
        mvsanywhere_depth="depth/f1.exr",
        mvsanywhere_depth_confidence="confidence/f1.exr",
    )
    meta = dict(
        scene_name="scene",
        dataset_name="dl3dv",
        frames=[frame],
        frame_modalities={
            key: dict(frame_key=key) for key in frame if key != "frame_name"
        },
        scene_modalities=dict(pairwise_covisibility=dict(scene_key="covis.npy")),
    )
    for path in (source, target):
        atomic_json(path / "scene/scene_meta.json", meta)
    paths = [frame[key] for key in frame if key != "frame_name"] + ["covis.npy"]
    for name in paths:
        p = source / "scene" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(("payload:" + name).encode())
    return source, target, reports, paths


class WAIRepairTest(unittest.TestCase):
    def test_multinode_completion_coverage_failure_and_new_topology(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, target, reports, paths = fixture(root)
            for base in (source, target):
                shutil.copytree(base / "scene", base / "scene2")
                meta_path = base / "scene2/scene_meta.json"
                meta = json.loads(meta_path.read_text())
                atomic_json(meta_path, dict(meta, scene_name="scene2"))
            raw = pickle.dumps(["scene", "scene2"])
            (target / "sequence_list.pkl").write_bytes(raw)
            recipe = root / "recipe.json"
            atomic_json(
                recipe,
                dict(
                    schema="fvtr-wai-repair-v1",
                    source=str(source),
                    target=str(target),
                    sequence_sha256=hashlib.sha256(raw).hexdigest(),
                ),
            )

            def commands(nodes, job):
                return [
                    [
                        sys.executable,
                        str(ROOT / "scripts/repair_wai_dataset.py"),
                        "--recipe",
                        str(recipe),
                        "--local",
                        str(reports),
                        "--backend",
                        "local",
                        "--report-root",
                        str(root / "mirror-a"),
                        "--report-root",
                        str(root / "mirror-b"),
                        "--nodes",
                        str(nodes),
                        "--node-rank",
                        str(rank),
                        "--job-id",
                        job,
                        "--exchange-root",
                        str(root / "exchange"),
                        "--wait-seconds",
                        "30",
                        "--apply",
                        "--verify-existing",
                    ]
                    for rank in range(nodes)
                ]

            def launch(nodes, job, expected_code):
                processes = [
                    subprocess.Popen(
                        command,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    for command in commands(nodes, job)
                ]
                try:
                    for process in processes:
                        stdout, stderr = process.communicate(timeout=45)
                        self.assertEqual(
                            process.returncode, expected_code, stdout + stderr
                        )
                finally:
                    for process in processes:
                        if process.poll() is None:
                            process.kill()
                        process.communicate()

            launch(3, "first-attempt", 0)
            for mirror in (root / "mirror-a", root / "mirror-b"):
                summaries = [
                    json.loads(p.read_text())
                    for p in mirror.rglob("global_summary.json")
                ]
                self.assertEqual(len(summaries), 3)
                self.assertTrue(
                    all(s["complete"] and s["scenes"] == 2 for s in summaries)
                )
                self.assertEqual(
                    sorted(s["assigned"] for s in summaries[0]["shards"]), [0, 1, 1]
                )
            reused = subprocess.run(
                commands(3, "first-attempt")[0],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(reused.returncode, 0)
            self.assertIn("already used", reused.stderr)
            (source / "scene" / paths[0]).unlink()
            launch(2, "second-attempt", 2)
            summaries = [
                json.loads(p.read_text())
                for p in (root / "mirror-b").rglob("global_summary.json")
            ]
            failed = [s for s in summaries if s["nodes"] == 2]
            self.assertEqual(len(failed), 2)
            self.assertTrue(all(not s["complete"] and s["scenes"] == 2 for s in failed))

    def test_cli_writes_both_reports_and_returns_failure_for_bad_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, target, reports, paths = fixture(root)
            raw = pickle.dumps(["scene"])
            (target / "sequence_list.pkl").write_bytes(raw)
            recipe = root / "recipe.json"
            atomic_json(
                recipe,
                dict(
                    schema="fvtr-wai-repair-v1",
                    source=str(source),
                    target=str(target),
                    sequence_sha256=hashlib.sha256(raw).hexdigest(),
                ),
            )
            command = [
                sys.executable,
                str(ROOT / "scripts/repair_wai_dataset.py"),
                "--recipe",
                str(recipe),
                "--local",
                str(reports),
                "--backend",
                "local",
                "--report-root",
                str(root / "mirror-a"),
                "--report-root",
                str(root / "mirror-b"),
                "--apply",
                "--verify-existing",
            ]
            result = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for mirror in (root / "mirror-a", root / "mirror-b"):
                summary = json.loads(next(mirror.rglob("summary.json")).read_text())
                self.assertTrue(summary["complete"])
                self.assertEqual(summary["statuses"], {"payloads_present": 1})
                self.assertEqual(
                    json.loads(
                        next(mirror.rglob("publication_status.json")).read_text()
                    )["status"],
                    "synced",
                )
            (source / "scene" / paths[0]).unlink()
            result = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            summary = json.loads(
                next((root / "mirror-b").rglob("summary.json")).read_text()
            )
            self.assertFalse(summary["complete"])
            self.assertEqual(summary["statuses"], {"failed": 1})

    def test_plan_apply_restart_and_existing_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target, reports, paths = fixture(Path(temp))
            storage = Storage("local")
            plan = repair_scene(storage, str(source), str(target), "scene", reports)
            self.assertEqual(plan["status"], "planned")
            self.assertEqual(plan["missing"], len(paths))
            self.assertFalse((target / "scene" / paths[0]).exists())
            copied = repair_scene(
                storage,
                str(source),
                str(target),
                "scene",
                reports,
                apply=True,
                verify_existing=True,
            )
            self.assertEqual(copied["copied"], len(paths))
            self.assertTrue(copied["fully_checksummed"])
            repeated = repair_scene(
                storage,
                str(source),
                str(target),
                "scene",
                reports,
                apply=True,
                verify_existing=True,
            )
            self.assertEqual(repeated["copied"], 0)
            self.assertEqual(repeated["verified_existing"], len(paths))
            damaged = target / "scene" / paths[0]
            damaged.write_bytes(b"wrong")
            failed = repair_scene(
                storage,
                str(source),
                str(target),
                "scene",
                reports,
                apply=True,
                verify_existing=True,
            )
            self.assertEqual(failed["status"], "failed")
            self.assertIn("not overwritten", failed["error"])
            self.assertEqual(damaged.read_bytes(), b"wrong")

    def test_metadata_or_source_failure_cannot_write_payloads(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target, reports, paths = fixture(Path(temp))
            storage = Storage("local")
            meta_path = target / "scene/scene_meta.json"
            original = json.loads(meta_path.read_text())
            atomic_json(meta_path, dict(original, version="different"))
            result = repair_scene(
                storage, str(source), str(target), "scene", reports, apply=True
            )
            self.assertIn("metadata differ", result["error"])
            atomic_json(meta_path, original)
            (source / "scene" / paths[0]).unlink()
            result = repair_scene(
                storage, str(source), str(target), "scene", reports, apply=True
            )
            self.assertIn("Source missing", result["error"])
            self.assertFalse(any((target / "scene" / p).exists() for p in paths))

    def test_new_copy_corruption_is_not_success(self):
        class CorruptStorage(Storage):
            def copy(self, source, destination):
                super().copy(source, destination)
                Path(destination).write_bytes(b"corrupt")

        with tempfile.TemporaryDirectory() as temp:
            source, target, reports, _ = fixture(Path(temp))
            result = repair_scene(
                CorruptStorage("local"),
                str(source),
                str(target),
                "scene",
                reports,
                apply=True,
            )
            self.assertEqual(result["status"], "failed")
            self.assertIn("SHA256 mismatch", result["error"])

    def test_unknown_list_sizes_empty_target_and_interrupted_copy_restart(self):
        class UnknownSizeStorage(Storage):
            interrupted = False

            def list(self, *args, **kwargs):
                return [dict(row, size=None) for row in super().list(*args, **kwargs)]

            def copy(self, source, destination):
                if not self.interrupted:
                    self.interrupted = True
                    raise IOError("simulated connection failure before write")
                super().copy(source, destination)

        with tempfile.TemporaryDirectory() as temp:
            source, target, reports, paths = fixture(Path(temp))
            empty = target / "scene" / paths[0]
            empty.parent.mkdir(parents=True, exist_ok=True)
            empty.touch()
            storage = UnknownSizeStorage("local")
            failed = repair_scene(
                storage,
                str(source),
                str(target),
                "scene",
                reports,
                apply=True,
                verify_existing=True,
            )
            self.assertEqual(failed["status"], "failed")
            self.assertFalse(failed["fully_checksummed"])
            resumed = repair_scene(
                storage,
                str(source),
                str(target),
                "scene",
                reports,
                apply=True,
                verify_existing=True,
            )
            self.assertTrue(resumed["fully_checksummed"])
            self.assertEqual(resumed["copied"], len(paths))
            self.assertGreater(empty.stat().st_size, 0)

    def test_data_only_index_and_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sequence_list.pkl"

            def load(value):
                raw = pickle.dumps(value)
                path.write_bytes(raw)
                return read_index(
                    Storage("local"), temp, hashlib.sha256(raw).hexdigest()
                )

            self.assertEqual(load(["b", "a"]), ["a", "b"])
            for value in (["a", "a"], ["../escape"], [], eval):
                with self.assertRaises(ValueError):
                    load(value)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                read_index(Storage("local"), temp, "0" * 64)
        for value in (
            "../x",
            "x/../y",
            "x//y",
            "/absolute",
            "C:/x",
            "x\\y",
            "x?y",
            "x#y",
        ):
            with self.assertRaises(ValueError):
                safe_relative(value)
        names = [str(i) for i in range(17)]
        for nodes in (1, 2, 3, 5):
            shards = [cli.select_shard(names, nodes, rank) for rank in range(nodes)]
            self.assertEqual(
                sorted(x for shard in shards for x in shard), sorted(names)
            )
        with self.assertRaises(ValueError):
            cli.select_shard(names, 3, 3)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            cli.validate_recipe(
                dict(
                    schema="fvtr-wai-repair-v1",
                    source="obs://b/a",
                    target="obs://b/a/sub",
                    sequence_sha256="0" * 64,
                )
            )

    def test_sdk_copy_and_missing_distinguished_from_permission_errors(self):
        storage = Storage("obs")
        client = Mock()
        storage._client = lambda: ("obs", client)
        client.copyObject.return_value = SimpleNamespace(status=200, body={})
        storage.copy("obs://source/a", "obs://dest/b")
        client.copyObject.assert_called_once_with("source", "a", "dest", "b")
        client.getObjectMetadata.return_value = SimpleNamespace(status=404)
        self.assertIsNone(storage.object_size("obs://dest/b"))
        client.getObjectMetadata.return_value = SimpleNamespace(
            status=403, errorCode="AccessDenied"
        )
        with self.assertRaisesRegex(IOError, "403"):
            storage.object_size("obs://dest/b")
        client.getObjectMetadata.return_value = SimpleNamespace(
            status=200, body=SimpleNamespace(contentLength=123)
        )
        self.assertEqual(storage.object_size("obs://dest/b"), 123)
        storage._client = lambda: ("mox", client)
        client.exists.return_value = True
        client.get_size.return_value = 321
        self.assertEqual(storage.object_size("obs://dest/b"), 321)
        client.exists.return_value = False
        self.assertIsNone(storage.object_size("obs://dest/b"))


if __name__ == "__main__":
    unittest.main()
