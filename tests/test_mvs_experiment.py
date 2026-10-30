"""Local multi-node preparation checks; no OBS, NPU, or production dataset use."""

import copy
import json
import pickle
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import OpenEXR
import torch
from PIL import Image

from fvtr.data.mvs_synth import MVSSynthOnline
from fvtr.geometry import normalize_targets
from fvtr.io import mvs_experiment as mvs
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage


class MVSPreparationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        self.source.mkdir()
        self.roots = [str(self.base / "out-a"), str(self.base / "out-b")]
        self.local = self.base / "local"
        self.recipe = mvs.make_recipe(str(self.source))
        self.recipe.update(
            scene_ids=["0000", "0001"],
            frames_per_scene=10,
            content_resolution=[24, 32],
            resolution=[32, 32],
            validation_scenes=1,
        )
        self.recipe["source_index_sha256"] = mvs.fingerprint(self.recipe["scene_ids"])
        (self.source / "sequence_list.pkl").write_bytes(
            pickle.dumps(self.recipe["scene_ids"])
        )
        for scene in self.recipe["scene_ids"]:
            (self.source / scene / "images").mkdir(parents=True)
            (self.source / scene / "depth").mkdir()
            frames = []
            for i in range(10):
                name = f"{i:04d}"
                pose = np.eye(4)
                pose[0, 3] = i * 0.001
                entry = dict(
                    frame_name=name,
                    image=f"images/{name}.png",
                    depth=f"depth/{name}.exr",
                    file_path=f"images/{name}.png",
                    h=24,
                    w=32,
                    fl_x=20.0,
                    fl_y=20.0,
                    cx=16.0,
                    cy=12.0,
                    transform_matrix=pose.tolist(),
                )
                frames.append(entry)
                Image.fromarray(np.full((24, 32, 3), i, dtype=np.uint8)).save(
                    self.source / scene / entry["image"]
                )
                with OpenEXR.File(
                    {}, {"Y": np.full((24, 32), 2, dtype=np.float32)}
                ) as exr:
                    exr.write(str(self.source / scene / entry["depth"]))
            atomic_json(
                self.source / scene / "scene_meta.json",
                dict(
                    dataset_name="mvs_synth",
                    scene_name=scene,
                    camera_model="PINHOLE",
                    camera_convention="opencv",
                    scale_type="metric",
                    shared_intrinsics=False,
                    frames=frames,
                ),
            )
        self.storage = Storage("local", retries=1)

    def prepare(self, nodes=1, rank=0, attempt="test", local=None, **extra):
        return mvs.prepare_inputs(
            self.roots,
            local or self.local,
            nodes=nodes,
            node_rank=rank,
            attempt_id=attempt,
            workers=1,
            timeout=5,
            interval=0.01,
            backend="local",
            recipe=self.recipe,
            storage=self.storage,
            **extra,
        )

    def audit(self, rank=0, nodes=1):
        return mvs.audit_shard(
            self.storage, self.roots, self.local, self.recipe, rank, nodes, 1
        )

    def test_production_split_is_fixed_108_12_and_disjoint(self):
        recipe = mvs.make_recipe()
        split = mvs.fixed_split(recipe)
        self.assertEqual(len(split), 120)
        self.assertEqual(list(split.values()).count("val"), 12)
        self.assertEqual(list(split.values()).count("train"), 108)
        self.assertEqual(mvs.fingerprint(recipe["scene_ids"]), mvs.INDEX_SHA256)
        self.assertEqual(split, mvs.fixed_split(copy.deepcopy(recipe)))
        self.assertEqual(recipe["content_resolution"], [1080, 1920])
        self.assertEqual(recipe["resolution"], [1088, 1920])
        self.assertEqual(recipe["builder_version"], 2)
        self.assertEqual(
            recipe["depth_validity"], "finite_and_positive_no_quantile_clip"
        )

    def test_safe_index_rejects_wrong_order_and_executable_pickle(self):
        self.assertEqual(
            mvs.read_source_index(self.storage, self.recipe)["scenes"],
            self.recipe["scene_ids"],
        )
        path = self.source / "sequence_list.pkl"
        path.write_bytes(pickle.dumps(list(reversed(self.recipe["scene_ids"]))))
        with self.assertRaisesRegex(ValueError, "sequence index"):
            mvs.read_source_index(self.storage, self.recipe)
        path.write_bytes(b"cos\nsystem\n(S'echo BAD'\ntR.")
        with self.assertRaisesRegex(ValueError, "Executable"):
            mvs.read_source_index(self.storage, self.recipe)

    def test_two_nodes_publish_paired_windows_and_reuse_different_topology(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(self.prepare, 2, rank, "two", self.base / f"local{rank}")
                for rank in range(2)
            ]
            ready = [future.result() for future in futures]
        self.assertEqual(ready[0], ready[1])
        root = self.base / "local0"
        one = json.loads((root / mvs.FILES[2]).read_text())
        two = json.loads((root / mvs.FILES[1]).read_text())
        self.assertEqual(len(two["windows"]), 4)
        self.assertEqual(
            [r["frame_ids"][0] for r in one["windows"]],
            [r["frame_ids"][0] for r in two["windows"]],
        )
        self.assertTrue(two["verification"]["normalized_geometry_checked"])
        self.assertEqual(two["data_transform"]["padding_tblr"], [4, 4, 0, 0])
        with patch.object(
            mvs, "audit_shard", side_effect=AssertionError("must reuse pinned ready")
        ):
            self.assertEqual(self.prepare(attempt="reuse"), ready[0])
        dataset = MVSSynthOnline(
            self.local / mvs.FILES[0],
            "val",
            views=2,
            resolution=(32, 32),
            content_resolution=(24, 32),
            backend="local",
        )
        self.assertEqual(tuple(dataset[0]["depth"].shape), (2, 32, 32))

    def test_complete_scene_cache_resumes_and_repairs_corrupt_mirror(self):
        first = self.audit()
        cache = next((self.local / "preparation-cache").rglob("*.json"))
        relative = cache.relative_to(self.local)
        cache.write_text("corrupt")
        (Path(self.roots[0]) / relative).write_text("corrupt")
        with patch.object(
            mvs,
            "_audit_scene",
            side_effect=AssertionError("cached scenes must not decode"),
        ):
            second = self.audit()
        self.assertEqual(first, second)
        self.assertEqual(
            cache.read_bytes(), (Path(self.roots[1]) / relative).read_bytes()
        )

    def test_both_cache_hashes_corrupt_is_fatal(self):
        self.audit()
        cache = next((self.local / "preparation-cache").rglob("*.json"))
        relative = cache.relative_to(self.local)
        for path in (cache, *(Path(root) / relative for root in self.roots)):
            value = json.loads(path.read_text())
            value["status"] = "tampered"
            atomic_json(path, value)
        report = self.audit()
        self.assertEqual(report["status"], "failed")
        self.assertEqual(len(report["failures"]), 1)
        self.assertIn("checksum", report["failures"][0]["error"])

    def test_corrupt_source_is_not_excluded_or_published(self):
        (self.source / "0000" / "depth" / "0003.exr").write_bytes(b"broken EXR")
        with self.assertRaisesRegex(ValueError, "without exclusions"):
            self.prepare()
        self.assertFalse((Path(self.roots[0]) / "ready.json").exists())
        report = json.loads((self.local / "audit" / "node0.json").read_text())
        self.assertEqual(report["failures"][0]["kind"], "fatal_no_exclusion")
        self.assertEqual(len(report["scenes"]), 1)

    def test_missing_source_io_fails_without_replacement(self):
        (self.source / "0000" / "images" / "0003.png").unlink()
        report = self.audit()
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["failures"][0]["scene_id"], "0000")
        self.assertNotIn("0000", [row["scene"]["id"] for row in report["scenes"]])

    def test_native_shape_mismatch_fails(self):
        path = self.source / "0000" / "depth" / "0000.exr"
        with OpenEXR.File({}, {"Y": np.ones((12, 16), dtype=np.float32)}) as exr:
            exr.write(str(path))
        self.assertEqual(self.audit()["status"], "failed")

    def test_sparse_invalid_depth_publishes_and_is_masked_before_normalizing(self):
        scene_id = next(
            name
            for name, split in mvs.fixed_split(self.recipe).items()
            if split == "val"
        )
        path = self.source / scene_id / "depth" / "0000.exr"
        depth = np.full((24, 32), 2, dtype=np.float32)
        depth[0, :5] = [np.nan, np.inf, -np.inf, 0, -1]
        with OpenEXR.File({}, {"Y": depth}) as exr:
            exr.write(str(path))
        original = path.read_bytes()

        self.prepare()
        for root in self.roots:
            self.assertTrue((Path(root) / "ready.json").is_file())
        audit = json.loads((self.local / "audit" / "mvs_audit.json").read_text())
        self.assertEqual(audit["verified_scenes"], 2)
        self.assertEqual(audit["verified_frames"], 20)
        self.assertEqual(audit["exclusions"], [])
        scene = next(row for row in audit["scenes"] if row["scene"]["id"] == scene_id)
        frame = next(row for row in scene["frame_audit"] if row["frame_id"] == "0000")
        self.assertEqual(
            frame["pixel_counts"],
            dict(
                total=768,
                valid=763,
                nan=1,
                positive_inf=1,
                negative_inf=1,
                finite_nonpositive=2,
            ),
        )
        self.assertAlmostEqual(frame["finite_fraction"], 765 / 768)
        self.assertAlmostEqual(frame["valid_fraction"], 763 / 768)
        self.assertEqual(frame["positive_depth_min"], 2)
        self.assertEqual(frame["positive_depth_max"], 2)

        dataset = MVSSynthOnline(
            self.local / mvs.FILES[0],
            "val",
            views=2,
            resolution=(32, 32),
            content_resolution=(24, 32),
            backend="local",
        )
        sample = dataset._load_window(dataset.scenes[0], [0, 1], 0)
        self.assertFalse(sample["valid"][0, 4, :5].any())
        self.assertEqual(sample["depth"][0, 4, :5].tolist(), [0] * 5)
        self.assertTrue(torch.isfinite(sample["depth"]).all())
        normalized = normalize_targets(
            {
                key: sample[key].unsqueeze(0)
                for key in ("depth", "valid", "intrinsics", "camera_to_world")
            }
        )
        for key in ("depth", "points", "scale", "extrinsics"):
            self.assertTrue(torch.isfinite(normalized[key]).all(), key)
        self.assertEqual(int(normalized["valid"].sum()), 2 * 768 - 5)
        self.assertEqual(path.read_bytes(), original)

    def test_low_valid_and_empty_frames_are_all_reported_without_publication(self):
        originals = {}
        for frame_id, valid_count in (("0000", 50), ("0001", 0)):
            path = self.source / "0000" / "depth" / f"{frame_id}.exr"
            depth = np.full((24, 32), np.inf, dtype=np.float32)
            depth.flat[:valid_count] = 2
            with OpenEXR.File({}, {"Y": depth}) as exr:
                exr.write(str(path))
            originals[path] = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "without exclusions"):
            self.prepare()
        for root in self.roots:
            self.assertFalse((Path(root) / "ready.json").exists())
        report = json.loads((self.local / "audit" / "node0.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual([row["scene_id"] for row in report["failures"]], ["0000"])
        failure = report["failures"][0]
        self.assertEqual(failure["kind"], "fatal_no_exclusion")
        self.assertEqual(
            [row["frame_id"] for row in failure["depth_failures"]], ["0000", "0001"]
        )
        for row, expected_valid in zip(failure["depth_failures"], (50, 0)):
            self.assertEqual(row["pixel_counts"]["valid"], expected_valid)
            self.assertEqual(row["pixel_counts"]["total"], 768)
            self.assertEqual(row["pixel_counts"]["positive_inf"], 768 - expected_valid)
            self.assertAlmostEqual(row["valid_fraction"], expected_valid / 768)
            self.assertEqual(row["min_valid_fraction"], 0.1)
        self.assertIn("valid_fraction", failure["error"])
        self.assertNotIn("0000", [row["scene"]["id"] for row in report["scenes"]])
        for path, original in originals.items():
            self.assertEqual(path.read_bytes(), original)

    def test_duplicate_camera_pairs_replaced_before_fixing(self):
        meta = json.loads((self.source / "0000" / "scene_meta.json").read_text())
        entries = {row["frame_name"]: row for row in meta["frames"]}
        entries["0001"]["transform_matrix"] = entries["0000"]["transform_matrix"]
        anchors, rejected = mvs.paired_anchors(entries, self.recipe)
        self.assertEqual(rejected[0]["frame_ids"], ["0000", "0001"])
        self.assertNotIn(["0000", "0001"], anchors)
        for entry in entries.values():
            entry["transform_matrix"] = np.eye(4).tolist()
        with self.assertRaisesRegex(ValueError, "distinct-camera"):
            mvs.paired_anchors(entries, self.recipe)

    def test_aggregation_rejects_missing_scene(self):
        report = self.audit()
        report["scenes"].pop()
        with self.assertRaisesRegex(ValueError, "omitted"):
            mvs.merge_shards(self.recipe, [report])

    def test_failed_node_broadcasts_to_other_node(self):
        (self.source / "0000" / "depth" / "0003.exr").write_bytes(b"corrupt")
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(self.prepare, 2, rank, "failed", self.base / f"fail{rank}")
                for rank in range(2)
            ]
            errors = []
            for future in futures:
                with self.assertRaises((ValueError, RuntimeError)) as caught:
                    future.result()
                errors.append(str(caught.exception))
        self.assertTrue(any("node 0 failed" in error for error in errors))
        self.assertFalse((Path(self.roots[0]) / "ready.json").exists())

    def test_missing_node_has_bounded_timeout(self):
        with self.assertRaisesRegex(TimeoutError, "Timed out"):
            mvs.prepare_inputs(
                self.roots,
                self.local,
                nodes=2,
                node_rank=0,
                attempt_id="timeout",
                workers=1,
                timeout=0.05,
                interval=0.01,
                backend="local",
                recipe=self.recipe,
                storage=self.storage,
            )
        statuses = list((Path(self.roots[1]) / "preparation").rglob("node0.json"))
        self.assertEqual(json.loads(statuses[0].read_text())["status"], "failed")

    def test_window_transform_tampering_rejected(self):
        self.prepare()
        path = self.local / mvs.FILES[1]
        windows = json.loads(path.read_text())
        windows["data_transform"]["padding_tblr"] = [0, 8, 0, 0]
        atomic_json(path, windows)
        with self.assertRaisesRegex(ValueError, "evaluation windows"):
            mvs.validate_payload(self.local, self.recipe)

    def test_dual_write_attempts_second_after_first_failure(self):
        class BrokenStorage(Storage):
            def __init__(self):
                super().__init__("local", retries=1)
                self.attempts = []

            def copy(self, source, destination):
                self.attempts.append(destination)
                if "/out-a/" in destination.replace("\\", "/"):
                    raise IOError("first destination unavailable")
                super().copy(source, destination)

        storage = BrokenStorage()
        with self.assertRaisesRegex(IOError, "dual publication"):
            mvs._write_dual(
                storage,
                self.roots,
                self.local / "receipt.json",
                "receipts/test.json",
                {"ok": True},
            )
        self.assertEqual(len(storage.attempts), 2)
        self.assertTrue((Path(self.roots[1]) / "receipts/test.json").is_file())

    def test_ready_repairs_partial_publication_and_pins_source_hashes(self):
        ready = self.prepare()
        (Path(self.roots[0]) / "ready.json").unlink()
        target = Path(self.roots[0]) / ready["snapshot"] / mvs.FILES[1]
        target.write_text("broken")
        self.assertEqual(self.prepare(attempt="repair"), ready)
        self.assertEqual(
            (Path(self.roots[0]) / ready["snapshot"] / mvs.FILES[1]).read_bytes(),
            (Path(self.roots[1]) / ready["snapshot"] / mvs.FILES[1]).read_bytes(),
        )
        manifest = json.loads((self.local / mvs.FILES[0]).read_text())
        val = next(row for row in manifest["scenes"] if row["split"] == "val")
        (self.source / val["id"] / "images" / "0000.png").write_bytes(
            b"changed after audit"
        )
        dataset = MVSSynthOnline(
            self.local / mvs.FILES[0],
            "val",
            views=2,
            resolution=(32, 32),
            content_resolution=(24, 32),
            backend="local",
        )
        with self.assertRaisesRegex(ValueError, "SHA256"):
            dataset._load_window(dataset.scenes[0], [0, 1], 0)


if __name__ == "__main__":
    unittest.main()
