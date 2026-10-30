"""Local ScanNet++ preparation failure/coverage tests, not real OBS/NPU evidence."""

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

from fvtr.data.scannetpp import ScanNetPPOnline
from fvtr.io import scannet_experiment as sc
from fvtr.io.artifacts import atomic_json
from fvtr.io.storage import Storage


class ScanNetPreparationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / "source"
        self.source.mkdir()
        self.roots = [str(self.base / "mirror-a"), str(self.base / "mirror-b")]
        self.local = self.base / "local"
        self.recipe = sc.make_recipe(str(self.source))
        self.recipe.update(
            scene_ids=["aa00", "bb01", "cc02"],
            validation_scenes=1,
            evaluation_scenes=1,
            content_resolution=[32, 40],
            resolution=[40, 48],
        )
        self.recipe["source_index_sha256"] = sc.fingerprint(self.recipe["scene_ids"])
        (self.source / "sequence_list.pkl").write_bytes(
            pickle.dumps(self.recipe["scene_ids"])
        )
        for name in self.recipe["scene_ids"]:
            for folder in ("images", "anon_masks", "rendered_depth", "covisibility/v0"):
                (self.source / name / folder).mkdir(parents=True)
            frames = []
            for i in range(10):
                frame = f"DSC{i:05d}"
                pose = np.eye(4)
                pose[0, 3] = i * 0.001
                entry = dict(
                    frame_name=frame,
                    image=f"images/{frame}.jpg",
                    file_path=f"images/{frame}.jpg",
                    anon_mask=f"anon_masks/{frame}.jpg",
                    rendered_depth=f"rendered_depth/{frame}.exr",
                    transform_matrix=pose.tolist(),
                    is_bad=i == 1,
                    _is_interpolated=i == 4,
                )
                frames.append(entry)
                Image.fromarray(np.full((32, 40, 3), i * 10, np.uint8)).save(
                    self.source / name / entry["image"]
                )
                Image.fromarray(np.full((32, 40), 255, np.uint8)).save(
                    self.source / name / entry["anon_mask"]
                )
                depth = np.full((32, 40), 2, np.float32)
                if i == 7:
                    depth[:30] = 0
                with OpenEXR.File({}, {"Y": depth}) as exr:
                    exr.write(str(self.source / name / entry["rendered_depth"]))
            covisibility = np.full((10, 10), 80, np.float32)
            np.fill_diagonal(covisibility, 100)
            covpath = "covisibility/v0/pairwise_covisibility--10x10.npy"
            np.save(self.source / name / covpath, covisibility)
            atomic_json(
                self.source / name / "scene_meta.json",
                dict(
                    dataset_name="scannetppv2",
                    scene_name=name,
                    camera_model="PINHOLE",
                    camera_convention="opencv",
                    scale_type="metric",
                    shared_intrinsics=True,
                    h=32,
                    w=40,
                    fl_x=24.0,
                    fl_y=24.0,
                    cx=20.0,
                    cy=16.0,
                    frames=frames,
                    scene_modalities={
                        "pairwise_covisibility": {
                            "scene_key": covpath,
                            "format": "mmap",
                        }
                    },
                ),
            )
        self.storage = Storage("local", retries=1)

    def prepare(self, rank=0, nodes=1, attempt="one", local=None):
        return sc.prepare_inputs(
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
        )

    def audit(self):
        return sc.audit_shard(
            self.storage, self.roots, self.local, self.recipe, 0, 1, 1
        )

    def row(self, reference):
        return json.loads((self.local / reference["receipt_path"]).read_text())

    def test_production_index_split_and_native_policy(self):
        recipe = sc.make_recipe()
        self.assertEqual(len(recipe["scene_ids"]), 956)
        self.assertEqual(sc.fingerprint(recipe["scene_ids"]), sc.INDEX_SHA256)
        split = sc.fixed_split(recipe)
        self.assertEqual(list(split.values()).count("train"), 860)
        self.assertEqual(list(split.values()).count("val"), 96)
        self.assertEqual(recipe["content_resolution"], [1168, 1752])
        self.assertEqual(recipe["resolution"], [1216, 1792])
        self.assertEqual(recipe["min_valid_fraction"], 0.1)
        self.assertEqual(recipe["evaluation_scenes"] * recipe["windows_per_scene"], 48)

    def test_source_index_rejects_mismatch_and_pickle_code(self):
        self.assertEqual(
            sc.read_source_index(self.storage, self.recipe)["scenes"],
            self.recipe["scene_ids"],
        )
        path = self.source / "sequence_list.pkl"
        path.write_bytes(pickle.dumps(list(reversed(self.recipe["scene_ids"]))))
        with self.assertRaisesRegex(ValueError, "sequence index"):
            sc.read_source_index(self.storage, self.recipe)
        path.write_bytes(b"cos\nsystem\n(S'echo BAD'\ntR.")
        with self.assertRaisesRegex(ValueError, "Executable"):
            sc.read_source_index(self.storage, self.recipe)

    def test_quality_exclusions_preserve_original_ordinals(self):
        report = self.audit()
        self.assertFalse(report["failures"])
        row = self.row(report["scenes"][0])
        self.assertEqual(row["source_frame_count"], 10)
        self.assertEqual(len(row["frame_audit"]), 8)
        self.assertEqual(
            [r["source_index"] for r in row["frame_exclusions"]], [1, 4, 7]
        )
        self.assertEqual(
            list(row["scene"]["source_indices"].values()), [0, 2, 3, 5, 6, 8, 9]
        )
        self.assertIn(["DSC00000", "DSC00002"], row["scene"]["training_pairs"])
        self.assertNotIn(["DSC00000", "DSC00009"], row["scene"]["training_pairs"])
        self.assertNotIn("DSC00007", row["scene"]["frames"])

    def test_covisibility_counts_are_normalized_both_directions(self):
        name = self.recipe["scene_ids"][0]
        raw = (self.source / name / "scene_meta.json").read_bytes()
        from fvtr.data.scannetpp import validate_scene_metadata

        entries = validate_scene_metadata(json.loads(raw), name)
        matrix = np.full((10, 10), 0.1, np.float32)
        np.fill_diagonal(matrix, 100)
        matrix[0, 2], matrix[2, 0] = 80, 10
        pairs, _ = sc.eligible_pairs(entries, matrix, self.recipe)
        self.assertNotIn(["DSC00000", "DSC00002"], pairs)
        matrix[2, 0] = 50
        pairs, _ = sc.eligible_pairs(entries, matrix, self.recipe)
        self.assertIn(["DSC00000", "DSC00002"], pairs)

    def test_missing_or_corrupt_payload_remains_fatal(self):
        path = self.source / "aa00/images/DSC00000.jpg"
        path.write_bytes(b"broken jpeg")
        report = self.audit()
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["failures"][0]["kind"], "fatal_source_error")
        self.assertIn("decode failed", report["failures"][0]["error"])
        self.assertFalse((Path(self.roots[0]) / "ready.json").exists())

    def test_excluded_flagged_payloads_need_not_be_loaded(self):
        (self.source / "aa00/images/DSC00001.jpg").unlink()
        self.assertFalse(self.audit()["failures"])

    def test_covisibility_corruption_is_fatal_not_quality_exclusion(self):
        path = self.source / "aa00/covisibility/v0/pairwise_covisibility--10x10.npy"
        np.save(path, np.array([{}], dtype=object))
        report = self.audit()
        self.assertEqual(report["status"], "failed")
        self.assertIn("allow_pickle=False", report["failures"][0]["error"])

    def test_two_nodes_nested_windows_and_sharded_reader(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(self.prepare, rank, 2, "two", self.base / f"local{rank}")
                for rank in range(2)
            ]
            ready = [future.result() for future in futures]
        self.assertEqual(ready[0], ready[1])
        local = self.base / "local0"
        one = json.loads((local / sc.FILES[2]).read_text())
        two = json.loads((local / sc.FILES[1]).read_text())
        self.assertEqual(len(two["windows"]), 4)
        self.assertEqual(
            [r["frame_ids"][0] for r in one["windows"]],
            [r["frame_ids"][0] for r in two["windows"]],
        )
        manifest = json.loads((local / sc.FILES[0]).read_text())
        self.assertNotIn("frame_entries", manifest["scenes"][0])
        self.assertNotIn("training_pairs", manifest["scenes"][0])
        dataset = ScanNetPPOnline(
            local / sc.FILES[0],
            "val",
            views=2,
            window_manifest=local / sc.FILES[1],
            resolution=(40, 48),
            content_resolution=(32, 40),
            backend="local",
        )
        batch = dataset[0]
        self.assertEqual(tuple(batch["depth"].shape), (2, 40, 48))
        self.assertGreaterEqual(
            int(batch["frame_indices"][1] - batch["frame_indices"][0]), 1
        )
        with patch.object(
            sc, "audit_shard", side_effect=AssertionError("published snapshot reused")
        ):
            self.assertEqual(self.prepare(attempt="reuse"), ready[0])

    def test_scene_cache_reuse_and_metadata_change_invalidation(self):
        first = self.audit()
        with patch.object(
            sc, "_audit_scene", side_effect=AssertionError("no decode on cache")
        ):
            self.assertEqual(self.audit(), first)
        path = self.source / "aa00/scene_meta.json"
        meta = json.loads(path.read_text())
        meta["frames"][0]["is_bad"] = True
        atomic_json(path, meta)
        second = self.audit()
        self.assertNotEqual(
            first["scenes"][0]["identity"], second["scenes"][0]["identity"]
        )

    def test_quality_gate_records_exclusions_but_refuses_tiny_training_set(self):
        train = next(
            name
            for name, split in sc.fixed_split(self.recipe).items()
            if split == "train"
        )
        path = self.source / train / "scene_meta.json"
        meta = json.loads(path.read_text())
        for frame in meta["frames"]:
            frame["is_bad"] = True
        atomic_json(path, meta)
        with self.assertRaisesRegex(ValueError, "quality coverage gate"):
            self.prepare()
        self.assertFalse((Path(self.roots[0]) / "ready.json").exists())
        failed = (
            Path(self.roots[0])
            / f"quality-reports/{sc.fingerprint(self.recipe)}/failed.json"
        )
        self.assertTrue(failed.exists())
        report = json.loads(failed.read_text())["audit"]
        self.assertIn(
            dict(scene_id=train, reason="no_eligible_pair"), report["exclusions"]
        )

    def test_record_corruption_and_unjustified_ordinal_change_rejected(self):
        self.prepare()
        manifest = json.loads((self.local / sc.FILES[0]).read_text())
        record = self.local / "manifests" / manifest["scenes"][0]["record_path"]
        record.write_text("corrupted")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            sc.validate_payload(self.local, self.recipe)

    def test_warm_cache_cannot_hide_dynamic_bundle_omission(self):
        self.prepare()
        path = self.local / "bundle.json"
        bundle = json.loads(path.read_text())
        bundle["files"] = [
            item
            for item in bundle["files"]
            if not item["path"].startswith("manifests/records/")
        ]
        atomic_json(path, bundle)
        with self.assertRaisesRegex(ValueError, "bundle omits"):
            sc.validate_payload(self.local, self.recipe)

    def test_shard_coverage_cannot_drop_scene(self):
        report = self.audit()
        changed = copy.deepcopy(report)
        changed["scenes"].pop()
        with self.assertRaisesRegex(ValueError, "omitted"):
            sc.merge_shards(self.recipe, [changed])


if __name__ == "__main__":
    unittest.main()
