"""ScanNet++ native pixels, flagged frames, audited pairs and immutable records."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import OpenEXR
import torch
from PIL import Image
from torch.utils.data import default_collate

from fvtr.data.factory import create_dataset
from fvtr.data.scannetpp import (
    MODALITIES,
    SCHEMA,
    SUPERVISION,
    ScanNetPPOnline,
    data_transform_sha256,
    data_transform_spec,
    load_frame,
    transform_frame,
    validate_scene_metadata,
)
from fvtr.data.sampling import InsufficientGeometryError
from fvtr.geometry import normalize_targets, unproject
from fvtr.io.storage import Storage


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


class ScanNetPPTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.content, self.resolution = (20, 30), (24, 32)
        self.depth = np.full(self.content, 2, dtype=np.float32)
        self.depth[0, :5] = [0, -1, np.inf, np.nan, 60000]
        y, x = np.indices(self.content)
        self.rgb = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
        self.spec = data_transform_spec(self.resolution, self.content)
        self.manifest = dict(
            schema=SCHEMA,
            roots=dict(source_root=str(self.root)),
            camera_model="PINHOLE",
            camera_convention="opencv",
            pose_type="camera_to_world",
            depth_type="z",
            scale_type="metric",
            data_transform=self.spec,
            data_transform_sha256=data_transform_sha256(self.spec),
            scenes=[],
        )
        for scene_id, split in (("aa00", "train"), ("bb01", "val")):
            entries, hashes = {}, {}
            for folder in ("images", "anon_masks", "rendered_depth"):
                (self.root / scene_id / folder).mkdir(parents=True)
            for ordinal in (0, 2, 9):
                frame_id = f"DSC{ordinal:05d}"
                pose = np.eye(4)
                pose[:3, 3] = [10 + ordinal / 10, -3, 5]
                entry = dict(
                    frame_name=frame_id,
                    source_index=ordinal,
                    image=f"images/{frame_id}.jpg",
                    anon_mask=f"anon_masks/{frame_id}.jpg",
                    rendered_depth=f"rendered_depth/{frame_id}.exr",
                    file_path=f"images/{frame_id}.jpg",
                    h=20,
                    w=30,
                    fl_x=21.0,
                    fl_y=22.0,
                    cx=13.0,
                    cy=9.0,
                    transform_matrix=pose.tolist(),
                    is_bad=False,
                    _is_interpolated=False,
                )
                entries[frame_id] = entry
                Image.fromarray(self.rgb).save(
                    self.root / scene_id / entry["image"], quality=100
                )
                Image.fromarray(np.full(self.content, 255, np.uint8)).save(
                    self.root / scene_id / entry["anon_mask"], quality=100
                )
                with OpenEXR.File({}, {"Y": self.depth}) as exr:
                    exr.write(str(self.root / scene_id / entry["rendered_depth"]))
                hashes[frame_id] = {
                    key: digest((self.root / scene_id / entry[key]).read_bytes())
                    for key in MODALITIES
                }
            frames = list(entries)
            self.manifest["scenes"].append(
                dict(
                    id=scene_id,
                    split=split,
                    frames=frames,
                    frame_entries=entries,
                    metadata_sha256="a" * 64,
                    payload_sha256=hashes,
                    source_indices={
                        name: entries[name]["source_index"] for name in frames
                    },
                    training_pairs=[[frames[0], frames[1]], [frames[1], frames[2]]],
                    pair_count=2,
                )
            )
        self.path = self.root / "manifest.json"
        self.save_manifest()

    def save_manifest(self):
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def dataset(self, split="train", **options):
        return create_dataset(
            dataset="scannetpp",
            manifest=self.path,
            split=split,
            content_resolution=self.content,
            resolution=self.resolution,
            backend="local",
            **options,
        )

    def test_scene_parallel_reads_only_owned_frames_preserving_global_identity(self):
        from fvtr.parallel import scene_layout, shard_scene_batch

        dataset = self.dataset()
        full = default_collate([dataset[13]])
        for rank in (0, 1):
            dataset.frame_partition = (rank, 2)
            with patch.object(dataset, "_load_frame", wraps=dataset._load_frame) as read:
                partial = default_collate([dataset[13]])
            self.assertEqual(read.call_count, 1)
            context = scene_layout(2, rank, 2, local_world_size=2)
            shard = shard_scene_batch(partial, context)
            self.assertEqual(shard["global_frame_ids"], full["frame_ids"])
            self.assertEqual(shard["local_reference_index"], 0 if rank == 0 else -1)
            for key in ("images", "depth", "valid", "intrinsics", "camera_to_world"):
                torch.testing.assert_close(shard[key], full[key][:, rank:rank+1], rtol=0, atol=0)

    def windows(self, views=2, **updates):
        frames = ["DSC00002", "DSC00009"][:views]
        spec = dict(
            schema="fvtr-eval-windows-v1",
            dataset="scannetpp",
            manifest_sha256=digest(self.path.read_bytes()),
            views=views,
            resolution=list(self.resolution),
            data_transform=self.spec,
            data_transform_sha256=data_transform_sha256(self.spec),
            windows=[dict(scene_id="bb01", frame_ids=frames)],
        )
        spec.update(updates)
        path = self.root / f"windows{views}.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        return path

    def raw_frame(self):
        scene = self.manifest["scenes"][0]
        return load_frame(
            Storage("local"),
            self.manifest["roots"],
            scene["id"],
            scene["frame_entries"]["DSC00000"],
            scene["payload_sha256"]["DSC00000"],
        )

    def refresh_payload_hash(self, scene, frame_id, modality):
        entry = scene["frame_entries"][frame_id]
        scene["payload_sha256"][frame_id][modality] = digest(
            (self.root / scene["id"] / entry[modality]).read_bytes()
        )
        self.save_manifest()

    def test_native_padding_keeps_pixels_noncentered_camera_and_rays(self):
        raw = self.raw_frame()
        frame = transform_frame(raw, self.resolution, self.content)
        np.testing.assert_array_equal(frame["rgb"][2:22, 1:31], raw["rgb"])
        np.testing.assert_array_equal(frame["depth"][2:22, 1:31], raw["depth"])
        np.testing.assert_array_equal(frame["valid"][2:22, 1:31], raw["valid"])
        np.testing.assert_array_equal(
            raw["intrinsics"], [[21, 0, 13], [0, 22, 9], [0, 0, 1]]
        )
        np.testing.assert_array_equal(
            frame["intrinsics"], [[21, 0, 14], [0, 22, 11], [0, 0, 1]]
        )
        self.assertFalse(frame["valid"][:2].any())
        self.assertFalse(frame["valid"][:, 0].any())
        torch.testing.assert_close(
            unproject(
                torch.from_numpy(frame["depth"]), torch.from_numpy(frame["intrinsics"])
            )[2:22, 1:31],
            unproject(
                torch.from_numpy(raw["depth"]), torch.from_numpy(raw["intrinsics"])
            ),
        )
        with self.assertRaisesRegex(ValueError, "crop/resize"):
            transform_frame(raw, (24, 32), (18, 30))

    def test_output_has_original_ordinal_reference_bytes_and_supervision(self):
        dataset = self.dataset()
        sample = dataset[4]
        self.assertIsInstance(dataset, ScanNetPPOnline)
        self.assertEqual(sample["images"].shape, (2, 3, 24, 32))
        self.assertEqual(sample["content_rect"].tolist(), [2, 1, 20, 30])
        self.assertEqual(sample["supervision"], SUPERVISION)
        self.assertEqual(sample["reference_index"], 0)
        self.assertEqual(sample["sample_index"], 4)
        self.assertEqual(sample["scene_id"], "aa00")
        scene = self.manifest["scenes"][0]
        self.assertIn(sample["frame_ids"], scene["training_pairs"])
        self.assertEqual(
            sample["frame_indices"].tolist(),
            [scene["source_indices"][name] for name in sample["frame_ids"]],
        )
        self.assertEqual(
            sample["bytes_read"],
            sum(
                (self.root / "aa00" / scene["frame_entries"][name][key]).stat().st_size
                for name in sample["frame_ids"]
                for key in MODALITIES
            ),
        )

    def test_index_determinism_uses_only_audited_pairs_not_retained_adjacency(self):
        dataset = self.dataset()
        choices = {tuple(dataset[i]["frame_indices"].tolist()) for i in range(12)}
        self.assertEqual(choices, {(0, 2), (2, 9)})
        for index in (1, 7, 1):
            torch.testing.assert_close(
                dataset[index]["frame_indices"], self.dataset()[index]["frame_indices"]
            )
        with self.assertRaisesRegex(ValueError, "mixed-view"):
            dataset[(1, 2)]

    def test_one_two_view_fixed_windows_preserve_reference_and_protocol(self):
        one = self.dataset("val", views=1, window_manifest=self.windows(1))[0]
        two = self.dataset("val", views=2, window_manifest=self.windows(2))[0]
        self.assertEqual(one["frame_ids"], ["DSC00002"])
        self.assertEqual(two["frame_ids"], ["DSC00002", "DSC00009"])
        self.assertEqual(two["frame_indices"].tolist(), [2, 9])
        torch.testing.assert_close(one["images"][0], two["images"][0])
        with self.assertRaisesRegex(ValueError, "transform"):
            self.dataset(
                "val", window_manifest=self.windows(data_transform_sha256="f" * 64)
            )
        path = self.windows(
            windows=[dict(scene_id="bb01", frame_ids=["DSC00000", "DSC00009"])]
        )
        with self.assertRaisesRegex(ValueError, "pair was not audited"):
            self.dataset("val", window_manifest=path)[0]

    def test_mask_white_valid_black_invalid_and_jpeg_midlevel_threshold(self):
        scene = self.manifest["scenes"][0]
        entry = scene["frame_entries"]["DSC00000"]
        for value, expected in ((0, 0), (127, 0), (128, 596), (255, 596)):
            with self.subTest(value=value):
                Image.fromarray(np.full(self.content, value, np.uint8)).save(
                    self.root / "aa00" / entry["anon_mask"], quality=100
                )
                self.refresh_payload_hash(scene, "DSC00000", "anon_mask")
                frame = self.raw_frame()
                self.assertEqual(int(frame["valid"].sum()), expected)
                self.assertEqual(
                    frame["raw_depth_statistics"]["pixel_counts"]["valid"], 596
                )
                self.assertEqual(
                    frame["raw_depth_statistics"]["pixel_counts"]["nan"], 1
                )
                self.assertEqual(
                    frame["raw_depth_statistics"]["pixel_counts"]["positive_inf"], 1
                )
                self.assertTrue(np.isfinite(frame["depth"]).all())

    def test_native_ten_percent_threshold_not_padded_fraction(self):
        for scene in self.manifest["scenes"]:
            for frame_id, entry in scene["frame_entries"].items():
                depth = np.zeros(self.content, np.float32)
                depth[:2] = 2
                with OpenEXR.File({}, {"Y": depth}) as exr:
                    exr.write(str(self.root / scene["id"] / entry["rendered_depth"]))
                self.refresh_payload_hash(scene, frame_id, "rendered_depth")
        sample = self.dataset()[0]
        self.assertEqual(sample["valid"].sum().item(), 120)
        self.assertLess(sample["valid"].float().mean().item(), 0.1)
        normalize_targets(default_collate([sample]))

    def test_low_geometry_fails_without_replacement(self):
        dataset = self.dataset()
        raw = self.raw_frame()
        raw["valid"][:] = False
        with patch.object(dataset, "_load_frame", return_value=raw) as mocked:
            with self.assertRaises(InsufficientGeometryError) as context:
                dataset[0]
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(context.exception.details["min_valid_fraction"], 0.1)
        for options in (
            dict(min_valid_fraction=0.01),
            dict(views=1),
            dict(max_stride=2),
            dict(invalid_geometry=dict(policy="resample_same_scene", max_attempts=2)),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.dataset(**options)

    def test_missing_payload_hash_and_flagged_retained_frame_fail(self):
        for edit in (
            lambda s: s.pop("payload_sha256"),
            lambda s: s["payload_sha256"]["DSC00000"].pop("anon_mask"),
            lambda s: s["frame_entries"]["DSC00000"].update(is_bad=True),
            lambda s: s["frame_entries"]["DSC00000"].update(_is_interpolated=True),
            lambda s: s["frame_entries"]["DSC00000"].update(source_index=1),
            lambda s: s.update(training_pairs=[["DSC00000", "DSC00009"]]),
            lambda s: s.update(frames=list(reversed(s["frames"]))),
        ):
            original = copy.deepcopy(self.manifest)
            edit(self.manifest["scenes"][0])
            self.save_manifest()
            with self.assertRaises((ValueError, KeyError)):
                self.dataset()
            self.manifest = original

    def test_payload_mutation_and_decode_errors_are_fatal(self):
        scene = self.manifest["scenes"][0]
        entry = scene["frame_entries"]["DSC00000"]
        path = self.root / "aa00" / entry["rendered_depth"]
        path.write_bytes(b"corrupt EXR")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.raw_frame()
        self.refresh_payload_hash(scene, "DSC00000", "rendered_depth")
        with self.assertRaisesRegex(
            ValueError, "rendered_depth decode failed: aa00/DSC00000"
        ):
            self.raw_frame()

    def test_jpeg_shape_and_path_traversal_fail(self):
        scene = self.manifest["scenes"][0]
        entry = scene["frame_entries"]["DSC00000"]
        Image.fromarray(np.full((10, 15), 255, np.uint8)).save(
            self.root / "aa00" / entry["anon_mask"]
        )
        self.refresh_payload_hash(scene, "DSC00000", "anon_mask")
        with self.assertRaisesRegex(ValueError, "anon_mask decode failed"):
            self.raw_frame()
        entry["image"] = "../elsewhere.jpg"
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "source paths"):
            self.dataset()

    def metadata(self):
        scene = self.manifest["scenes"][0]
        entries = copy.deepcopy(list(scene["frame_entries"].values()))
        shared = {
            key: entries[0][key] for key in ("h", "w", "fl_x", "fl_y", "cx", "cy")
        }
        for entry in entries:
            for key in (*shared, "source_index"):
                del entry[key]
        return dict(
            scene_name="aa00",
            dataset_name="scannetppv2",
            shared_intrinsics=True,
            camera_model="PINHOLE",
            camera_convention="opencv",
            scale_type="metric",
            frames=entries,
            _applied_transform=np.diag([1, -1, -1, 1]).tolist(),
            **shared,
        )

    def test_shared_intrinsics_flags_and_source_ordinals_not_filename_numbers(self):
        meta = self.metadata()
        meta["frames"][1]["is_bad"] = True
        meta["frames"][2]["_is_interpolated"] = True
        original = copy.deepcopy(meta)
        entries = validate_scene_metadata(meta, "aa00")
        self.assertEqual(meta, original)
        self.assertEqual([e["source_index"] for e in entries.values()], [0, 1, 2])
        self.assertTrue(entries["DSC00002"]["is_bad"])
        self.assertTrue(entries["DSC00009"]["_is_interpolated"])
        self.assertEqual(
            entries["DSC00000"]["transform_matrix"],
            meta["frames"][0]["transform_matrix"],
        )
        for mutate in (
            lambda m: m.update(camera_convention="opengl"),
            lambda m: m["frames"][0].update(cx=12),
            lambda m: m["frames"][0].update(is_bad="false"),
            lambda m: m["frames"].append(copy.deepcopy(m["frames"][0])),
        ):
            bad = copy.deepcopy(meta)
            mutate(bad)
            with self.assertRaises(ValueError):
                validate_scene_metadata(bad, "aa00")

    def shard_records(self):
        (self.root / "records").mkdir(exist_ok=True)
        for i, scene in enumerate(self.manifest["scenes"]):
            raw = json.dumps(scene).encode()
            path = f"records/{scene['id']}.json"
            (self.root / path).write_bytes(raw)
            descriptor = {
                key: scene[key]
                for key in (
                    "id",
                    "split",
                    "frames",
                    "source_indices",
                    "metadata_sha256",
                    "pair_count",
                )
            }
            descriptor.update(
                record_path=path, record_sha256=digest(raw), record_bytes=len(raw)
            )
            self.manifest["scenes"][i] = descriptor
        self.save_manifest()

    def test_sharded_scene_reads_are_lazy_checked_and_cache_two_scenes(self):
        inline = self.dataset()[3]
        self.shard_records()
        dataset = self.dataset()
        self.assertFalse(dataset._records)
        sample = dataset[3]
        torch.testing.assert_close(sample["images"], inline["images"])
        torch.testing.assert_close(sample["frame_indices"], inline["frame_indices"])
        self.assertEqual(list(dataset._records), ["aa00"])
        with patch.object(
            dataset.storage, "read_bytes", wraps=dataset.storage.read_bytes
        ) as read:
            dataset[3]
        self.assertEqual(read.call_count, 6)
        dataset._scene_record(self.manifest["scenes"][1])
        duplicate = copy.deepcopy(self.manifest["scenes"][1])
        record = json.loads((self.root / duplicate["record_path"]).read_text())
        record["id"] = duplicate["id"] = "cc02"
        duplicate["record_path"] = "records/cc02.json"
        raw = json.dumps(record).encode()
        duplicate["record_bytes"], duplicate["record_sha256"] = len(raw), digest(raw)
        (self.root / duplicate["record_path"]).write_bytes(raw)
        dataset._scene_record(duplicate)
        self.assertEqual(list(dataset._records), ["bb01", "cc02"])

    def test_sharded_record_hash_identity_and_pair_count_fail(self):
        self.shard_records()
        descriptor = self.manifest["scenes"][0]
        path = self.root / descriptor["record_path"]
        raw = path.read_bytes()
        path.write_bytes(raw + b" ")
        with self.assertRaisesRegex(ValueError, "SHA256/size"):
            self.dataset()[0]
        record = json.loads(raw)
        record["source_indices"]["DSC00000"] = 1
        raw = json.dumps(record).encode()
        path.write_bytes(raw)
        descriptor.update(record_bytes=len(raw), record_sha256=digest(raw))
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "descriptor differs"):
            self.dataset()[0]


if __name__ == "__main__":
    unittest.main()
