"""CPU checks of native WAI geometry, bytes-only EXR and scene/window identity."""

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

from fvtr.data.dl3dv import DL3DVOnline
from fvtr.data.factory import create_dataset
from fvtr.data.mvs_synth import (
    SUPERVISION,
    MVSSynthOnline,
    camera_from_entry,
    data_transform_sha256,
    data_transform_spec,
    decode_depth,
    load_frame,
    transform_frame,
    validate_scene_metadata,
)
from fvtr.data.sampling import InsufficientGeometryError
from fvtr.geometry import normalize_targets, unproject
from fvtr.io.storage import Storage


def digest(value):
    return hashlib.sha256(value).hexdigest()


class MVSSynthTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.content = (12, 20)
        self.resolution = (16, 20)
        self.depth = np.full(self.content, 2, dtype=np.float16)
        self.depth[0, :5] = [0, -1, np.inf, np.nan, 60000]
        y, x = np.indices(self.content)
        self.rgb = np.stack([x, y, x + y], axis=-1).astype(np.uint8)
        self.manifest = dict(
            schema="fvtr-mvs-synth-v1",
            roots={"source_root": str(self.root)},
            camera_model="PINHOLE",
            camera_convention="opencv",
            pose_type="camera_to_world",
            depth_type="z",
            scale_type="metric",
            scenes=[],
        )
        for scene, split in (("0000", "train"), ("0001", "val")):
            entries, checksums = {}, {}
            (self.root / scene / "images").mkdir(parents=True)
            (self.root / scene / "depth").mkdir()
            for i in range(4):
                name = f"{i:04d}"
                pose = np.eye(4)
                pose[:3, 3] = [100 + i / 4, -25, 4]
                entry = dict(
                    frame_name=name,
                    image=f"images/{name}.png",
                    file_path=f"images/{name}.png",
                    depth=f"depth/{name}.exr",
                    h=12,
                    w=20,
                    fl_x=15.0,
                    fl_y=16.0,
                    cx=10.0,
                    cy=6.0,
                    transform_matrix=pose.tolist(),
                )
                entries[name] = entry
                image_path = self.root / scene / entry["image"]
                depth_path = self.root / scene / entry["depth"]
                Image.fromarray(self.rgb).save(image_path)
                with OpenEXR.File({}, {"Y": self.depth}) as exr:
                    exr.write(str(depth_path))
                checksums[name] = {
                    "image": digest(image_path.read_bytes()),
                    "depth": digest(depth_path.read_bytes()),
                }
            self.manifest["scenes"].append(
                dict(
                    id=scene,
                    split=split,
                    frames=list(entries),
                    frame_entries=entries,
                    metadata_sha256="a" * 64,
                    payload_sha256=checksums,
                )
            )
        self.path = self.root / "manifest.json"
        self.save_manifest()

    def save_manifest(self):
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def dataset(self, split="train", **kwargs):
        return create_dataset(
            dataset="mvs_synth",
            manifest=self.path,
            split=split,
            content_resolution=self.content,
            resolution=self.resolution,
            backend="local",
            **kwargs,
        )

    def windows(self, **updates):
        spec = data_transform_spec(self.resolution, self.content)
        data = dict(
            schema="fvtr-eval-windows-v1",
            dataset="mvs_synth",
            manifest_sha256=digest(self.path.read_bytes()),
            views=2,
            resolution=list(self.resolution),
            data_transform=spec,
            data_transform_sha256=data_transform_sha256(spec),
            windows=[dict(scene_id="0001", frame_ids=["0000", "0002"])],
        )
        data.update(updates)
        path = self.root / "windows.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_half_exr_decodes_from_bytes_and_preserves_metric_range(self):
        blob = (self.root / "0000/depth/0000.exr").read_bytes()
        with patch(
            "tempfile.NamedTemporaryFile", side_effect=AssertionError("disk decode")
        ):
            actual = decode_depth(blob, self.content)
        np.testing.assert_array_equal(actual, self.depth.astype(np.float32))
        self.assertEqual(actual.dtype, np.float32)
        frame = load_frame(
            Storage("local"),
            self.manifest["roots"],
            "0000",
            self.manifest["scenes"][0]["frame_entries"]["0000"],
        )
        self.assertEqual(frame["valid"].sum(), 236)
        self.assertEqual(frame["depth"][0, 4], 60000)
        self.assertTrue(frame["valid"][0, 4])
        self.assertTrue(np.all(frame["depth"][0, :4] == 0))

    def test_exr_wrong_dimensions_and_channels_fail(self):
        blob = (self.root / "0000/depth/0000.exr").read_bytes()
        with self.assertRaisesRegex(ValueError, "data window"):
            decode_depth(blob, (6, 10))
        path = self.root / "bad.exr"
        with OpenEXR.File({}, {"Z": self.depth}) as exr:
            exr.write(str(path))
        with self.assertRaisesRegex(ValueError, "Y depth channel"):
            decode_depth(path.read_bytes())
        with self.assertRaises(Exception):
            decode_depth(b"not an EXR")

    def test_padding_and_intrinsics_preserve_exact_rays_and_identity(self):
        dataset = self.dataset()
        sample = dataset[0]
        self.assertIsInstance(dataset, MVSSynthOnline)
        self.assertEqual(sample["images"].shape, (2, 3, 16, 20))
        self.assertEqual(sample["content_rect"].tolist(), [2, 0, 12, 20])
        self.assertEqual(sample["supervision"], SUPERVISION)
        self.assertFalse(sample["valid"][:, :2].any())
        self.assertFalse(sample["valid"][:, -2:].any())
        self.assertFalse(sample["depth"][:, :2].any())
        self.assertFalse(sample["images"][:, :2, :2].any())
        np.testing.assert_allclose(
            sample["images"][0, :, 2:14].permute(1, 2, 0), self.rgb / 255, atol=1e-7
        )
        expected_k = torch.tensor([[15, 0, 10], [0, 16, 8], [0, 0, 1]])
        torch.testing.assert_close(sample["intrinsics"][0], expected_k.float())
        self.assertEqual(sample["reference_index"], 0)
        self.assertEqual(sample["sample_index"], 0)
        self.assertEqual(sample["scene_id"], "0000")
        scene = self.manifest["scenes"][0]
        self.assertEqual(
            sample["frame_ids"], [scene["frames"][i] for i in sample["frame_indices"]]
        )
        expected_bytes = sum(
            (self.root / "0000" / scene["frame_entries"][f][m]).stat().st_size
            for f in sample["frame_ids"]
            for m in ("image", "depth")
        )
        self.assertEqual(sample["bytes_read"], expected_bytes)
        raw = load_frame(
            Storage("local"),
            self.manifest["roots"],
            "0000",
            scene["frame_entries"][sample["frame_ids"][0]],
        )
        torch.testing.assert_close(
            unproject(sample["depth"][0], sample["intrinsics"][0])[2:14],
            unproject(
                torch.from_numpy(raw["depth"]), torch.from_numpy(raw["intrinsics"])
            ),
        )

    def test_padding_excluded_from_scene_normalization(self):
        sample = self.dataset()[4]
        batch = default_collate([sample])
        expected = copy.deepcopy(batch)
        expected["depth"] = expected["depth"][:, :, 2:14]
        expected["valid"] = expected["valid"][:, :, 2:14]
        expected["intrinsics"][..., 1, 2] -= 2
        actual, target = normalize_targets(batch), normalize_targets(expected)
        for key in ("scale", "extrinsics"):
            torch.testing.assert_close(actual[key], target[key])
        torch.testing.assert_close(actual["points"][:, :, 2:14], target["points"])

    def test_sampling_is_index_deterministic_and_single_view_works(self):
        first, second = self.dataset(), self.dataset()
        for index in (0, 17, 3, 17):
            a, b = first[index], second[index]
            for key in (
                "images",
                "depth",
                "valid",
                "intrinsics",
                "camera_to_world",
                "frame_indices",
            ):
                torch.testing.assert_close(a[key], b[key])
            self.assertEqual(a["frame_ids"], b["frame_ids"])
        self.assertEqual(self.dataset(views=1)[7]["images"].shape[0], 1)

    def test_windows_pin_transform_and_manifest(self):
        dataset = self.dataset("val", window_manifest=self.windows())
        self.assertEqual(dataset[0]["frame_ids"], ["0000", "0002"])
        self.assertEqual(
            dataset.window_metadata["data_transform_sha256"],
            dataset.data_transform_fingerprint,
        )
        for update, message in (
            (dict(manifest_sha256="0" * 64), "different data manifest"),
            (dict(data_transform_sha256="0" * 64), "data transform"),
            (dict(dataset="dl3dv"), "data transform"),
            (dict(resolution=[12, 20]), "resolution"),
        ):
            with (
                self.subTest(update=update),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.dataset("val", window_manifest=self.windows(**update))

    def test_bad_windows_never_replace_scene(self):
        for rows in (
            [dict(scene_id="0000", frame_ids=["0000", "0001"])],
            [dict(scene_id="0001", frame_ids=["0000", "0000"])],
            [dict(scene_id="0001", frame_ids=["0000", "9999"])],
            [dict(scene_id="0001", frame_ids=["0000", "0001"])] * 2,
        ):
            with (
                self.subTest(rows=rows),
                self.assertRaisesRegex(ValueError, "Invalid or duplicate"),
            ):
                self.dataset("val", window_manifest=self.windows(windows=rows))

    def test_wrong_format_and_geometry_fail(self):
        for key, value in (
            ("schema", "fvtr-dl3dv-v1"),
            ("depth_type", "ray"),
            ("scale_type", "nonmetric"),
            ("camera_convention", "opengl"),
        ):
            original = self.manifest[key]
            self.manifest[key] = value
            self.save_manifest()
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "Unsupported MVS"),
            ):
                self.dataset()
            self.manifest[key] = original
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "Unsupported manifest"):
            DL3DVOnline(self.path, "train", backend="local")
        with self.assertRaisesRegex(ValueError, "Unsupported dataset"):
            create_dataset(split="train", dataset="unknown")

    def test_source_shape_pose_and_identity_mismatches_fail(self):
        scene = self.manifest["scenes"][0]
        original = copy.deepcopy(scene["frame_entries"]["0000"])
        for patch_value in (
            dict(image="images/0001.png"),
            dict(depth="../0000.exr"),
            dict(w=19),
            dict(transform_matrix=np.zeros((4, 4)).tolist()),
        ):
            entry = dict(original, **patch_value)
            with self.subTest(patch_value=patch_value), self.assertRaises(ValueError):
                load_frame(Storage("local"), self.manifest["roots"], "0000", entry)

    def test_corrupt_source_hash_and_io_are_fatal_without_replacement(self):
        dataset = self.dataset(
            invalid_geometry={"policy": "resample_same_scene", "max_attempts": 3}
        )
        with patch.object(
            dataset.storage, "read_bytes", side_effect=OSError("source I/O failed")
        ) as read:
            with self.assertRaisesRegex(OSError, "source I/O failed"):
                dataset[0]
            self.assertEqual(read.call_count, 1)
        dataset.manifest["scenes"][0]["payload_sha256"]["0000"]["image"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "payload SHA256"):
            dataset._load_window(dataset.scenes[0], [0, 1], 0)

    def test_invalid_geometry_resampling_preserves_scene_and_accounts_bytes(self):
        dataset = self.dataset(
            invalid_geometry={"policy": "resample_same_scene", "max_attempts": 3}
        )
        original = dataset._load_window
        calls = []

        def reject_once(scene, ids, index):
            calls.append(scene["id"])
            if len(calls) == 1:
                raise InsufficientGeometryError("bad", details={"bytes_read": 123})
            return original(scene, ids, index)

        with patch.object(dataset, "_load_window", side_effect=reject_once):
            sample = dataset[12]
        selected = original(dataset.scenes[0], sample["frame_indices"].tolist(), 12)
        self.assertEqual(sample["bytes_read"], selected["bytes_read"] + 123)
        self.assertEqual(calls, ["0000", "0000"])
        self.assertEqual(json.loads(sample["geometry_sampling"])["scene_id"], "0000")

    def test_offcenter_native_cannot_be_upsampled_or_silently_recentered(self):
        frame = load_frame(
            Storage("local"),
            self.manifest["roots"],
            "0000",
            self.manifest["scenes"][0]["frame_entries"]["0000"],
        )
        frame["intrinsics"][0, 2] = 9.5
        with self.assertRaisesRegex(ValueError, "disallows upsampling"):
            transform_frame(frame, self.resolution, self.content)
        small = transform_frame(frame, (8, 12), (6, 10))
        np.testing.assert_array_equal(small["intrinsics"][:2, 2], [6, 4])
        with self.assertRaisesRegex(ValueError, "symmetric"):
            data_transform_spec((15, 20), self.content)

    def test_scene_metadata_camera_is_not_repaired(self):
        scene = self.manifest["scenes"][0]
        meta = dict(
            dataset_name="mvs_synth",
            scene_name="0000",
            camera_model="PINHOLE",
            camera_convention="opencv",
            scale_type="metric",
            shared_intrinsics=False,
            frames=list(scene["frame_entries"].values()),
        )
        self.assertEqual(validate_scene_metadata(meta, "0000"), scene["frame_entries"])
        entry = copy.deepcopy(meta["frames"][0])
        entry["transform_matrix"][0][0] = -1
        with self.assertRaisesRegex(ValueError, "SE\\(3\\)"):
            camera_from_entry(entry)
        meta["frames"].append(meta["frames"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_scene_metadata(meta, "0000")

    def test_native1080_transform_identity_is_explicit(self):
        spec = data_transform_spec()
        self.assertEqual(spec["content_resolution"], [1080, 1920])
        self.assertEqual(spec["resolution"], [1088, 1920])
        self.assertEqual(spec["padding_tblr"], [4, 4, 0, 0])
        self.assertEqual(spec["supervision_source"], "mvs_synth_source_gt")
        self.assertEqual(
            data_transform_sha256(spec),
            data_transform_sha256(dict(reversed(list(spec.items())))),
        )


if __name__ == "__main__":
    unittest.main()
