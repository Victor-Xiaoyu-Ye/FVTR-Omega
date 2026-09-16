import json
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np
from PIL import Image
import torch

from fvtr.data.dl3dv import DL3DVOnline, clean_depth, resize_frame
from fvtr.geometry import count_valid, normalize_targets
from fvtr.io.artifacts import (
    Publisher,
    save_checkpoint,
    restore_checkpoint,
    stage_checked,
    sha256,
)
from fvtr.io.storage import Storage
from fvtr.training.trainer import IndexedBatches


class PublicationConcurrencyTest(unittest.TestCase):
    def test_network_upload_does_not_block_training_writes(self):
        entered, release = threading.Event(), threading.Event()

        class SlowStorage(Storage):
            def copy(self, source, destination):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("Test upload was not released")
                super().copy(source, destination)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pub = Publisher(root / "run", [str(root / "remote")], SlowStorage("local"))
            (pub.source / "metrics.jsonl").write_text("old\n")
            thread = threading.Thread(target=pub.publish)
            thread.start()
            try:
                self.assertTrue(entered.wait(5))
                acquired = pub.lock.acquire(timeout=1)
                self.assertTrue(
                    acquired, "Network upload held the training writer lock"
                )
                if acquired:
                    try:
                        (pub.source / "metrics.jsonl").write_text("new\n")
                    finally:
                        pub.lock.release()
            finally:
                release.set()
                thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual((root / "remote/metrics.jsonl").read_text(), "old\n")
            pub.publish()
            self.assertEqual((root / "remote/metrics.jsonl").read_text(), "new\n")
            self.assertFalse((root / "remote/.publication").exists())


class DataContractTest(unittest.TestCase):
    def test_masks_and_extreme_values(self):
        d = np.array([[1.0, 2.0, np.nan], [-1.0, 3.0, 1e12]], np.float32)
        sky = np.zeros_like(d, np.uint8)
        out = sky.copy()
        out[1, 2] = 255
        sky[0, 1] = 255
        clean, valid = clean_depth(d, sky, out, 1.0)
        np.testing.assert_array_equal(
            valid, [[True, False, False], [False, True, False]]
        )
        self.assertTrue(np.isfinite(clean).all())
        self.assertEqual(clean.sum(), 4)

    def test_resize_intrinsics_preserves_projection(self):
        h, w = 120, 200
        k = np.array([[100, 0, 100], [0, 100, 60], [0, 0, 1]], np.float32)
        f = dict(
            rgb=np.zeros((h, w, 3), np.uint8),
            depth=np.ones((h, w), np.float32),
            valid=np.ones((h, w), bool),
            intrinsics=k,
        )
        result = resize_frame(f, (64, 96))
        np.testing.assert_allclose(
            result["intrinsics"],
            [[100 * 64 / 120, 0, 48], [0, 100 * 64 / 120, 32], [0, 0, 1]],
            rtol=1e-6,
        )
        self.assertEqual(result["depth"].shape, (64, 96))

    def test_pil_mask_bytes_and_worker_collation(self):
        # mode "1" can export True as 255; CPU bool operations hide that.
        mask = np.zeros((128, 256), np.uint8)
        mask[8:120, 16:240] = 255
        frame = dict(
            rgb=np.zeros((128, 256, 3), np.uint8),
            depth=np.ones((128, 256), np.float32),
            valid=mask.view(np.bool_),
            intrinsics=np.array([[100, 0, 128], [0, 100, 64], [0, 0, 1]], np.float32),
        )
        resized = resize_frame(frame, (64, 128))["valid"]
        expected = mask[1::2, 1::2] != 0
        np.testing.assert_array_equal(resized, expected)
        self.assertEqual(set(np.unique(resized.view(np.uint8))), {0, 1})
        sample = torch.from_numpy(np.stack([resized, resized]))
        for workers in (0, 2):
            batch = next(
                iter(torch.utils.data.DataLoader([sample], num_workers=workers))
            )
            self.assertEqual(set(batch.view(torch.uint8).unique().tolist()), {0, 1})
            self.assertEqual(count_valid(batch).item(), 2 * int(expected.sum()))

    def test_large_mask_counts_and_geometry_diagnostics(self):
        valid = torch.ones(1, 2, 256, 448, dtype=torch.bool)
        count = count_valid(valid, (1, 2, 3))
        self.assertEqual(count.dtype, torch.int32)
        self.assertEqual(count.item(), 229376)
        valid.zero_()
        batch = dict(
            depth=torch.ones_like(valid, dtype=torch.float32),
            valid=valid,
            intrinsics=torch.eye(3).repeat(1, 2, 1, 1),
            camera_to_world=torch.eye(4).repeat(1, 2, 1, 1),
            scene_id=["bad_scene"],
            frame_ids=[["frame_a"], ["frame_b"]],
            sample_index=torch.tensor([7]),
        )
        with self.assertRaisesRegex(
            ValueError, "device_counts=.*cpu_counts=.*bad_scene"
        ):
            normalize_targets(batch)

    def test_global_batch_resume_partition(self):
        a = list(IndexedBatches(0, 7, 2, 0, 2))
        b = list(IndexedBatches(0, 7, 2, 1, 2))
        self.assertFalse(set(sum(a, [])) & set(sum(b, [])))
        self.assertEqual(list(IndexedBatches(4, 7, 2, 0, 2)), a[4:])

    def test_reference_and_shared_scale(self):
        cameras = torch.eye(4).repeat(1, 2, 1, 1)
        cameras[:, :, 0, 3] = torch.tensor([5.0, 7.0])
        k = torch.tensor([[10.0, 0, 8.0], [0, 10.0, 8.0], [0, 0, 1.0]]).repeat(
            1, 2, 1, 1
        )
        batch = dict(
            depth=torch.ones(1, 2, 16, 16) * 4,
            valid=torch.ones(1, 2, 16, 16, dtype=torch.bool),
            camera_to_world=cameras,
            intrinsics=k,
        )
        result = normalize_targets(batch)
        torch.testing.assert_close(result["extrinsics"][0, 0], torch.eye(3, 4))
        torch.testing.assert_close(
            result["extrinsics"][0, 1, 0, 3], -2 / result["scale"][0]
        )
        torch.testing.assert_close(result["depth"][0, 0], result["depth"][0, 1])
        torch.testing.assert_close(
            result["points"].norm(dim=-1).mean(), torch.tensor(1.0)
        )

    def test_online_adapter_separate_roots_and_determinism(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene = "1K/abc"
            frames = [f"frame_{i:05d}" for i in range(9)]
            for f in frames:
                for folder in ("rgb", "cam"):
                    (root / "a" / scene / "dense" / folder).mkdir(
                        parents=True, exist_ok=True
                    )
                for folder in ("depth", "sky_mask", "outlier_mask"):
                    (root / "b" / scene / "dense" / folder).mkdir(
                        parents=True, exist_ok=True
                    )
                Image.fromarray(np.full((96, 160, 3), 100, np.uint8)).save(
                    root / "a" / scene / "dense/rgb" / f"{f}.png"
                )
                np.savez(
                    root / "a" / scene / "dense/cam" / f"{f}.npz",
                    intrinsic=np.array([[100, 0, 80], [0, 100, 48], [0, 0, 1]]),
                    pose=np.eye(4),
                )
                np.save(
                    root / "b" / scene / "dense/depth" / f"{f}.npy",
                    np.ones((96, 160), np.float32) * 3,
                )
                for folder in ("sky_mask", "outlier_mask"):
                    Image.fromarray(np.zeros((96, 160), np.uint8)).save(
                        root / "b" / scene / "dense" / folder / f"{f}.png"
                    )
            manifest = dict(
                schema="fvtr-dl3dv-v1",
                roots=dict(rgb_cam_root=str(root / "a"), depth_root=str(root / "b")),
                depth_filter_quantile=0.98,
                scenes=[dict(id=scene, split="train", frames=frames)],
            )
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            ds = DL3DVOnline(
                path, "train", views=2, resolution=(64, 128), backend="local"
            )
            first = ds[4]
            second = ds[4]
            torch.testing.assert_close(first["images"], second["images"])
            self.assertEqual(first["frame_ids"], second["frame_ids"])
            self.assertEqual(first["reference_index"], 0)
            (root / "a" / scene / "dense/rgb" / f"{first['frame_ids'][0]}.png").unlink()
            with self.assertRaises(FileNotFoundError):
                ds[4]


class DurableIOTest(unittest.TestCase):
    def test_secondary_still_written_when_primary_fails(self):
        class FailPrimary(Storage):
            def copy(self, source, destination):
                if "/bad/" in destination.replace("\\", "/"):
                    raise IOError("simulated unavailable destination")
                return super().copy(source, destination)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "src"
            source.mkdir()
            (source / "metrics.jsonl").write_text('{"step":1}\n')
            pub = Publisher(
                source, [str(root / "bad"), str(root / "good")], FailPrimary()
            )
            with self.assertRaises(IOError):
                pub.publish()
            self.assertTrue((root / "good/metrics.jsonl").is_file())
            pub.storage = Storage("local")
            pub.publish()
            self.assertEqual(
                json.loads((source / "publication_status.json").read_text())["status"],
                "synced",
            )

    def test_checkpoint_fallback_checksum_and_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            r = Path(temp)
            pub = Publisher(
                r / "source", [str(r / "a"), str(r / "b")], Storage("local")
            )
            state = dict(
                step=5, model={"w": torch.arange(4)}, contract_sha256="contract"
            )
            save_checkpoint(pub, state, 5)
            pub.publish()
            pointer = json.loads((r / "a/latest.json").read_text())
            (r / "a" / pointer["path"]).write_bytes(b"corrupted")
            restored, source = restore_checkpoint(
                Storage("local"), r / "local", [str(r / "a"), str(r / "b")], "contract"
            )
            self.assertEqual(source, str(r / "b"))
            torch.testing.assert_close(restored["model"]["w"], state["model"]["w"])
            with self.assertRaises(IOError):
                restore_checkpoint(
                    Storage("local"), r / "local", [str(r / "a"), str(r / "b")], "wrong"
                )
            before = pointer["path"]
            save_checkpoint(pub, state, 5)
            self.assertNotEqual(
                before, json.loads((r / "source/latest.json").read_text())["path"]
            )

    def test_stage_hash_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a = root / "a"
            b = root / "b"
            a.write_bytes(b"bad")
            b.write_bytes(b"good")
            source = stage_checked(
                Storage("local"), root / "out", [str(a), str(b)], sha256(b)
            )
            self.assertEqual(source, str(b))
            self.assertEqual((root / "out").read_bytes(), b"good")


if __name__ == "__main__":
    unittest.main()
