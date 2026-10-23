"""Exhaustive resolution metadata checks, paired windows and distributed reuse."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from fvtr.data.dl3dv import DL3DVOnline
from fvtr.data.scene_windows import verify_scene_windows
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.experiment import fingerprint, input_files, read_recipe, validate_payload
from fvtr.io.upsampling_experiment import (
    AUDIT,
    MANIFEST,
    PROTOCOLS,
    _shape_header,
    _receipt_uri,
    _wait_dual_ready,
    audit_scene,
    ensure_upsampling_inputs,
    merge_audit,
    window_file,
)
from fvtr.io.storage import Storage


def fixture(root):
    roots = dict(rgb_cam_root=str(root / "images"), depth_root=str(root / "geometry"))
    scenes = []
    for name, split, count, shape in (
        ("train-full", "train", 20, (64, 112)),
        ("train-short", "train", 12, (64, 112)),
        ("val-full", "val", 20, (64, 112)),
        ("train-small", "train", 20, (16, 28)),
    ):
        frames = [f"frame_{n:05d}" for n in range(count)]
        h, w = shape
        for index, frame in enumerate(frames):
            image_dir = Path(roots["rgb_cam_root"]) / name / "dense"
            geo_dir = Path(roots["depth_root"]) / name / "dense"
            for base, directory in (
                (image_dir, "rgb"),
                (image_dir, "cam"),
                (geo_dir, "depth"),
                (geo_dir, "sky_mask"),
                (geo_dir, "outlier_mask"),
            ):
                (base / directory).mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((h, w, 3), 100, dtype=np.uint8)).save(
                image_dir / "rgb" / (frame + ".png")
            )
            pose = np.eye(4, dtype=np.float32)
            pose[0, 3] = index * 0.01
            np.savez(
                image_dir / "cam" / (frame + ".npz"),
                intrinsic=np.array([[90, 0, w / 2], [0, 90, h / 2], [0, 0, 1]]),
                pose=pose,
            )
            np.save(
                geo_dir / "depth" / (frame + ".npy"),
                np.full((h, w), 2, dtype=np.float32),
            )
            for folder in ("sky_mask", "outlier_mask"):
                Image.fromarray(np.zeros((h, w), dtype=np.uint8)).save(
                    geo_dir / folder / (frame + ".png")
                )
        scenes.append(
            dict(
                id=name,
                split=split,
                frames=frames,
                audit=[
                    dict(frame=frames[i], shape=list(shape))
                    for i in (0, count // 2, count - 1)
                ],
            )
        )
    source = root / "source"
    manifest = dict(
        schema="fvtr-dl3dv-v1", roots=roots, scenes=scenes, depth_filter_quantile=0.98
    )
    atomic_json(source / MANIFEST, manifest)
    atomic_json(source / "manifests/dl3dv_eval_windows.json", dict(test_only=True))
    recipe = dict(
        schema="fvtr-input-recipe-v3",
        builder_version=3,
        name="test-upsampling",
        **roots,
        low_resolution=[16, 28],
        high_resolution=[32, 56],
        frame_audit="all_rgb_depth_headers_and_cameras",
        depth_filter_quantile=0.98,
        min_valid_fraction=0.01,
        seed=42,
        max_stride=2,
        windows_per_scene=2,
        catalog_sha256=fingerprint(
            [
                {k: s[k] for k in ("id", "split", "frames")}
                for s in sorted(scenes, key=lambda s: s["id"])
            ]
        ),
        source_run="own-run",
        source_step=5750,
        source_checkpoint_sha256="a" * 64,
        source_consumed_samples=258000,
        encoder_sha256="b" * 64,
        omega_sha256="c" * 64,
        reuse_snapshot=dict(
            roots=[str(source)],
            manifest_sha256=sha256(source / MANIFEST),
            window_sha256=sha256(source / "manifests/dl3dv_eval_windows.json"),
        ),
    )
    return recipe, manifest


class UpsamplingInputsTest(unittest.TestCase):
    def test_header_read_retries_sdk_runtime_error_with_fresh_closed_stream(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, source = fixture(root)
            path = (
                Path(source["roots"]["rgb_cam_root"])
                / "train-full/dense/rgb/frame_00000.png"
            )
            raw, streams = path.read_bytes(), []

            class BrokenStream(io.BytesIO):
                def read(self, size=-1):
                    raise RuntimeError("transient SDK read error")

            @contextmanager
            def open_stream(uri):
                stream = BrokenStream(raw) if not streams else io.BytesIO(raw)
                streams.append(stream)
                try:
                    yield stream
                finally:
                    stream.close()

            storage = Storage("local", retries=2)
            with (
                patch.object(storage, "_open_read", side_effect=open_stream),
                patch("fvtr.io.upsampling_experiment.time.sleep"),
            ):
                self.assertEqual(_shape_header(storage, str(path), "png"), (64, 112))
            self.assertEqual(len(streams), 2)
            self.assertTrue(all(stream.closed for stream in streams))

    def test_partial_scene_receipts_survive_fresh_cache_and_changed_node_assignment(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, source = fixture(root)
            roots = [str(root / "remote-a"), str(root / "remote-b")]
            scenes = source["scenes"][:2]
            completed = [
                audit_scene(
                    (
                        scene,
                        source["roots"],
                        recipe,
                        root / f"old-node{rank * 2}-of3",
                        "local",
                        roots,
                    )
                )
                for rank, scene in enumerate(scenes)
            ]
            # The global shard has not been published. One remote receipt is bad.
            damaged = Path(
                _receipt_uri(roots[0], recipe, "metadata", completed[0]["identity"])
            )
            damaged.write_text("{}", encoding="utf-8")
            with patch(
                "fvtr.io.upsampling_experiment._frame_metadata",
                side_effect=AssertionError(
                    "partial remote receipt must avoid re-audit"
                ),
            ):
                recovered = [
                    audit_scene(
                        (
                            scene,
                            source["roots"],
                            recipe,
                            root / f"new-node{rank}-of2",
                            "local",
                            roots,
                        )
                    )
                    for rank, scene in enumerate(scenes)
                ]
            self.assertEqual(recovered, completed)
            self.assertEqual(json.loads(damaged.read_text()), completed[0])
            local_receipt = next((root / "new-node0-of2/metadata").glob("*.json"))
            local_receipt.write_text("{}", encoding="utf-8")
            with patch(
                "fvtr.io.upsampling_experiment._frame_metadata",
                side_effect=AssertionError(
                    "remote copy must repair invalid local cache"
                ),
            ):
                self.assertEqual(
                    audit_scene(
                        (
                            scenes[0],
                            source["roots"],
                            recipe,
                            root / "new-node0-of2",
                            "local",
                            roots,
                        )
                    ),
                    completed[0],
                )
            self.assertFalse((Path(roots[0]) / "ready.json").exists())

    def test_scene_receipt_requires_both_writes_and_reuses_success_after_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, source = fixture(root)
            roots = [str(root / "remote-a"), str(root / "remote-b")]
            scene = source["scenes"][0]
            original_copy = Storage.copy

            def fail_b(storage, source_path, destination):
                if destination.startswith(roots[1]):
                    raise OSError("mirror b denied")
                return original_copy(storage, source_path, destination)

            with patch.object(Storage, "copy", fail_b):
                with self.assertRaisesRegex(
                    OSError, "double publication failed.*mirror b denied"
                ):
                    audit_scene(
                        (
                            scene,
                            source["roots"],
                            recipe,
                            root / "lost-cache",
                            "local",
                            roots,
                        )
                    )
            with patch(
                "fvtr.io.upsampling_experiment._frame_metadata",
                side_effect=AssertionError("durable good copy must avoid re-audit"),
            ):
                row = audit_scene(
                    (
                        scene,
                        source["roots"],
                        recipe,
                        root / "fresh-cache",
                        "local",
                        roots,
                    )
                )
            for remote in roots:
                self.assertEqual(
                    json.loads(
                        Path(
                            _receipt_uri(remote, recipe, "metadata", row["identity"])
                        ).read_text()
                    ),
                    row,
                )
            # A matching self-checksum alone cannot substitute for frame/crop proof.
            row["minimum_crop_hw"] = []
            row["content_sha256"] = fingerprint(
                {k: v for k, v in row.items() if k != "content_sha256"}
            )
            for remote in roots:
                atomic_json(
                    Path(_receipt_uri(remote, recipe, "metadata", row["identity"])), row
                )
            with patch(
                "fvtr.io.upsampling_experiment._frame_metadata",
                side_effect=AssertionError("invalid proof requires a new source audit"),
            ):
                with self.assertRaisesRegex(AssertionError, "invalid proof"):
                    audit_scene(
                        (
                            scene,
                            source["roots"],
                            recipe,
                            root / "new-cache",
                            "local",
                            roots,
                        )
                    )

    def test_cached_ready_waits_for_both_payload_copies_and_peer_failure_exits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = dict(name="test")
            roots = [str(root / "remote-a"), str(root / "remote-b")]
            local = root / "local"
            local.mkdir()
            payload = local / "weights.bin"
            payload.write_bytes(b"test immutable weights")
            atomic_json(
                local / "bundle.json",
                dict(files=[dict(path="weights.bin", sha256=sha256(payload))]),
            )
            ready = dict(
                snapshot="snapshots/test", bundle_sha256=sha256(local / "bundle.json")
            )
            storage = Storage("local")
            for remote in roots:
                atomic_json(Path(remote) / "ready.json", ready)
                storage.copy(
                    str(local / "bundle.json"), remote + "/snapshots/test/bundle.json"
                )
            storage.copy(str(payload), roots[0] + "/snapshots/test/weights.bin")
            missing_seen = threading.Event()
            original_checksum = storage.checksum

            def observe(uri):
                if (
                    uri == roots[1] + "/snapshots/test/weights.bin"
                    and not Path(uri).exists()
                ):
                    missing_seen.set()
                return original_checksum(uri)

            with patch.object(storage, "checksum", side_effect=observe):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    follower = pool.submit(
                        _wait_dual_ready,
                        storage,
                        local,
                        roots,
                        ready,
                        recipe,
                        str(root / "attempt1"),
                        2,
                        10,
                        0.01,
                    )
                    self.assertTrue(missing_seen.wait(5))
                    self.assertFalse(follower.done())
                    storage.copy(str(payload), roots[1] + "/snapshots/test/weights.bin")
                    follower.result(timeout=5)
            atomic_json(
                root / "attempt2/node0/status.json",
                dict(
                    status="failed",
                    recipe_sha256=fingerprint(recipe),
                    error="publication denied",
                ),
            )
            with self.assertRaisesRegex(
                RuntimeError, "node 0 failed.*publication denied"
            ):
                _wait_dual_ready(
                    storage,
                    local,
                    roots,
                    ready,
                    recipe,
                    str(root / "attempt2"),
                    2,
                    10,
                    0.01,
                )

    def test_preparation_failure_broadcasts_node_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root)
            with patch(
                "fvtr.io.upsampling_experiment._ensure_upsampling_inputs",
                side_effect=OSError("audit source denied"),
            ):
                with self.assertRaisesRegex(OSError, "audit source denied"):
                    ensure_upsampling_inputs(
                        root / "local",
                        [],
                        recipe,
                        root / "deps",
                        1,
                        backend="local",
                        status_root=str(root / "status"),
                        nodes=3,
                    )
            status = json.loads((root / "status/node1/status.json").read_text())
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["recipe_sha256"], fingerprint(recipe))

    def test_reads_every_frame_camera_and_finds_unsampled_calibrated_crop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, source = fixture(root)
            scene = source["scenes"][0]
            camera = (
                Path(source["roots"]["rgb_cam_root"])
                / scene["id"]
                / "dense/cam/frame_00003.npz"
            )
            with np.load(camera) as data:
                k, pose = data["intrinsic"], data["pose"]
            k[0, 2] = 3
            np.savez(camera, intrinsic=k, pose=pose)
            result = audit_scene(
                (scene, source["roots"], recipe, root / "cache", "local")
            )
            self.assertEqual(result["status"], "excluded")
            self.assertEqual(result["reason"], "calibrated_crop_below_high_resolution")
            self.assertEqual(result["evidence"]["frame_id"], "frame_00003")
            with patch(
                "fvtr.io.upsampling_experiment._frame_metadata",
                side_effect=AssertionError("cache must avoid IO"),
            ):
                self.assertEqual(
                    audit_scene(
                        (scene, source["roots"], recipe, root / "cache", "local")
                    ),
                    result,
                )

    def test_io_failure_is_fatal_not_scene_exclusion_and_bad_headers_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, source = fixture(root)
            with patch(
                "fvtr.io.upsampling_experiment._frame_metadata",
                side_effect=OSError("permission denied"),
            ):
                with self.assertRaisesRegex(OSError, "permission denied"):
                    audit_scene(
                        (
                            source["scenes"][0],
                            source["roots"],
                            recipe,
                            root / "cache",
                            "local",
                        )
                    )
            path = root / "invalid.png"
            path.write_bytes(b"bad" * 10)
            with self.assertRaisesRegex(ValueError, "Invalid PNG"):
                _shape_header(Storage("local"), str(path), "png")

    def test_three_node_build_matched_protocols_and_different_node_count_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, source = fixture(root)
            recipe_file = root / "recipe.json"
            atomic_json(recipe_file, recipe)
            self.assertEqual(read_recipe(recipe_file)[0], recipe)
            exports = []

            def child(command, **kwargs):
                def arg(key):
                    return Path(command[command.index(key) + 1])

                script = Path(command[1]).name
                if script == "export_stage.py":
                    exports.append(script)
                    path = arg("--output")
                    path.mkdir(parents=True)
                    (path / "stage.safetensors").write_bytes(b"test-only-stage")
                    atomic_json(
                        path / "stage.json",
                        dict(
                            schema="fvtr-stage-init-v1",
                            sha256=sha256(path / "stage.safetensors"),
                            source_pointer=dict(
                                sha256=recipe["source_checkpoint_sha256"],
                                step=recipe["source_step"],
                            ),
                            source_consumed_samples=recipe["source_consumed_samples"],
                            encoder_sha256=recipe["encoder_sha256"],
                            omega_sha256=recipe["omega_sha256"],
                        ),
                    )
                elif script == "package_experiment.py":
                    local = arg("--local")
                    atomic_json(
                        local / "bundle.json",
                        dict(
                            schema="fvtr-experiment-v1",
                            files=[
                                dict(
                                    path=f,
                                    sha256=sha256(local / f),
                                    bytes=(local / f).stat().st_size,
                                )
                                for f in input_files(recipe)
                            ],
                        ),
                    )
                else:
                    self.fail("Unexpected child " + script)

            roots = [str(root / "a"), str(root / "b")]

            def run(rank, nodes, job):
                return ensure_upsampling_inputs(
                    root / f"{job}-node{rank}",
                    roots,
                    recipe,
                    root / "unused-deps",
                    rank,
                    True,
                    "local",
                    2,
                    30,
                    0.01,
                    str(root / job),
                    nodes,
                )

            with patch(
                "fvtr.io.upsampling_experiment.subprocess.run", side_effect=child
            ):
                with ThreadPoolExecutor(max_workers=3) as pool:
                    ready = list(pool.map(lambda r: run(r, 3, "job1"), range(3)))
                self.assertEqual(ready, [ready[0]] * 3)
                with patch(
                    "fvtr.io.upsampling_experiment.audit_scene",
                    side_effect=AssertionError("reuse must not audit"),
                ):
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        second = list(pool.map(lambda r: run(r, 2, "job2"), range(2)))
                self.assertEqual(second, [ready[0]] * 2)
            self.assertEqual(exports, ["export_stage.py"])
            local = root / "job1-node0"
            for rank in range(3):
                validate_payload(root / f"job1-node{rank}", recipe)
            catalog = json.loads((local / MANIFEST).read_text())
            self.assertEqual(
                [s["id"] for s in catalog["scenes"]],
                ["train-full", "train-short", "val-full"],
            )
            report = json.loads((local / AUDIT).read_text())
            self.assertEqual(len(report["excluded"]), 1)
            self.assertEqual(
                {r["scene_id"]: r["verified_frames"] for r in report["accepted"]},
                {"train-full": 20, "train-short": 12, "val-full": 20},
            )
            protocols = {
                (scale, views): json.loads(
                    (local / window_file(scale, views)).read_text()
                )
                for scale, views in PROTOCOLS
            }
            long = protocols["lr", 16]["windows"]
            for (scale, views), protocol in protocols.items():
                self.assertEqual(
                    protocol["windows"],
                    [
                        dict(scene_id=w["scene_id"], frame_ids=w["frame_ids"][:views])
                        for w in long
                    ],
                )
            single = DL3DVOnline(
                local / MANIFEST,
                "val",
                views=1,
                resolution=recipe["high_resolution"],
                backend="local",
                window_manifest=local / window_file("hr", 1),
            )
            self.assertEqual(single[0]["images"].shape[0], 1)
            self.assertEqual(
                single.window_metadata["crop_aspect_ratio_hw"], recipe["low_resolution"]
            )
            self.assertEqual(len(set(w["frame_ids"][0] for w in long)), 2)
            bad = protocols["hr", 2]
            bad["windows"][0]["frame_ids"][1] = bad["windows"][0]["frame_ids"][0]
            atomic_json(local / window_file("hr", 2), bad)
            with self.assertRaisesRegex(ValueError, "window identity"):
                validate_payload(local, recipe)

    def test_audit_merge_rejects_omitted_scene_and_tampered_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, source = fixture(root)
            rows = [
                audit_scene((s, source["roots"], recipe, root / "cache", "local"))
                for s in sorted(source["scenes"], key=lambda s: s["id"])
            ]
            shard = dict(
                recipe_sha256=fingerprint(recipe), node_rank=0, nodes=1, scenes=rows
            )
            merge_audit(source, [shard], recipe)
            missing = copy.deepcopy(shard)
            missing["scenes"].pop()
            with self.assertRaisesRegex(ValueError, "omitted"):
                merge_audit(source, [missing], recipe)
            corrupted = copy.deepcopy(shard)
            corrupted["scenes"][0]["verified_frames"] = 1
            with self.assertRaisesRegex(ValueError, "checksum"):
                merge_audit(source, [corrupted], recipe)

    def test_existing_window_builder_supports_single_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, _ = fixture(root)
            protocol = dict(
                views=1,
                resolution=recipe["low_resolution"],
                seed=42,
                max_stride=2,
                windows_per_scene=2,
            )
            result = verify_scene_windows(
                root / "source" / MANIFEST,
                protocol,
                0,
                1,
                root / "single.json",
                root / "window-cache",
                "local",
                1,
            )
            self.assertEqual(len(result["scenes"]), 1)
            self.assertEqual(
                [len(w["frame_ids"]) for w in result["scenes"][0]["windows"]], [1, 1]
            )


if __name__ == "__main__":
    unittest.main()
