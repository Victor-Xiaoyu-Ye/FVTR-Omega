"""Bounded, traceable same-scene sampling and its training resume contract."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from fvtr.data.dl3dv import DL3DVOnline
from fvtr.data.sampling import InsufficientGeometryError
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.training.trainer import train
from test_training_resume import TinyData, TinyModel


POLICY = dict(policy="resample_same_scene", max_attempts=16)


class ProbeData(DL3DVOnline):
    """Exercise the real index sampler without NPU/model-sized image fixtures."""

    def __init__(self, *args, mode="partial", **kwargs):
        self.mode, self.calls, self.split = mode, [], kwargs.get("split", "train")
        super().__init__(*args, **kwargs)

    def _load_window(self, scene, ids, index):
        self.calls.append((scene["id"], ids))
        if self.mode == "io":
            raise FileNotFoundError("Missing OBS object")
        if self.mode == "malformed":
            raise ValueError("Camera is not SE(3)")
        if self.mode == "invalid" or (
            self.split == "train" and self.mode == "partial" and ids[0] < 6
        ):
            raise InsufficientGeometryError(
                "test geometry",
                details=dict(
                    frame_ids=[scene["frames"][i] for i in ids],
                    frame_indices=ids,
                    valid_per_frame=[0, 0],
                    resolution=list(self.resolution),
                    min_valid_fraction=self.min_valid_fraction,
                    bytes_read=10,
                ),
            )
        sample = TinyData()[index]
        sample.update(
            scene_id=scene["id"],
            frame_ids=[scene["frames"][i] for i in ids],
            frame_indices=torch.tensor(ids),
            sample_index=index,
        )
        return sample


def manifest(root):
    path = root / "manifest.json"
    atomic_json(
        path,
        dict(
            schema="fvtr-dl3dv-v1",
            roots=dict(rgb_cam_root="unused", depth_root="unused"),
            depth_filter_quantile=0.98,
            scenes=[
                dict(
                    id=f"scene-{i}",
                    split="train" if i < 2 else "val",
                    frames=[f"frame-{n}" for n in range(20)],
                )
                for i in range(3)
            ],
        ),
    )
    return path


class GeometrySamplingTest(unittest.TestCase):
    def test_retries_are_same_scene_deterministic_and_preserve_first_draw(self):
        with tempfile.TemporaryDirectory() as temp:
            path = manifest(Path(temp))
            enabled = ProbeData(path, split="train", invalid_geometry=POLICY)
            original = ProbeData(path, split="train", mode="valid")
            observed_retry = False
            for index in range(30):
                expected = original[index]
                value = enabled[index]
                self.assertEqual(value["scene_id"], expected["scene_id"])
                self.assertEqual(value["reference_index"], 0)
                self.assertEqual(value["sample_index"], index)
                self.assertEqual(
                    value["geometry_sampling"], enabled[index]["geometry_sampling"]
                )
                if value["geometry_sampling"]:
                    observed_retry = True
                    trace = json.loads(value["geometry_sampling"])
                    self.assertEqual(
                        trace["rejected"][0]["frame_ids"], expected["frame_ids"]
                    )
                    self.assertEqual(
                        value["bytes_read"], 10 * (1 + len(trace["rejected"]))
                    )
                else:
                    self.assertEqual(value["frame_ids"], expected["frame_ids"])
            self.assertTrue(observed_retry)

    def test_workers_and_resumed_indices_match(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset = ProbeData(
                manifest(Path(temp)), split="train", invalid_geometry=POLICY
            )

            def rows(workers, indices):
                loader = torch.utils.data.DataLoader(
                    dataset, batch_size=2, sampler=indices, num_workers=workers
                )
                return [
                    (
                        b["sample_index"].tolist(),
                        b["scene_id"],
                        b["frame_ids"],
                        b["geometry_sampling"],
                        b["bytes_read"].tolist(),
                    )
                    for b in loader
                ]

            expected = rows(0, list(range(12)))
            self.assertEqual(rows(2, list(range(12))), expected)
            self.assertEqual(rows(2, list(range(6, 12))), expected[3:])

    def test_only_sparse_geometry_is_retried_and_attempts_are_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            path = manifest(Path(temp))
            ds = ProbeData(
                path,
                split="train",
                mode="invalid",
                invalid_geometry=dict(policy="resample_same_scene", max_attempts=3),
            )
            with self.assertRaisesRegex(
                InsufficientGeometryError, "exhausted.*sample_index"
            ):
                ds[7]
            self.assertEqual(len(ds.calls), 3)
            self.assertEqual(len({scene for scene, _ in ds.calls}), 1)
            for mode, error in [("io", FileNotFoundError), ("malformed", ValueError)]:
                ds = ProbeData(path, split="train", mode=mode, invalid_geometry=POLICY)
                with self.assertRaises(error):
                    ds[7]
                self.assertEqual(len(ds.calls), 1)
            ds = ProbeData(path, split="train", mode="invalid")
            with self.assertRaises(InsufficientGeometryError):
                ds[7]
            self.assertEqual(len(ds.calls), 1)

    def test_fixed_validation_never_resamples(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = manifest(root)
            windows = root / "windows.json"
            atomic_json(
                windows,
                dict(
                    schema="fvtr-eval-windows-v1",
                    manifest_sha256=sha256(path),
                    views=2,
                    resolution=[256, 448],
                    windows=[
                        dict(scene_id="scene-2", frame_ids=["frame-0", "frame-1"])
                    ],
                ),
            )
            ds = ProbeData(
                path,
                split="val",
                mode="invalid",
                window_manifest=windows,
                invalid_geometry=POLICY,
            )
            with self.assertRaises(InsufficientGeometryError):
                ds[0]
            self.assertEqual(ds.calls, [("scene-2", [0, 1])])

    def test_real_window_loader_reports_counts_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            ds = DL3DVOnline(manifest(Path(temp)), "train", resolution=(16, 16))
            # One sparse frame has 1/256 valid pixels (<1%); a full frame passes.
            frames = []
            for mask in [
                np.ones((16, 16), dtype=bool),
                np.eye(16, dtype=bool) & (np.arange(16)[:, None] == 0),
            ]:
                frames.append(
                    dict(
                        rgb=np.zeros((16, 16, 3), np.uint8),
                        depth=np.ones((16, 16), np.float32),
                        valid=mask,
                        intrinsics=np.array(
                            [[10, 0, 8], [0, 10, 8], [0, 0, 1]], np.float32
                        ),
                        camera_to_world=np.eye(4, dtype=np.float32),
                        bytes_read=123,
                    )
                )
            with patch("fvtr.data.dl3dv.load_frame", side_effect=frames):
                with self.assertRaises(InsufficientGeometryError) as caught:
                    ds._load_window(ds.scenes[0], [0, 1], 7)
            self.assertEqual(caught.exception.details["valid_per_frame"], [256, 1])
            self.assertEqual(caught.exception.details["bytes_read"], 246)

    def test_training_records_events_and_exact_resume_rejects_policy_change(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = manifest(root)
            base = root / "weights.pt"
            base.write_bytes(b"test-only")

            def config(name):
                return dict(
                    model=dict(
                        name="test-only",
                        encoder_checkpoint=str(base),
                        omega_checkpoint=str(base),
                    ),
                    data=dict(
                        manifest=str(data),
                        resolution=[16, 16],
                        views=2,
                        seed=42,
                        max_stride=2,
                        backend="local",
                        invalid_geometry=POLICY,
                    ),
                    train=dict(
                        seed=42,
                        steps=4,
                        warmup_steps=1,
                        learning_rate=0.01,
                        weight_decay=0.0,
                        accumulation_steps=2,
                        scenes_per_rank=1,
                        workers=0,
                        bf16=False,
                        gradient_clip=1.0,
                        save_every=2,
                        eval_every=2,
                        eval_samples_per_rank=1,
                        loss_weights=dict(depth=1.0, camera=1.0, gradient=0.1),
                    ),
                    runtime=dict(
                        device="cpu",
                        output_dir=str(root / name),
                        destinations=[
                            str(root / (name + "-a")),
                            str(root / (name + "-b")),
                        ],
                        require_dual_write=True,
                        sync_seconds=60,
                        resume=False,
                    ),
                )

            with (
                patch("fvtr.training.trainer.create_dataset", ProbeData),
                patch("fvtr.training.trainer.build_model", lambda cfg: TinyModel()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train(config("full"))
                resumed = config("resumed")
                train(resumed, stop_after=2)
                resumed["runtime"]["resume"] = True
                train(resumed)
                changed = copy.deepcopy(resumed)
                changed["data"]["invalid_geometry"]["max_attempts"] = 8
                with self.assertRaisesRegex(IOError, "Resume contract differs"):
                    train(changed)
            states = []
            for name in ["full", "resumed"]:
                pointer = json.loads((root / name / "latest.json").read_text())
                states.append(
                    torch.load(root / name / pointer["path"], weights_only=False)
                )
            self.assertEqual(states[0]["contract"]["schema"], "fvtr-training-v3")
            for key in states[0]["model"]:
                torch.testing.assert_close(
                    states[0]["model"][key], states[1]["model"][key], rtol=0, atol=0
                )
            self.assertEqual(states[0]["scheduler"], states[1]["scheduler"])
            events = [
                json.loads(line)
                for line in (root / "full/geometry_sampling.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertTrue(events)
            metrics = [
                json.loads(line)
                for line in (root / "full/metrics.jsonl").read_text().splitlines()
                if json.loads(line)["phase"] == "train"
            ]
            self.assertEqual(
                sum(r["geometry_resampled_windows"] for r in metrics), len(events)
            )
            self.assertEqual(
                sum(r["geometry_rejected_windows"] for r in metrics),
                sum(len(e["rejected"]) for e in events),
            )
            self.assertEqual(
                sum(r["obs_bytes_per_step"] for r in metrics),
                80 + 10 * sum(len(e["rejected"]) for e in events),
            )
            tags = EventAccumulator(str(root / "full/tb")).Reload().Tags()["scalars"]
            self.assertIn("train/geometry_rejected_windows", tags)
            self.assertIn("DI_throughput", tags)
            for target in [root / "full-a", root / "full-b"]:
                self.assertEqual(
                    (target / "geometry_sampling.jsonl").read_bytes(),
                    (root / "full/geometry_sampling.jsonl").read_bytes(),
                )
                self.assertIn(
                    "geometry_rejected_windows",
                    (target / "dashboard.html").read_text(encoding="utf-8"),
                )


if __name__ == "__main__":
    unittest.main()
