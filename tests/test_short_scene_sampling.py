"""Mixed-view pools preserve short scenes and pin their sampling on resume."""

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml
from torch.utils.data import DataLoader

from fvtr.data.sampling import InsufficientGeometryError
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.training.trainer import IndexedBatches, train
from test_scene_training import SceneProbe
from test_training_resume import TinyModel

ROOT = Path(__file__).resolve().parents[1]
COUNTS = [2, 4, 8, 16]
ELIGIBLE = dict(view_counts=COUNTS, view_scene_policy="eligible_by_views")


def catalog(root, lengths=(2, 3, 4, 7, 8, 12, 15, 16, 32)):
    path = root / "manifest.json"
    scenes = [
        dict(
            id=f"train-{length}", split="train", frames=[f"f{i}" for i in range(length)]
        )
        for length in lengths
    ]
    scenes.append(dict(id="val-32", split="val", frames=[f"f{i}" for i in range(32)]))
    atomic_json(
        path,
        dict(
            schema="fvtr-dl3dv-v1",
            roots=dict(rgb_cam_root="unused", depth_root="unused"),
            scenes=scenes,
        ),
    )
    return path


class FailedWindowProbe(SceneProbe):
    def __init__(self, *args, io_failure=False, **kwargs):
        self.calls, self.io_failure = [], io_failure
        super().__init__(*args, **kwargs)

    def _load_window(self, scene, ids, index):
        self.calls.append((scene["id"], tuple(ids)))
        if self.io_failure:
            raise OSError("test IO failure")
        raise InsufficientGeometryError("test geometry", details=dict(bytes_read=10))


class ShortSceneSamplingTest(unittest.TestCase):
    def test_short_scenes_participate_at_supported_counts_without_padding(self):
        with tempfile.TemporaryDirectory() as temp:
            path = catalog(Path(temp))
            dataset = SceneProbe(path, "train", **ELIGIBLE)
            report = dataset.view_sampling_report
            self.assertEqual(len(dataset.scenes), 9)
            self.assertEqual(
                report["eligible_scenes_by_views"], {"2": 9, "4": 7, "8": 5, "16": 2}
            )
            self.assertIn(
                dict(scene_id="train-12", frames=12, eligible_views=[2, 4, 8]),
                report["scenes_below_max_views"],
            )
            for views in COUNTS:
                expected = {
                    s["id"] for s in dataset.scenes if len(s["frames"]) >= views
                }
                observed = set()
                for index in range(128):
                    sample = dataset[(index, views)]
                    observed.add(sample["scene_id"])
                    self.assertEqual(sample["images"].shape[0], views)
                    self.assertEqual(len(set(sample["frame_ids"])), views)
                    self.assertEqual(sample["reference_index"], 0)
                    indices = [int(frame[1:]) for frame in sample["frame_ids"]]
                    self.assertEqual(indices, sorted(indices))
                    self.assertLess(indices[-1], int(sample["scene_id"].split("-")[1]))
                self.assertEqual(observed, expected)
            with self.assertRaisesRegex(ValueError, "Mixed views would exclude"):
                SceneProbe(path, "train", view_counts=COUNTS)
            with self.assertRaisesRegex(ValueError, "minimum view count"):
                SceneProbe(catalog(Path(temp), lengths=(1, 32)), "train", **ELIGIBLE)
            with self.assertRaisesRegex(ValueError, "eligible scene"):
                SceneProbe(catalog(Path(temp), lengths=(12,)), "train", **ELIGIBLE)
            with self.assertRaisesRegex(ValueError, "requires mixed"):
                SceneProbe(path, "train", view_scene_policy="eligible_by_views")
            with self.assertRaisesRegex(ValueError, "training-only"):
                SceneProbe(path, "val", **ELIGIBLE)

    def test_workers_ranks_accumulation_and_resume_keep_window_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = catalog(Path(temp))
            dataset = SceneProbe(path, "train", **ELIGIBLE)
            args = dict(
                start=0,
                total=16,
                batch=2,
                world=3,
                sample_offset=120000,
                view_counts=COUNTS,
                accumulation_steps=2,
            )
            keys = [list(IndexedBatches(rank=r, **args)) for r in range(3)]
            for micro in range(16):
                self.assertEqual(
                    len({key[1] for rank in keys for key in rank[micro]}), 1
                )
                self.assertEqual(
                    len({key[0] for rank in keys for key in rank[micro]}), 6
                )

            def rows(workers, start=0):
                loader = DataLoader(
                    dataset,
                    batch_sampler=IndexedBatches(rank=1, **dict(args, start=start)),
                    num_workers=workers,
                )
                return [
                    (
                        b["sample_index"].tolist(),
                        b["images"].shape[1],
                        b["scene_id"],
                        b["frame_ids"],
                    )
                    for b in loader
                ]

            expected = rows(0)
            self.assertEqual(rows(2), expected)
            self.assertEqual(rows(2, 8), expected[8:])
            # With no short scenes, the explicit policy preserves legacy draws.
            path = catalog(Path(temp), lengths=(32, 40))
            old = SceneProbe(path, "train", view_counts=COUNTS)
            new = SceneProbe(path, "train", **ELIGIBLE)
            for rank in keys:
                for batch in rank:
                    for key in batch:
                        a, b = old[key], new[key]
                        self.assertEqual(
                            (a["scene_id"], a["frame_ids"]),
                            (b["scene_id"], b["frame_ids"]),
                        )

    def test_geometry_retry_stays_in_selected_scene_and_io_is_fatal(self):
        with tempfile.TemporaryDirectory() as temp:
            path = catalog(Path(temp))
            options = dict(
                ELIGIBLE,
                invalid_geometry=dict(policy="resample_same_scene", max_attempts=3),
            )
            dataset = FailedWindowProbe(path, "train", **options)
            with self.assertRaisesRegex(InsufficientGeometryError, "exhausted"):
                dataset[(120000, 16)]
            self.assertEqual(len(dataset.calls), 3)
            self.assertEqual(len({scene for scene, _ in dataset.calls}), 1)
            self.assertTrue(all(len(set(ids)) == 16 for _, ids in dataset.calls))
            dataset = FailedWindowProbe(path, "train", io_failure=True, **options)
            with self.assertRaisesRegex(OSError, "test IO failure"):
                dataset[(120000, 16)]
            self.assertEqual(len(dataset.calls), 1)

    def test_actual_trainer_pins_pools_publishes_audit_and_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = catalog(root, lengths=(12, 32))
            base = root / "base.pt"
            base.write_bytes(b"test-only-base")
            windows = {}
            for views in (2, 8):
                windows[views] = root / f"windows-{views}.json"
                atomic_json(
                    windows[views],
                    dict(
                        schema="fvtr-eval-windows-v1",
                        manifest_sha256=sha256(path),
                        views=views,
                        resolution=[16, 16],
                        windows=[
                            dict(
                                scene_id="val-32",
                                frame_ids=[f"f{i}" for i in range(views)],
                            )
                        ],
                    ),
                )
            cfg = yaml.safe_load(
                (ROOT / "configs/dl3dv_scene_v8.yaml").read_text(encoding="utf-8")
            )
            cfg.pop("initialization")
            cfg["model"] = dict(
                name="test", encoder_checkpoint=str(base), omega_checkpoint=str(base)
            )
            cfg["data"].update(manifest=str(path), resolution=[16, 16], backend="local")
            cfg["train"].pop("parameter_groups")
            cfg["train"].update(
                steps=4,
                warmup_steps=1,
                workers=0,
                bf16=False,
                save_every=2,
                eval_every=2,
            )
            cfg["evaluation"] = dict(
                windows=str(windows[2]),
                at_start=True,
                additional=[dict(name="8v", views=8, windows=str(windows[8]), every=2)],
            )

            def config(name):
                value = copy.deepcopy(cfg)
                value["runtime"] = dict(
                    device="cpu",
                    output_dir=str(root / name),
                    destinations=[str(root / (name + "-a")), str(root / (name + "-b"))],
                    resume=False,
                )
                return value

            with (
                patch("fvtr.training.trainer.create_dataset", SceneProbe),
                patch("fvtr.training.trainer.build_model", lambda _: TinyModel()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                train(config("full"))
                resumed = config("split")
                train(resumed, stop_after=2)
                resumed["runtime"]["resume"] = True
                train(resumed)

                class NextVersionProbe(SceneProbe):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        if self.view_sampling_report:
                            self.view_sampling_report["version"] += 1

                with patch("fvtr.training.trainer.create_dataset", NextVersionProbe):
                    with self.assertRaisesRegex(IOError, "Resume contract differs"):
                        train(resumed)

            states = []
            for name in ("full", "split"):
                pointer = json.loads((root / name / "latest.json").read_text())
                states.append(
                    torch.load(root / name / pointer["path"], weights_only=False)
                )
            a, b = states
            self.assertEqual(a["contract"]["schema"], "fvtr-training-v6")
            self.assertEqual(
                a["contract"]["training_view_scene_sampling"][
                    "eligible_scenes_by_views"
                ],
                {"2": 2, "4": 2, "8": 2, "16": 1},
            )
            self.assertEqual(a["consumed_samples"], 120004)
            for key in ("model", "optimizer", "scheduler"):
                torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
            for name in ("full", "full-a", "full-b"):
                report = json.loads((root / name / "view_sampling.json").read_text())
                self.assertEqual(report["manifest_sha256"], sha256(path))
                self.assertEqual(report["eligible_scenes_by_views"]["16"], 1)
            rows = [
                json.loads(line)
                for line in (root / "full/metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [r["views_per_scene"] for r in rows if r["phase"] == "train"], COUNTS
            )
            self.assertEqual(
                [r["step"] for r in rows if r["phase"] == "val_8v"], [0, 2, 4]
            )


if __name__ == "__main__":
    unittest.main()
