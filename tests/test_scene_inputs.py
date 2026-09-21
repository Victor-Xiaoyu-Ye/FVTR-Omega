"""Three-node scene verification, pinned initialization and two-node input reuse."""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from fvtr.data.sampling import InsufficientGeometryError
from fvtr.data.scene_windows import verify_scene_windows, merge_scene_windows
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.experiment import fingerprint, input_files, validate_payload
from fvtr.io.scene_experiment import ensure_scene_inputs
from test_cluster_inputs import fixture
from test_scene_training import SceneData


def scene_fixture(root):
    recipe = fixture(root)
    scenes = [
        dict(id=f"scene-{i}", split="val", frames=[f"f{j}" for j in range(40)])
        for i in range(5)
    ]
    manifest = dict(
        schema="fvtr-dl3dv-v1",
        roots={k: recipe[k] for k in ("rgb_cam_root", "depth_root")},
        scenes=scenes,
        depth_filter_quantile=0.98,
    )
    atomic_json(root / "manifests/dl3dv_full.json", manifest)
    windows = json.loads((root / "manifests/dl3dv_eval_windows.json").read_text())
    windows.update(
        schema="fvtr-eval-windows-v1",
        manifest_sha256=sha256(root / "manifests/dl3dv_full.json"),
        windows=[dict(scene_id=s["id"], frame_ids=s["frames"][:2]) for s in scenes],
    )
    atomic_json(root / "manifests/dl3dv_eval_windows.json", windows)
    recipe.update(
        schema="fvtr-input-recipe-v2",
        builder_version=2,
        name="scene-test",
        source_run="own-run",
        source_consumed_samples=120000,
        catalog_sha256=fingerprint(scenes),
        multiview_evaluation=dict(
            views=8, resolution=[16, 16], seed=42, max_stride=2, windows_per_scene=2
        ),
        reuse_snapshot=dict(
            roots=[str(root)],
            manifest_sha256=sha256(root / "manifests/dl3dv_full.json"),
            window_sha256=sha256(root / "manifests/dl3dv_eval_windows.json"),
        ),
    )
    (root / "initialization/stage.safetensors").write_bytes(b"test-only-stage-payload")
    meta = json.loads((root / "initialization/adapter.json").read_text())
    meta.update(
        schema="fvtr-stage-init-v1",
        source_consumed_samples=120000,
        sha256=sha256(root / "initialization/stage.safetensors"),
    )
    atomic_json(root / "initialization/stage.json", meta)
    return recipe, manifest


def load_probe(dataset, scene, ids, index):
    sample = SceneData()[(index, len(ids))]
    sample.update(scene_id=scene["id"], frame_ids=[scene["frames"][i] for i in ids])
    return sample


class SceneInputsTest(unittest.TestCase):
    def test_three_nodes_verify_disjoint_shards_then_reuse_with_two_nodes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            recipe, manifest = scene_fixture(source)
            calls = []
            first = set()

            def load(dataset, scene, ids, index):
                calls.append(scene["id"])
                if scene["id"] not in first:
                    first.add(scene["id"])
                    raise InsufficientGeometryError(
                        "test invalid first candidate",
                        details=dict(
                            bytes_read=10, frame_ids=[scene["frames"][i] for i in ids]
                        ),
                    )
                return load_probe(dataset, scene, ids, index)

            exports = []

            def child(command, **kwargs):
                script = Path(command[1]).name

                def arg(key):
                    return Path(command[command.index(key) + 1])

                if script == "export_stage.py":
                    exports.append(script)
                    arg("--output").mkdir(parents=True)
                    for name in ("stage.json", "stage.safetensors"):
                        shutil.copyfile(
                            source / "initialization" / name, arg("--output") / name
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
                return ensure_scene_inputs(
                    root / f"{job}-node{rank}",
                    roots,
                    recipe,
                    root / "unused-deps",
                    rank,
                    True,
                    "local",
                    1,
                    10,
                    0.01,
                    str(root / job),
                    nodes,
                )

            with (
                patch("fvtr.data.scene_windows.DL3DVOnline._load_window", load),
                patch("fvtr.io.scene_experiment.subprocess.run", side_effect=child),
            ):
                with ThreadPoolExecutor(max_workers=3) as pool:
                    ready = list(pool.map(lambda r: run(r, 3, "job1"), range(3)))
                self.assertEqual(ready, [ready[0]] * 3)
                self.assertEqual(exports, ["export_stage.py"])
                reads = len(calls)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    second = list(pool.map(lambda r: run(r, 2, "job2"), range(2)))
                self.assertEqual(second, [ready[0]] * 2)
                self.assertEqual(len(calls), reads)
                # A completed run may retain an old three-node build plan.
                # Ready inputs must bypass it even with a changed preparation topology.
                with ThreadPoolExecutor(max_workers=2) as pool:
                    stale_plan = list(pool.map(lambda r: run(r, 2, "job1"), range(2)))
                self.assertEqual(stale_plan, [ready[0]] * 2)
                self.assertEqual(len(calls), reads)
                self.assertEqual(exports, ["export_stage.py"])
            for rank in range(3):
                validate_payload(root / f"job1-node{rank}", recipe)
            protocol = json.loads(
                (root / "job1-node0/manifests/dl3dv_eval_windows_8v.json").read_text()
            )
            self.assertEqual(len(protocol["windows"]), 10)
            self.assertEqual(len(protocol["verification"]["rejected_candidates"]), 5)
            self.assertEqual(
                {w["scene_id"] for w in protocol["windows"]},
                {s["id"] for s in manifest["scenes"]},
            )
            broken = copy.deepcopy(protocol)
            broken["windows"].pop()
            atomic_json(
                root / "job1-node0/manifests/dl3dv_eval_windows_8v.json", broken
            )
            with self.assertRaisesRegex(ValueError, "lost or duplicated"):
                validate_payload(root / "job1-node0", recipe)

    def test_io_error_is_not_repaired_and_shard_coverage_is_strict(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe, manifest = scene_fixture(root / "source")
            path = root / "source/manifests/dl3dv_full.json"
            protocol = recipe["multiview_evaluation"]
            with patch(
                "fvtr.data.scene_windows.DL3DVOnline._load_window",
                side_effect=OSError("permission denied"),
            ):
                with self.assertRaisesRegex(OSError, "permission denied"):
                    verify_scene_windows(
                        path,
                        protocol,
                        0,
                        1,
                        root / "bad.json",
                        root / "cache",
                        "local",
                        1,
                    )
            self.assertFalse((root / "bad.json").exists())
            with patch("fvtr.data.scene_windows.DL3DVOnline._load_window", load_probe):
                shards = [
                    verify_scene_windows(
                        path,
                        protocol,
                        i,
                        2,
                        root / f"shard{i}.json",
                        root / "cache",
                        "local",
                        1,
                    )
                    for i in range(2)
                ]
            merged = merge_scene_windows(manifest, sha256(path), protocol, shards)
            self.assertEqual(len(merged["windows"]), 10)
            shards[1]["scenes"].pop()
            with self.assertRaisesRegex(ValueError, "coverage"):
                merge_scene_windows(manifest, sha256(path), protocol, shards)


if __name__ == "__main__":
    unittest.main()
