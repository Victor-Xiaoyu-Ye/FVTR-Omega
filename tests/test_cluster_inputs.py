import importlib.util
import json
from pathlib import Path
import tempfile
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import Mock, patch

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.experiment import (
    FILES,
    fingerprint,
    publish_snapshot,
    resolve_ready,
    stage_snapshot,
    wait_ready,
)
from fvtr.io.storage import Storage
from fvtr.training.trainer import IndexedBatches
from fvtr.training.runtime import Runtime


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(root):
    recipe = dict(
        schema="fvtr-input-recipe-v1",
        builder_version=1,
        name="test-only",
        rgb_cam_root="rgb",
        depth_root="depth",
        resolution=[16, 16],
        views=2,
        seed=42,
        max_stride=1,
        windows_per_scene=1,
        source_step=200,
        source_checkpoint_sha256="a" * 64,
        encoder_sha256="b" * 64,
        omega_sha256="c" * 64,
    )
    scenes = [dict(id="scene", split="val", frames=["a", "b"])]
    recipe["catalog_sha256"] = fingerprint(scenes)
    atomic_json(
        root / FILES[0],
        dict(
            schema="fvtr-dl3dv-v1",
            scenes=scenes,
            roots={k: recipe[k] for k in ("rgb_cam_root", "depth_root")},
        ),
    )
    atomic_json(
        root / FILES[1],
        dict(
            manifest_sha256=sha256(root / FILES[0]),
            verification=dict(all_windows_decoded=True),
            **{
                k: recipe[k]
                for k in (
                    "resolution",
                    "views",
                    "seed",
                    "max_stride",
                    "windows_per_scene",
                )
            },
            windows=[dict(scene_id="scene", frame_ids=["a", "b"])],
        ),
    )
    (root / FILES[2]).parent.mkdir(parents=True, exist_ok=True)
    (root / FILES[2]).write_bytes(b"test-only-adapter-payload")
    atomic_json(
        root / FILES[3],
        dict(
            sha256=sha256(root / FILES[2]),
            source_pointer=dict(step=200, sha256=recipe["source_checkpoint_sha256"]),
            encoder_sha256=recipe["encoder_sha256"],
            omega_sha256=recipe["omega_sha256"],
        ),
    )
    atomic_json(
        root / "bundle.json",
        dict(
            schema="fvtr-experiment-v1",
            files=[dict(path=n, sha256=sha256(root / n)) for n in FILES],
        ),
    )
    return recipe


class ClusterInputsTest(unittest.TestCase):
    def test_publication_retries_existing_large_weights_without_byte_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            built = root / "built"
            recipe = fixture(built)
            roots = [str(root / "a"), str(root / "b")]
            weight_copies = []

            class StreamOnlyStorage(Storage):
                def read_bytes(self, uri, **kwargs):
                    if uri.endswith(".safetensors"):
                        raise ValueError("Object exceeds read limit: " + uri)
                    return super().read_bytes(uri, **kwargs)

                def copy(self, source, destination):
                    if destination.endswith(".safetensors"):
                        weight_copies.append(destination)
                    return super().copy(source, destination)

            class OldReadbackStorage(StreamOnlyStorage):
                def checksum(self, uri, **kwargs):
                    self.read_bytes(uri)  # Reproduce the old publication failure.
                    return super().checksum(uri, **kwargs)

            with self.assertRaisesRegex(IOError, "Object exceeds read limit"):
                publish_snapshot(built, roots, recipe, OldReadbackStorage("local"))
            self.assertEqual(len(weight_copies), 2)
            self.assertFalse((root / "a/ready.json").exists())
            self.assertFalse((root / "b/ready.json").exists())

            storage = StreamOnlyStorage("local")
            ready = publish_snapshot(built, roots, recipe, storage)
            self.assertEqual(len(weight_copies), 2)  # Reused both uploaded objects.
            for target in roots:
                self.assertEqual(
                    json.loads((Path(target) / "ready.json").read_text()), ready
                )
            corrupt = root / "a" / ready["snapshot"] / FILES[2]
            corrupt.write_bytes(b"test damaged tail")
            publish_snapshot(built, roots, recipe, storage)
            self.assertEqual(len(weight_copies), 3)
            self.assertEqual(sha256(corrupt), sha256(built / FILES[2]))

    def test_package_upload_uses_complete_stream_checksum_and_reports_size(self):
        module = script("package_experiment.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            built, remote = root / "built", root / "remote"
            fixture(built)
            remote.mkdir()

            class StreamOnlyStorage(Storage):
                def read_bytes(self, *args, **kwargs):
                    raise AssertionError("Artifact verification must stream")

            args = [
                "package_experiment.py",
                "--local",
                str(built),
                "--destination",
                str(remote),
                "--backend",
                "local",
            ]
            with (
                patch.object(module, "Storage", StreamOnlyStorage),
                patch("sys.argv", args),
            ):
                module.main()
            receipt = json.loads((built / "publication_receipt.json").read_text())
            self.assertEqual(receipt["status"], "verified")
            for entry in receipt["files"]:
                self.assertEqual(entry["bytes"], (built / entry["path"]).stat().st_size)
                self.assertEqual(entry["sha256"], sha256(remote / entry["path"]))

    def test_read_only_input_mode_does_not_start_a_new_audit(self):
        module = script("ensure_experiment.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = fixture(root / "built")
            with patch.object(
                module, "wait_ready", side_effect=AssertionError("waited")
            ):
                for node_rank in range(3):
                    with self.assertRaisesRegex(
                        FileNotFoundError, "Inputs are not prepared"
                    ):
                        module.ensure_inputs(
                            root / f"node{node_rank}",
                            [str(root / "a"), str(root / "b")],
                            recipe,
                            root / "deps",
                            node_rank,
                            build=False,
                            backend="local",
                            builder=lambda *args: self.fail("built on a training node"),
                        )

    def test_builder_reuses_audit_after_window_verification_failure(self):
        module = script("ensure_experiment.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            recipe = fixture(source)
            pilot = root / "deps/manifests/dl3dv_pilot32.json"
            atomic_json(pilot, {"test_only": True})
            recipe.update(
                pilot_sha256=sha256(pilot),
                samples_per_scene=3,
                source_run="obs://test/run",
            )
            calls = []

            def copy(name, destination):
                destination = Path(destination)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / name, destination)

            def child(command, **kwargs):
                name = Path(command[1]).name
                calls.append(name)
                arg = lambda key: command[command.index(key) + 1]
                if name == "audit_dl3dv.py":
                    copy(FILES[0], arg("--output"))
                elif name == "build_eval_windows.py":
                    copy(FILES[1], arg("--output"))
                elif name == "verify_eval_windows.py":
                    if calls.count(name) == 1:
                        raise subprocess.CalledProcessError(1, command)
                    atomic_json(arg("--report"), {"status": "verified"})
                elif name == "export_adapter.py":
                    for payload in FILES[2:]:
                        copy(payload, Path(arg("--output")) / Path(payload).name)
                elif name == "package_experiment.py":
                    copy("bundle.json", Path(arg("--local")) / "bundle.json")
                else:
                    self.fail(name)

            with patch.object(module.subprocess, "run", side_effect=child):
                with self.assertRaises(subprocess.CalledProcessError):
                    module.build_inputs(
                        root / "cache", root / "deps", recipe, "local", 1
                    )
                self.assertFalse((root / "cache.building/bundle.json").exists())
                work = module.build_inputs(
                    root / "cache", root / "deps", recipe, "local", 1
                )
                module.build_inputs(root / "cache", root / "deps", recipe, "local", 1)
            self.assertEqual(calls.count("audit_dl3dv.py"), 1)
            self.assertEqual(calls.count("verify_eval_windows.py"), 2)
            self.assertEqual(calls.count("export_adapter.py"), 1)
            self.assertTrue((work / "bundle.json").exists())

    def test_contract_consensus_rejects_mixed_node_inputs(self):
        runtime = Runtime.__new__(Runtime)
        runtime.all_objects = Mock(return_value=["same"] * 24)
        runtime.require_consensus("same", "Training contract")
        runtime.all_objects = Mock(return_value=["same"] * 23 + ["other"])
        with self.assertRaisesRegex(ValueError, "differs across ranks"):
            runtime.require_consensus("same", "Training contract")

    def test_three_nodes_only_leader_builds_and_every_node_reads_same_snapshot(self):
        module = script("ensure_experiment.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = fixture(root / "built")
            roots = [str(root / "primary"), str(root / "mirror")]
            calls = []

            def build(*args):
                calls.append(args)
                return root / "built"

            with ThreadPoolExecutor(max_workers=3) as pool:
                followers = [
                    pool.submit(
                        module.ensure_inputs,
                        root / f"node{i}",
                        roots,
                        recipe,
                        root / "deps",
                        i,
                        True,
                        "local",
                        1,
                        5,
                        0.01,
                        build,
                    )
                    for i in (1, 2)
                ]
                leader = module.ensure_inputs(
                    root / "node0",
                    roots,
                    recipe,
                    root / "deps",
                    0,
                    True,
                    "local",
                    builder=build,
                )
                self.assertEqual(
                    [f.result(timeout=10) for f in followers], [leader, leader]
                )
            self.assertEqual(len(calls), 1)
            repeated = module.ensure_inputs(
                root / "node0",
                roots,
                recipe,
                root / "deps",
                0,
                True,
                "local",
                builder=lambda *a: self.fail("rebuilt"),
            )
            self.assertEqual(repeated, leader)

    def test_partial_publication_attempts_mirror_and_does_not_commit_primary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = fixture(root / "built")
            roots = [str(root / "a"), str(root / "b")]

            class FaultyStorage(Storage):
                def copy(self, source, destination):
                    if destination.startswith(roots[0]) and destination.endswith(
                        "adapter.safetensors"
                    ):
                        raise OSError("test upload failure")
                    return super().copy(source, destination)

            with self.assertRaisesRegex(IOError, "publication failed"):
                publish_snapshot(root / "built", roots, recipe, FaultyStorage("local"))
            self.assertFalse((root / "a/ready.json").exists())
            self.assertTrue((root / "b/ready.json").exists())
            publish_snapshot(root / "built", roots, recipe, Storage("local"))
            self.assertEqual(
                (root / "a/ready.json").read_bytes(),
                (root / "b/ready.json").read_bytes(),
            )

    def test_corrupt_primary_read_falls_back_and_publication_repairs_same_version(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = fixture(root / "built")
            roots = [str(root / "a"), str(root / "b")]
            ready = publish_snapshot(root / "built", roots, recipe, Storage("local"))
            bad = root / "a" / ready["snapshot"] / FILES[2]
            bad.write_bytes(b"corrupt")
            stage_snapshot(root / "node", roots, ready, recipe, "local")
            self.assertEqual(
                (root / "node" / FILES[2]).read_bytes(), b"test-only-adapter-payload"
            )
            publish_snapshot(root / "node", roots, recipe, Storage("local"))
            self.assertEqual(bad.read_bytes(), b"test-only-adapter-payload")

    def test_different_ready_version_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = fixture(root / "built")
            roots = [str(root / "a"), str(root / "b")]
            ready = publish_snapshot(root / "built", roots, recipe, Storage("local"))
            changed = dict(
                ready, bundle_sha256="d" * 64, snapshot="snapshots/" + "d" * 64
            )
            atomic_json(root / "a/ready.json", changed)
            with self.assertRaisesRegex(ValueError, "mirrors disagree"):
                resolve_ready(Storage("local"), roots, fingerprint(recipe))
            with self.assertRaises(IOError):
                publish_snapshot(root / "built", roots, recipe, Storage("local"))
            self.assertEqual(json.loads((root / "a/ready.json").read_text()), changed)

    def test_follower_reports_leader_failure_and_has_bounded_timeout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            status = root / "status"
            atomic_json(
                status / "status.json",
                dict(
                    status="failed", recipe_sha256="a" * 64, error="test audit failure"
                ),
            )
            with self.assertRaisesRegex(
                RuntimeError, "Node 0 input preparation failed"
            ):
                wait_ready(
                    Storage("local"),
                    [str(root / "absent")],
                    "a" * 64,
                    timeout=1,
                    interval=0.001,
                    status_root=str(status),
                )
            with self.assertRaises(TimeoutError):
                wait_ready(
                    Storage("local"),
                    [str(root / "absent")],
                    "a" * 64,
                    timeout=0,
                    interval=0.001,
                )

    def test_topology_changes_between_runs_and_sample_partition_is_complete(self):
        topology = script("check_topology.py")
        for nodes in (1, 2, 3, 6):
            world = nodes * 8
            for rank in range(nodes):
                result = topology.validate(
                    nodes,
                    rank,
                    8,
                    "node0",
                    dict(
                        VC_WORKER_NUM=str(nodes),
                        VC_TASK_INDEX=str(rank),
                        VC_WORKER_HOSTS=",".join(f"node{i}" for i in range(nodes)),
                    ),
                )
                self.assertEqual(result["world_size"], world)
            indices = [
                x
                for rank in range(world)
                for batch in IndexedBatches(0, 2, 1, rank, world)
                for x in batch
            ]
            self.assertEqual(sorted(indices), list(range(2 * world)))
        with self.assertRaisesRegex(ValueError, "VC_WORKER_NUM"):
            topology.validate(3, 0, 8, "node0", {"VC_WORKER_NUM": "4"})
        with self.assertRaises(ValueError):
            topology.validate(3, 3, 8, "node0", {})
        with self.assertRaises(ValueError):
            topology.validate(3, 0, 8, "127.0.0.1", {})


if __name__ == "__main__":
    unittest.main()
