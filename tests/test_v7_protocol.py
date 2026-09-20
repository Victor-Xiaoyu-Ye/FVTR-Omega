"""Reuse pinned data without a second audit; publish and shard identical inputs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from fvtr.io.artifacts import atomic_json, sha256, Publisher
from fvtr.io.experiment import validate_payload
from fvtr.io.storage import Storage
from fvtr.training.evaluation_groups import load_groups
from test_cluster_inputs import FILES, fixture, script


class V7ProtocolTest(unittest.TestCase):
    def test_reused_data_three_nodes_single_export_no_audit_then_two_nodes(self):
        module = script("ensure_experiment.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            recipe = fixture(source)
            recipe.update(
                source_run="test-only",
                reuse_snapshot=dict(
                    roots=[str(root / "missing"), str(source)],
                    manifest_sha256=sha256(source / FILES[0]),
                    window_sha256=sha256(source / FILES[1]),
                ),
            )
            calls = []

            def child(command, **kwargs):
                name = Path(command[1]).name
                calls.append(name)

                def arg(key):
                    return Path(command[command.index(key) + 1])

                if name == "export_adapter.py":
                    arg("--output").mkdir(parents=True)
                    for file in FILES[2:]:
                        shutil.copyfile(
                            source / file, arg("--output") / Path(file).name
                        )
                elif name == "package_experiment.py":
                    atomic_json(
                        arg("--local") / "bundle.json",
                        dict(
                            schema="fvtr-experiment-v1",
                            files=[
                                dict(path=f, sha256=sha256(arg("--local") / f))
                                for f in FILES
                            ],
                        ),
                    )
                else:
                    self.fail("Unexpected data scan: " + name)

            roots = [str(root / "primary"), str(root / "mirror")]

            def run(rank, nodes, job):
                return module.ensure_inputs(
                    root / f"{job}-node{rank}",
                    roots,
                    recipe,
                    root / "no-deps-required",
                    rank,
                    build=True,
                    backend="local",
                    workers=1,
                    timeout=10,
                    interval=0.01,
                    nodes=nodes,
                    status_root=str(root / job),
                )

            with patch.object(module.subprocess, "run", side_effect=child):
                with ThreadPoolExecutor(max_workers=3) as pool:
                    ready = list(pool.map(lambda r: run(r, 3, "first"), range(3)))
                self.assertEqual(ready, [ready[0]] * 3)
                self.assertEqual(calls, ["export_adapter.py", "package_experiment.py"])
                with ThreadPoolExecutor(max_workers=2) as pool:
                    again = list(pool.map(lambda r: run(r, 2, "second"), range(2)))
                self.assertEqual(again, [ready[0]] * 2)
                self.assertEqual(len(calls), 2)
            for rank in range(3):
                validate_payload(root / f"first-node{rank}", recipe)
            recipe["reuse_snapshot"]["window_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Pinned data snapshot differs"):
                validate_payload(root / "first-node0", recipe)

    def test_group_identity_is_pinned_and_covers_every_scene(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "groups.json"
            dataset = type(
                "Data",
                (),
                dict(
                    window_fingerprint="windows",
                    windows=[dict(scene_id="a"), dict(scene_id="b")],
                ),
            )()
            data = dict(
                window_sha256="windows", groups=dict(listed=["a"], not_listed=["b"])
            )
            atomic_json(path, data)
            cfg = dict(scene_groups=dict(path=str(path), sha256=sha256(path)))
            groups, _ = load_groups(cfg, dataset)
            self.assertEqual(groups["not_listed"], {"b"})
            data["groups"]["not_listed"] = ["a"]
            atomic_json(path, data)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                load_groups(cfg, dataset)
            cfg["scene_groups"]["sha256"] = sha256(path)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                load_groups(cfg, dataset)

    def test_pose_depth_aliases_wait_for_checkpoint_upload_and_mirror_still_writes(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pub = Publisher(
                root / "local", [str(root / "a"), str(root / "b")], Storage("local")
            )
            (pub.source / "checkpoints").mkdir()
            (pub.source / "checkpoints/one.pt").write_bytes(b"payload")
            for name in ("best_pose", "best_depth", "latest"):
                atomic_json(
                    pub.source / (name + ".json"), dict(path="checkpoints/one.pt")
                )
            original = pub.storage.copy

            def copy(source, destination):
                if destination == str(root / "a") + "/checkpoints/one.pt":
                    raise IOError("injected upload failure")
                original(source, destination)

            with patch.object(pub.storage, "copy", side_effect=copy):
                with self.assertRaises(IOError):
                    pub.publish()
            self.assertFalse((root / "a/best_pose.json").exists())
            self.assertFalse((root / "a/best_depth.json").exists())
            self.assertTrue((root / "b/best_pose.json").exists())
            self.assertTrue((root / "b/checkpoints/one.pt").exists())


if __name__ == "__main__":
    unittest.main()
