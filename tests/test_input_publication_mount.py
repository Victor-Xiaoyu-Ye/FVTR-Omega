"""Output mounts may support file writes while rejecting POSIX rename."""

from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fvtr.io.artifacts import sha256
from fvtr.io.experiment import FILES, publish_snapshot
from fvtr.io.storage import Storage
from test_cluster_inputs import fixture, script


class InputPublicationMountTest(unittest.TestCase):
    def test_three_node_retry_reuses_snapshot_and_repairs_rename_disabled_mount(self):
        module = script("ensure_experiment.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            built, primary, mounted = root / "built", root / "primary", root / "mounted"
            recipe = fixture(built)
            ready = publish_snapshot(built, [str(primary)], recipe, Storage("local"))
            # Reproduce the failed job: payload already copied, ready rename failed.
            for path in [*FILES, "bundle.json"]:
                Storage("local").copy(
                    str(built / path), str(mounted / ready["snapshot"] / path)
                )
            (mounted / "ready.json.partial.previous-job").write_text(
                "{}", encoding="utf-8"
            )
            real_replace = os.replace

            def reject_mount_rename(source, target):
                if Path(target).is_relative_to(mounted):
                    raise PermissionError(
                        errno.EPERM, "Operation not permitted", str(target)
                    )
                return real_replace(source, target)

            with (
                patch("os.replace", side_effect=reject_mount_rename),
                patch.object(
                    module.subprocess,
                    "run",
                    side_effect=AssertionError("Published inputs must not rebuild"),
                ) as build,
                ThreadPoolExecutor(max_workers=3) as pool,
            ):
                futures = [
                    pool.submit(
                        module.ensure_inputs,
                        local=root / f"node{i}",
                        roots=[
                            str(primary),
                            str(mounted if i == 0 else root / f"mount{i}"),
                        ],
                        recipe=recipe,
                        deps=root / "unused-deps",
                        node_rank=i,
                        build=True,
                        backend="local",
                        workers=1,
                        timeout=10,
                        interval=0.01,
                        status_root=str(root / "job"),
                        nodes=3,
                    )
                    for i in range(3)
                ]
                self.assertEqual([f.result(timeout=15) for f in futures], [ready] * 3)
            build.assert_not_called()
            self.assertEqual(json.loads((mounted / "ready.json").read_text()), ready)
            self.assertEqual(json.loads((primary / "ready.json").read_text()), ready)
            for i in range(3):
                for path in [*FILES, "bundle.json"]:
                    self.assertEqual(
                        sha256(root / f"node{i}" / path), sha256(built / path)
                    )

    def test_bad_marker_readback_fails_but_still_publishes_other_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = fixture(root / "built")
            destinations = [str(root / "bad-mount"), str(root / "good")]

            class BadReadback(Storage):
                def copy(self, source, destination):
                    super().copy(source, destination)
                    if destination == destinations[0] + "/ready.json":
                        Path(destination).write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(IOError, "Published ready marker changed"):
                publish_snapshot(
                    root / "built", destinations, recipe, BadReadback("local")
                )
            self.assertTrue((root / "good/ready.json").is_file())
            receipt = json.loads((root / "built/input_publication.json").read_text())
            self.assertEqual(receipt["status"], "failed")
            self.assertEqual(len(receipt["errors"]), 1)

    def test_failed_mirror_marker_prevents_releasing_followers(self):
        module = script("ensure_experiment.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = fixture(root / "built")
            primary, mounted = str(root / "primary"), str(root / "mounted")
            publish_snapshot(root / "built", [primary], recipe, Storage("local"))

            class UnwritableMarker(Storage):
                def copy(self, source, destination):
                    if destination == mounted + "/ready.json":
                        raise PermissionError(
                            errno.EACCES, "test write denied", destination
                        )
                    return super().copy(source, destination)

            with (
                patch.object(module, "Storage", return_value=UnwritableMarker("local")),
                self.assertRaisesRegex(IOError, "test write denied"),
            ):
                module.ensure_inputs(
                    local=root / "node0",
                    roots=[primary, mounted],
                    recipe=recipe,
                    deps=root / "unused-deps",
                    node_rank=0,
                    nodes=3,
                    build=True,
                    backend="local",
                    status_root=str(root / "job"),
                )
            self.assertFalse((root / "job/plan.json").exists())
            self.assertFalse((root / "job/release.json").exists())
            self.assertTrue((Path(primary) / "ready.json").is_file())


if __name__ == "__main__":
    unittest.main()
