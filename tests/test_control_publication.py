"""Mutable publication state must not use the immutable training-data cache."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fvtr.io.artifacts import Publisher, atomic_json, select_checkpoint_pointer
from fvtr.io.storage import Storage
from fvtr.training.completion import read_complete
import test_run_completion as completion_fixture


class CachedMox:
    def __init__(self):
        self.origin, self.cache, self.copies = {}, {}, []
        self.corrupt = None

    def File(self, uri, mode):
        assert mode == "rb"
        return io.BytesIO(self.cache.setdefault(uri, self.origin[uri]))

    def copy(self, source, destination):
        raw = Path(source).read_bytes()
        if destination == self.corrupt:
            raw = b"wrong remote bytes"
        self.origin[destination] = raw
        self.copies.append(destination)


class ControlPublicationTests(unittest.TestCase):
    def test_receipt_snapshot_comes_from_this_publication_not_mutable_local_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            roots = [str(root / "a"), str(root / "b")]
            pub = Publisher(root / "run", roots, Storage("local", retries=1))

            def concurrent_local_write(path, value):
                atomic_json(path, value)
                if Path(path) == pub.source / "publication_status.json":
                    atomic_json(path, {"status": "foreign writer"})

            with patch(
                "fvtr.io.artifacts.atomic_json", side_effect=concurrent_local_write
            ):
                pub.flush()
            for destination in roots:
                receipt = json.loads(
                    (Path(destination) / "publication_status.json").read_bytes()
                )
                self.assertEqual(receipt["status"], "synced")
                self.assertEqual(receipt["destinations"], roots)

    def test_cached_mox_overwrites_publish_fresh_and_parent_cache_is_preserved(self):
        fake = CachedMox()
        storage = Storage("mox", retries=1)
        roots = ["obs://primary/run", "obs://mirror/run"]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(storage, "_client", return_value=("mox", fake)),
            patch(
                "fvtr.io.fresh_metadata.read_mox_fresh",
                side_effect=lambda uri, limit: fake.origin[uri],
            ) as fresh,
        ):
            pub = Publisher(directory, roots, storage)
            for step in (0, 64, 1000):
                (Path(directory) / "rank_status.json").write_text(
                    json.dumps(dict(step=step, status="paused"))
                )
                pub.flush()
                for root in roots:
                    uri = root + "/publication_status.json"
                    # Prime/retain the ordinary dataset cache at the first revision.
                    storage.read_bytes(uri)
                    self.assertEqual(
                        storage.read_control(uri),
                        (Path(directory) / "publication_status.json").read_bytes(),
                    )
            self.assertTrue(fresh.called)
            for root in roots:
                uri = root + "/publication_status.json"
                self.assertNotEqual(storage.read_bytes(uri), storage.read_control(uri))
                self.assertEqual(json.loads(fake.origin[uri])["status"], "synced")

    def test_actual_corruption_still_fails_and_second_destination_is_attempted(self):
        fake = CachedMox()
        roots = ["obs://primary/run", "obs://mirror/run"]
        fake.corrupt = roots[0] + "/publication_status.json"
        storage = Storage("mox", retries=1)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(storage, "_client", return_value=("mox", fake)),
            patch(
                "fvtr.io.fresh_metadata.read_mox_fresh",
                side_effect=lambda uri, limit: fake.origin[uri],
            ),
        ):
            pub = Publisher(directory, roots, storage, local_keep_last=1)
            with patch.object(pub.retention, "prune") as prune:
                with self.assertRaisesRegex(OSError, "expected_sha256=") as caught:
                    pub.flush()
                prune.assert_not_called()
            self.assertIn("observed_bytes=18", str(caught.exception))
            self.assertIn(roots[1] + "/publication_status.json", fake.copies)
            self.assertEqual(pub.last_errors[0]["operation"], "receipt_readback")
            self.assertEqual(
                json.loads((Path(directory) / "publication_status.json").read_bytes())[
                    "status"
                ],
                "failed",
            )

    def test_control_read_routes_only_mox_and_retries_io_not_capability_error(self):
        storage = Storage("mox", retries=2)
        uri = "obs://bucket/latest.json"
        with (
            patch.object(storage, "_client", return_value=("mox", object())),
            patch("fvtr.io.fresh_metadata.read_mox_fresh") as fresh,
            patch("fvtr.io.storage.time.sleep") as sleep,
        ):
            fresh.side_effect = [OSError("reset"), b"new pointer"]
            self.assertEqual(storage.read_control(uri), b"new pointer")
            self.assertEqual(fresh.call_count, 2)
            sleep.assert_called_once_with(0.25)
            fresh.reset_mock()
            fresh.side_effect = RuntimeError("unsupported cache mode")
            with self.assertRaisesRegex(RuntimeError, "cache mode"):
                storage.read_control(uri)
            fresh.assert_called_once()
        with (
            patch.object(storage, "_client", return_value=("obs", object())),
            patch.object(storage, "read_bytes", return_value=b"direct") as ordinary,
            patch("fvtr.io.fresh_metadata.read_mox_fresh") as fresh,
        ):
            self.assertEqual(storage.read_control(uri, 123), b"direct")
            ordinary.assert_called_once_with(uri, max_bytes=123)
            fresh.assert_not_called()

    def test_completion_and_resume_observe_current_state_not_cached_metadata(self):
        fixture = completion_fixture.RunCompletionTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)

        class ControlOnly(Storage):
            def read_bytes(self, uri, **kwargs):
                raise AssertionError("Mutable state used ordinary cached read")

            def read_control(self, uri, max_bytes=128 * 1024**2):
                return Storage.read_bytes(self, uri, max_bytes)

        storage = ControlOnly("local", retries=1)
        report = read_complete(storage, fixture.roots, world=4, nodes=2)
        self.assertEqual(report["step"], 6000)
        digest = hashlib.sha256(
            json.dumps(fixture.contract, sort_keys=True).encode()
        ).hexdigest()
        self.assertEqual(
            select_checkpoint_pointer(storage, fixture.roots, digest)["step"], 6000
        )
        # A later invalid state is observed and rejected instead of reusing success.
        fixture.change("workers/rank2/rank_status.json", lambda v: v.update(step=64))
        with self.assertRaisesRegex(ValueError, "Rank 2"):
            read_complete(storage, fixture.roots, world=4, nodes=2)


if __name__ == "__main__":
    unittest.main()
