"""Publication fault recovery must retain both destinations and bounded shutdown."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fvtr.io.artifacts import Publisher
from fvtr.io.storage import Storage


class PublicationFailureTests(unittest.TestCase):
    def make_publisher(self, root, storage):
        pub = Publisher(root / "run", [str(root / "a"), str(root / "b")], storage)
        (pub.source / "metrics.jsonl").write_text('{"step":64}\n')
        return pub

    def test_close_recovers_transient_copy_without_recopying_healthy_payload(self):
        class Transient(Storage):
            def __init__(self):
                super().__init__("local", retries=1)
                self.calls = []

            def copy(self, source, destination):
                self.calls.append(destination)
                if (
                    destination.replace("\\", "/").endswith("/a/metrics.jsonl")
                    and self.calls.count(destination) == 1
                ):
                    raise OSError("temporary connection reset")
                return super().copy(source, destination)

        with tempfile.TemporaryDirectory() as directory:
            root, storage = Path(directory), Transient()
            pub = self.make_publisher(root, storage)
            with patch("fvtr.io.artifacts.time.sleep") as sleep:
                pub.close()
            sleep.assert_called_once_with(0.25)
            self.assertEqual(storage.calls.count(str(root / "a") + "/metrics.jsonl"), 2)
            self.assertEqual(storage.calls.count(str(root / "b") + "/metrics.jsonl"), 1)
            for dest in (root / "a", root / "b"):
                receipt = json.loads((dest / "publication_status.json").read_text())
                self.assertEqual(receipt["status"], "synced")
                self.assertEqual(receipt["errors"], [])
            self.assertEqual(pub.last_errors, [])

    def test_close_recovers_transient_receipt_readback(self):
        class StaleRead(Storage):
            def __init__(self):
                super().__init__("local", retries=1)
                self.reads = []

            def read_bytes(self, uri, **kwargs):
                self.reads.append(uri)
                if (
                    uri.replace("\\", "/").endswith("/a/publication_status.json")
                    and self.reads.count(uri) == 1
                ):
                    return b"stale receipt"
                return super().read_bytes(uri, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root, storage = Path(directory), StaleRead()
            pub = self.make_publisher(root, storage)
            with patch("fvtr.io.artifacts.time.sleep"):
                pub.close()
            self.assertEqual(
                storage.reads.count(str(root / "a") + "/publication_status.json"), 2
            )
            self.assertEqual(
                storage.reads.count(str(root / "b") + "/publication_status.json"), 2
            )
            self.assertEqual(pub.health()["errors"], [])

    def test_permanent_error_is_detailed_capped_and_mirror_still_written(self):
        class Broken(Storage):
            failures = 0

            def copy(self, source, destination):
                if destination.replace("\\", "/").endswith("/a/metrics.jsonl"):
                    self.failures += 1
                    raise OSError("permission denied")
                return super().copy(source, destination)

        with tempfile.TemporaryDirectory() as directory:
            root, storage = Path(directory), Broken("local", retries=1)
            pub = self.make_publisher(root, storage)
            output = io.StringIO()
            with (
                contextlib.redirect_stdout(output),
                patch("fvtr.io.artifacts.time.sleep") as sleep,
            ):
                with self.assertRaisesRegex(OSError, '"operation": "copy"') as caught:
                    pub.close()
            self.assertEqual(storage.failures, 3)
            self.assertEqual(
                [call.args[0] for call in sleep.call_args_list], [0.25, 0.5]
            )
            details = json.loads(str(caught.exception).split(": ", 1)[1])
            self.assertEqual(details[0]["path"], str(root / "a") + "/metrics.jsonl")
            self.assertIn('"error_type": "OSError"', str(caught.exception))
            self.assertIn("permission denied", output.getvalue())
            self.assertEqual((root / "b/metrics.jsonl").read_text(), '{"step":64}\n')
            error = json.loads((pub.source / "publication_status.json").read_text())[
                "errors"
            ][0]
            self.assertEqual(error["relative_path"], "metrics.jsonl")
            self.assertEqual(error["source"], str(pub.source / "metrics.jsonl"))
            self.assertEqual(error["destination"], str(root / "a"))

    def test_programming_error_is_not_retried_but_mirror_is_attempted(self):
        class Invalid(Storage):
            failures = 0

            def copy(self, source, destination):
                if destination.replace("\\", "/").endswith("/a/metrics.jsonl"):
                    self.failures += 1
                    raise ValueError("invalid destination configuration")
                return super().copy(source, destination)

        with tempfile.TemporaryDirectory() as directory:
            root, storage = Path(directory), Invalid("local", retries=1)
            pub = self.make_publisher(root, storage)
            with patch("fvtr.io.artifacts.time.sleep") as sleep:
                with self.assertRaisesRegex(ValueError, "invalid destination"):
                    pub.close()
            self.assertEqual(storage.failures, 1)
            sleep.assert_not_called()
            self.assertTrue((root / "b/metrics.jsonl").is_file())
            self.assertEqual(pub.last_errors[0]["error_type"], "ValueError")

    def test_retry_does_not_extend_expired_close_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            pub = self.make_publisher(Path(directory), Storage("local"))
            started = time.monotonic()
            with patch.object(
                pub, "publish", side_effect=OSError("connection reset")
            ) as publish:
                with self.assertRaisesRegex(
                    TimeoutError, "final publication retry.*NOT confirmed"
                ):
                    pub.close(timeout_seconds=0.05)
            self.assertLess(time.monotonic() - started, 0.5)
            self.assertEqual(publish.call_count, 1)
            self.assertIn("NOT confirmed", pub.health()["close_error"])

    def test_finite_close_recovers_and_caps_repeated_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            pub = self.make_publisher(Path(directory), Storage("local"))
            with patch.object(
                pub, "publish", side_effect=[OSError("reset"), None]
            ) as publish:
                pub.close(timeout_seconds=2)
            self.assertEqual(publish.call_count, 2)
            with patch.object(
                pub, "publish", side_effect=OSError("still down")
            ) as publish:
                with self.assertRaisesRegex(OSError, "still down"):
                    pub.close(timeout_seconds=2)
            self.assertEqual(publish.call_count, 3)

    def test_timed_out_inflight_copy_cannot_publish_receipt_or_retry(self):
        entered, release, finished = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )

        class Blocking(Storage):
            def __init__(self):
                super().__init__("local", retries=1)
                self.calls = []

            def copy(self, source, destination):
                self.calls.append(destination)
                entered.set()
                release.wait(5)
                return super().copy(source, destination)

        with tempfile.TemporaryDirectory() as directory:
            root, storage = Path(directory), Blocking()
            pub = self.make_publisher(root, storage)
            original = pub._final_publish

            def tracked_final(*args, **kwargs):
                try:
                    return original(*args, **kwargs)
                finally:
                    finished.set()

            try:
                with patch.object(pub, "_final_publish", side_effect=tracked_final):
                    with self.assertRaisesRegex(
                        TimeoutError, "final publication.*NOT confirmed"
                    ):
                        pub.close(timeout_seconds=0.05)
                self.assertTrue(entered.is_set())
            finally:
                release.set()
                self.assertTrue(finished.wait(2))
            self.assertEqual(len(storage.calls), 1)
            self.assertFalse((root / "a/publication_status.json").exists())
            self.assertFalse((root / "b/metrics.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
