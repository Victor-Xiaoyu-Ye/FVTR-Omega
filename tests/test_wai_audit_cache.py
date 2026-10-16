"""Report freshness without EXR/NPU dependencies; model stale cache semantics."""

import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fvtr.io.storage import Storage, join
from fvtr.io.wai_audit_reports import AuditReports
from fvtr.io.wai_audit_storage import audit_storage
from fvtr.io.wai_repair import fingerprint


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "wai_cache_summary_cli", ROOT / "scripts/summarize_wai_audit.py"
)
CLI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLI)


class FakeMox:
    """A content/metadata cache that writes do not invalidate, not real MoXing."""

    def __init__(self):
        self.origin, self.contents, self.metadata = {}, {}, {}
        self.file_io = SimpleNamespace(_USE_MEMARTS=True)
        self.negative_cache = True
        self.independent_metadata_cache = False
        self.corrupt_suffix = None
        self.copies = []

    def File(self, uri, mode):
        assert mode == "rb"
        if self.file_io._USE_MEMARTS:
            return io.BytesIO(self.contents.setdefault(uri, self.origin[uri]))
        return io.BytesIO(self.origin[uri])

    def exists(self, uri):
        if self.independent_metadata_cache or (
            self.file_io._USE_MEMARTS and self.negative_cache
        ):
            return self.metadata.setdefault(uri, uri in self.origin)
        return uri in self.origin

    def get_size(self, uri):
        return len(self.origin[uri])

    def copy(self, source, destination):
        raw = Path(source).read_bytes()
        if self.corrupt_suffix and destination.endswith(self.corrupt_suffix):
            raw = b"corrupted remotely"
        self.origin[destination] = raw
        self.copies.append(destination)

    def import_module(self, name):
        if name == "moxing":
            self.file_io._USE_MEMARTS = os.environ.get("USE_MEMARTS") == "1"
            return SimpleNamespace(file=self)
        assert name == "moxing.framework.file.file_io"
        return self.file_io


class WAIAuditCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fake = FakeMox()
        self.roots = ["obs://primary/audit", "obs://mirror/audit"]
        self.contract = {"schema": "test-contract", "chunk_frames": 2}
        self.enterContext(patch.dict(os.environ))
        self.enterContext(
            patch.object(Storage, "_client", return_value=("mox", self.fake))
        )
        self.enterContext(patch("fvtr.io.wai_audit_reports.time.sleep"))

    def reports(self, storage=None):
        return AuditReports(
            storage or Storage("mox", retries=1, serialize_mox=True),
            self.root,
            self.roots,
            self.contract,
        )

    def configured_storage(self, backend="auto"):
        with patch(
            "fvtr.io.wai_audit_storage.importlib.import_module",
            side_effect=self.fake.import_module,
        ):
            return audit_storage(backend)

    def test_old_cached_overwrite_reproduces_mismatch_with_useful_diagnostics(self):
        reports = self.reports()
        path = "attempts/job/node0/summary.json"
        reports.write(path, {"phase": "running"})
        with self.assertRaises(IOError) as caught:
            reports.write(path, {"phase": "complete"})
        for expected in (path, "attempt=3/3", "expected_sha256=", "observed_sha256="):
            self.assertIn(expected, str(caught.exception))
        for root in reports.roots:
            pointer = json.loads(self.fake.origin[join(root, path)])
            payload = json.loads(self.fake.origin[join(root, pointer["path"])])
            self.assertEqual(payload["phase"], "complete")

    def test_disabled_mode_ignores_existing_content_and_negative_metadata_cache(self):
        reports = self.reports()
        path = "attempts/job/node0/summary.json"
        self.assertIsNone(reports.read(path))
        reports.write(path, {"phase": "running"})
        reader = self.reports(self.configured_storage())
        self.assertEqual(reader.read(path, require_both=True)["phase"], "running")
        # Same-length payload first, then a different-length payload.
        for value in ("pending", "complete after additional progress"):
            reader.write(path, {"phase": value})
            cold_reader = self.reports(self.configured_storage())
            self.assertEqual(cold_reader.read(path, require_both=True)["phase"], value)
        self.assertEqual(os.environ["USE_MEMARTS"], "0")
        self.assertEqual(os.environ["USE_MEMARTS_PROXY"], "0")

    def test_preflight_checks_both_destinations_and_preserves_existing_chunks(self):
        reports = self.reports(self.configured_storage())
        reports.write("scenes/a/chunk.json", {"terminal_frames": 32})
        existing = dict(self.fake.origin)
        reports.preflight("attempts/new/node0")
        self.assertTrue(
            all(self.fake.origin[key] == raw for key, raw in existing.items())
        )
        for root in reports.roots:
            probes = [
                key for key in self.fake.origin if key.startswith(root + "/attempts/")
            ]
            self.assertEqual(len(probes), 1)
            pointer = json.loads(self.fake.origin[probes[0]])
            payload = json.loads(self.fake.origin[join(root, pointer["path"])])
            self.assertEqual(payload["probe_revision"], 2)

    def test_preflight_rejects_negative_cache_and_cached_overwrite(self):
        for negative in (True, False):
            with self.subTest(negative_metadata=negative):
                self.fake.negative_cache = negative
                with self.assertRaises(IOError) as caught:
                    self.reports().preflight("attempts/new/node0")
                expected = "probe failed" if negative else "pointer readback mismatch"
                self.assertIn(expected, str(caught.exception))

    def test_real_remote_pointer_corruption_still_fails_and_attempts_both_roots(self):
        reports = self.reports(self.configured_storage())
        self.fake.corrupt_suffix = "/summary.json"
        with self.assertRaisesRegex(IOError, "pointer readback mismatch"):
            reports.write("summary.json", {"phase": "complete"})
        for root in reports.roots:
            self.assertIn(join(root, "summary.json"), self.fake.copies)
        with self.assertRaisesRegex(IOError, "No valid"):
            reports.read("summary.json", require_both=True)

    def test_probe_rejects_independent_metadata_cache_even_with_memarts_disabled(self):
        reports = self.reports(self.configured_storage())
        self.fake.independent_metadata_cache = True
        with self.assertRaisesRegex(IOError, "probe failed"):
            reports.preflight("attempts/new/node0")

    def test_reader_observes_missing_running_and_complete_across_new_clients(self):
        writer = self.reports(self.configured_storage())
        observer = self.reports(self.configured_storage())
        path = "attempts/job/node0/summary.json"
        self.assertIsNone(observer.read(path))
        writer.write(path, dict(job_id="job", nodes=1, node_rank=0, finished=False))

        def finish(_):
            identity = dict(
                job_id="job",
                nodes=1,
                node_rank=0,
                selected_scenes_sha256=fingerprint([]),
            )
            writer.write(
                path,
                dict(
                    identity,
                    phase="complete",
                    finished=True,
                    complete=True,
                    training_ready=False,
                    assigned=0,
                    processed=0,
                    scenes=[],
                    statuses={},
                    category_counts={},
                ),
            )
            writer.write(
                "attempts/job/node0/run.json",
                dict(
                    identity,
                    contract=self.contract,
                    selected_scenes=[],
                    assigned_scenes=[],
                ),
            )

        with patch.object(CLI.time, "sleep", side_effect=finish):
            accepted = CLI.collect_shards(observer, [], 1, "job", 1, poll_seconds=0.01)
        self.assertEqual(accepted[0]["frames"], 0)
        self.assertEqual(accepted[0]["node_rank"], 0)

    def test_mode_check_never_mutates_an_already_initialized_cache(self):
        self.fake.file_io._USE_MEMARTS = True
        with (
            patch(
                "fvtr.io.wai_audit_storage.importlib.import_module",
                return_value=self.fake.file_io,
            ),
            self.assertRaisesRegex(RuntimeError, "fresh process"),
        ):
            audit_storage("mox")
        self.assertTrue(self.fake.file_io._USE_MEMARTS)
        self.assertEqual(self.fake.copies, [])

    def test_unknown_mox_implementation_fails_closed(self):
        with (
            patch(
                "fvtr.io.wai_audit_storage.importlib.import_module",
                return_value=SimpleNamespace(),
            ),
            self.assertRaisesRegex(RuntimeError, "cache interface"),
        ):
            audit_storage("mox")

    def test_non_mox_backends_do_not_change_cache_environment_or_import_mox(self):
        os.environ["USE_MEMARTS"] = "1"
        with patch("fvtr.io.wai_audit_storage.importlib.import_module") as importer:
            for backend in ("local", "obs"):
                self.assertEqual(audit_storage(backend).backend, backend)
            importer.assert_not_called()
        self.assertEqual(os.environ["USE_MEMARTS"], "1")
        self.assertEqual(Storage("auto").backend, "auto")

    def test_auto_only_falls_back_for_absent_mox_not_broken_dependencies(self):
        for missing in ("moxing", "a_missing_mox_dependency"):
            with patch(
                "fvtr.io.wai_audit_storage.importlib.import_module",
                side_effect=ModuleNotFoundError(name=missing),
            ):
                if missing == "moxing":
                    self.assertEqual(audit_storage("auto").backend, "obs")
                    with self.assertRaises(ModuleNotFoundError):
                        audit_storage("mox")
                else:
                    with self.assertRaises(ModuleNotFoundError):
                        audit_storage("auto")


if __name__ == "__main__":
    unittest.main()
