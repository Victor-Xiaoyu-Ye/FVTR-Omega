import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fvtr.io.storage import Storage
from test_cluster_inputs import script


class MoxPreparationTest(unittest.TestCase):
    def test_list_keeps_directory_identity_without_per_object_metadata(self):
        names = [f"frame_{i:05d}.png" for i in range(2000)] + ["same", "same/"]
        client = SimpleNamespace(
            exists=Mock(return_value=True),
            list_directory=Mock(return_value=names),
            is_directory=Mock(side_effect=AssertionError("Unexpected object HEAD")),
        )
        storage = Storage("mox")
        storage._client = Mock(return_value=("mox", client))
        for delimiter, recursive in (("/", False), ("", True)):
            rows = storage.list("obs://bucket/dir", delimiter)
            self.assertEqual(len(rows), 2002)
            self.assertFalse(any(r["directory"] for r in rows[:-1]))
            self.assertTrue(rows[-1]["directory"])
            client.list_directory.assert_called_with(
                "obs://bucket/dir", recursive=recursive, remove_sep=False
            )
        client.is_directory.assert_not_called()

    def test_preparation_mox_file_calls_are_serialized_across_storage_instances(self):
        state = dict(active=0, peak=0)
        counter_lock = threading.Lock()

        @contextlib.contextmanager
        def file(*args):
            with counter_lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.005)
                yield io.BytesIO(b"valid")
            finally:
                with counter_lock:
                    state["active"] -= 1

        client = SimpleNamespace(File=file)

        def read(index):
            storage = Storage("mox", serialize_mox=True)
            storage._client = Mock(return_value=("mox", client))
            return storage.read_bytes(f"obs://bucket/{index}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(list(pool.map(read, range(24))), [b"valid"] * 24)
        self.assertEqual(state, dict(active=0, peak=1))

    def test_audit_runtime_error_cancels_remaining_scenes_and_preserves_traceback(self):
        module = script("audit_dl3dv.py")
        calls = []

        def audit(scene, *args):
            calls.append(scene)
            if len(calls) == 1:
                raise SystemError("test native failure")
            time.sleep(0.01)
            return dict(id=scene, frames=["a"] * 8, audit=[], split="train")

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "manifest.json"
            argv = [
                "audit",
                "--rgb-cam-root",
                "rgb",
                "--depth-root",
                "depth",
                "--groups",
                "1K",
                "--max-scenes",
                "0",
                "--workers",
                "1",
                "--output",
                str(output),
            ]
            with (
                patch.object(module.sys, "argv", argv),
                patch.object(module, "Storage") as storage,
                patch.object(module, "audit_scene", side_effect=audit),
                contextlib.redirect_stdout(io.StringIO()) as stdout,
                contextlib.redirect_stderr(io.StringIO()) as stderr,
            ):
                storage.return_value.list.return_value = [
                    dict(uri=f"rgb/1K/scene{i}", directory=True) for i in range(100)
                ]
                with self.assertRaisesRegex(RuntimeError, "no manifest published"):
                    module.main()
            self.assertLess(len(calls), 100)
            self.assertFalse(output.exists())
            report = json.loads(output.with_suffix(".failed.json").read_text())
            self.assertEqual(report["completed"], 1)
            self.assertEqual(report["selected"], 100)
            self.assertEqual(report["errors"][0]["kind"], "io_or_unexpected")
            self.assertIn("AUDIT ERROR [1/100]", stdout.getvalue())
            self.assertNotIn("EXCLUDED", stdout.getvalue())
            self.assertIn("SystemError: test native failure", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
