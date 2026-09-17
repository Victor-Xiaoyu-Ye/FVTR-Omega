import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from test_cluster_inputs import script


class MemoryHoldTest(unittest.TestCase):
    def test_reserves_every_visible_requested_device_and_releases_on_parent_exit(self):
        module = script("hold_npu_memory.py")
        fake = SimpleNamespace(
            npu=SimpleNamespace(
                device_count=lambda: 8, set_device=Mock(), synchronize=Mock()
            ),
            uint8="uint8",
            zeros=Mock(side_effect=lambda *args, **kwargs: object()),
        )
        with tempfile.TemporaryDirectory() as temp:
            argv = [
                "hold",
                "--devices",
                "8",
                "--mib",
                "256",
                "--directory",
                temp,
                "--parent-pid",
                "123",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(sys.modules, torch=fake, torch_npu=SimpleNamespace()),
                patch.object(module.os, "getppid", side_effect=[123] * 8 + [0]),
                patch.object(module.signal, "signal"),
            ):
                module.main()
            self.assertEqual(
                [c.kwargs["device"] for c in fake.zeros.call_args_list],
                [f"npu:{i}" for i in range(8)],
            )
            self.assertTrue(
                all(c.args[0] == 256 * 1024**2 for c in fake.zeros.call_args_list)
            )
            self.assertEqual(
                json.loads((Path(temp) / "ready.json").read_text())["phase"], "holding"
            )
            self.assertEqual(
                json.loads((Path(temp) / "status.json").read_text())["phase"],
                "released",
            )

    def test_allocation_failure_never_reports_ready(self):
        module = script("hold_npu_memory.py")
        fake = SimpleNamespace(
            npu=SimpleNamespace(
                device_count=lambda: 2, set_device=Mock(), synchronize=Mock()
            ),
            uint8="uint8",
            zeros=Mock(side_effect=RuntimeError("test allocation failed")),
        )
        with tempfile.TemporaryDirectory() as temp:
            argv = [
                "hold",
                "--devices",
                "2",
                "--directory",
                temp,
                "--parent-pid",
                "123",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(sys.modules, torch=fake, torch_npu=SimpleNamespace()),
                patch.object(module.os, "getppid", return_value=123),
                patch.object(module.signal, "signal"),
            ):
                with self.assertRaisesRegex(RuntimeError, "allocation failed"):
                    module.main()
            self.assertFalse((Path(temp) / "ready.json").exists())
            self.assertEqual(
                json.loads((Path(temp) / "status.json").read_text())["phase"], "failed"
            )


if __name__ == "__main__":
    unittest.main()
