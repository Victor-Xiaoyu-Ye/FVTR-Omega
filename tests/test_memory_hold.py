import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_cluster_inputs import script

from fvtr.io.artifacts import atomic_json


def args(directory, device=0):
    return SimpleNamespace(
        directory=str(directory),
        worker_device=device,
        devices=8,
        parent_pid=123,
        mib=256,
        matrix_size=4096,
        active_seconds=2,
        period_seconds=2,
        startup_seconds=300,
        stale_seconds=120,
    )


def tensor_api():
    return SimpleNamespace(
        npu=SimpleNamespace(
            device_count=lambda: 8, set_device=Mock(), synchronize=Mock()
        ),
        set_num_threads=Mock(),
        uint8="uint8",
        float16="float16",
        zeros=Mock(return_value=object()),
        full=Mock(return_value=Mock()),
        empty_like=Mock(side_effect=lambda x: Mock()),
        mm=Mock(),
    )


class MemoryHoldTest(unittest.TestCase):
    def test_every_device_runs_kernels_and_synchronizes_before_ready(self):
        module = script("hold_npu_memory.py")
        fake = tensor_api()
        with tempfile.TemporaryDirectory() as temp:
            for device in range(8):
                out = Path(temp) / f"device{device}"
                out.mkdir()
                stopped = [False]
                fake.mm.side_effect = lambda *a, **k: stopped.__setitem__(0, True)
                with (
                    patch.dict(sys.modules, torch=fake, torch_npu=SimpleNamespace()),
                    patch.object(module.os, "getppid", return_value=123),
                ):
                    module.worker(args(out, device), lambda: stopped[0])
                ready = json.loads((out / "ready.json").read_text())
                self.assertEqual(
                    (ready["device"], ready["iterations"], ready["phase"]),
                    (device, 1, "active"),
                )
            self.assertEqual(
                [c.kwargs["device"] for c in fake.zeros.call_args_list],
                [f"npu:{i}" for i in range(8)],
            )
            self.assertEqual(fake.mm.call_count, 8)
            self.assertEqual(fake.npu.synchronize.call_count, 8)
            self.assertTrue(
                all(c.args[0] == (4096, 4096) for c in fake.full.call_args_list)
            )
            self.assertTrue(all("out" in c.kwargs for c in fake.mm.call_args_list))

    def test_compute_failure_is_not_ready_and_records_failure(self):
        module = script("hold_npu_memory.py")
        fake = tensor_api()
        fake.mm.side_effect = RuntimeError("kernel failed")
        with tempfile.TemporaryDirectory() as temp:
            argv = [
                "hold",
                "--devices",
                "8",
                "--worker-device",
                "0",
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
                with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                    module.main()
            self.assertFalse((Path(temp) / "ready.json").exists())
            self.assertEqual(
                json.loads((Path(temp) / "status.json").read_text())["phase"], "failed"
            )

    def test_parent_exit_prevents_device_allocation(self):
        module = script("hold_npu_memory.py")
        fake = tensor_api()
        with (
            patch.object(module.os, "getppid", return_value=0),
            patch.dict(sys.modules, torch=fake),
        ):
            module.worker(args("unused"), lambda: False)
        fake.zeros.assert_not_called()

    def test_all_card_health_rejects_dead_stale_wrong_or_noncomputing_workers(self):
        module = script("hold_npu_memory.py")
        processes = [
            Mock(poll=Mock(return_value=None), returncode=None) for _ in range(2)
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "device0/status.json"
            good = dict(phase="active", device=0, iterations=10, unix_time=time.time())
            atomic_json(path, good)
            self.assertEqual(len(module.check_workers(processes, temp, 120)), 1)
            for bad in [
                dict(good, iterations=0),
                dict(good, device=1),
                dict(good, unix_time=time.time() - 121),
            ]:
                atomic_json(path, bad)
                with self.assertRaises((RuntimeError, TimeoutError)):
                    module.check_workers(processes, temp, 120)
            atomic_json(path, good)
            processes[1].poll.return_value = 7
            processes[1].returncode = 7
            with self.assertRaisesRegex(RuntimeError, "NPU 1 worker exited"):
                module.check_workers(processes, temp, 120)

    def test_supervisor_starts_and_releases_all_workers(self):
        module = script("hold_npu_memory.py")
        stopped = [False]
        children = []
        console = io.StringIO()
        with tempfile.TemporaryDirectory() as temp:

            def spawn(command, **kwargs):
                device = int(command[command.index("--worker-device") + 1])
                directory = Path(command[command.index("--directory") + 1])
                atomic_json(
                    directory / "status.json",
                    dict(
                        phase="active",
                        device=device,
                        iterations=1,
                        unix_time=time.time(),
                    ),
                )
                process = Mock(returncode=0)
                process.poll.return_value = None
                children.append(process)
                return process

            with (
                patch.object(module.subprocess, "Popen", side_effect=spawn),
                patch.object(
                    module.subprocess,
                    "run",
                    return_value=SimpleNamespace(
                        stdout="utilization sample", stderr="", returncode=0
                    ),
                ),
                patch.object(module.os, "getppid", return_value=123),
                patch.object(
                    module.time,
                    "sleep",
                    side_effect=lambda _: stopped.__setitem__(0, True),
                ),
                patch.object(module, "release_workers") as release,
                redirect_stdout(console),
            ):
                module.supervise(args(temp), lambda: stopped[0])
            ready = json.loads((Path(temp) / "ready.json").read_text())
            self.assertEqual(len(ready["workers"]), 8)
            self.assertEqual(len(children), 8)
            release.assert_called_once_with(children, Path(temp))
            for child in children:
                child.terminate.assert_not_called()
            self.assertEqual(
                (Path(temp) / "npu-smi.txt").read_text(), "utilization sample"
            )
            self.assertIn("NPU keepalive: active=8/8", console.getvalue())
            self.assertNotIn("utilization sample", console.getvalue())
            self.assertNotIn('"workers"', console.getvalue())

    def test_cooperative_stop_before_start_does_not_allocate_device(self):
        module = script("hold_npu_memory.py")
        fake = tensor_api()
        with tempfile.TemporaryDirectory() as temp:
            atomic_json(Path(temp) / "stop.request.json", {})
            argv = [
                "hold",
                "--devices",
                "8",
                "--worker-device",
                "0",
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
                module.main()
            fake.zeros.assert_not_called()
            self.assertFalse((Path(temp) / "ready.json").exists())
            self.assertEqual(
                json.loads((Path(temp) / "status.json").read_text())["phase"],
                "released",
            )


if __name__ == "__main__":
    unittest.main()
