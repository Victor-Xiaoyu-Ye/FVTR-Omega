"""CPU publication and runtime limits retain device ownership until bounded exit."""

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

from test_cluster_inputs import script

from fvtr.io.artifacts import atomic_json


class CPUJobPublicationTest(unittest.TestCase):
    @contextmanager
    def processes(self, code=0, release_error=None):
        module = script("run_cpu_job.py")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            holder = Mock(pid=123, returncode=None)
            holder.poll.side_effect = lambda: holder.returncode
            child = Mock(pid=456, returncode=code, poll=Mock(return_value=code))
            tee = Mock(is_alive=Mock(return_value=False))
            released = threading.Event()
            atomic_json(out / "keepalive/ready.json", {})
            atomic_json(
                out / "keepalive/status.json",
                {"phase": "active", "unix_time": time.time()},
            )

            def release(*args):
                released.set()
                holder.returncode = 0
                if release_error:
                    raise release_error

            with (
                patch.object(
                    module, "launch", side_effect=[(holder, Mock()), (child, tee)]
                ),
                patch.object(module, "stop_process") as stop,
                patch.object(module, "release_holder", side_effect=release),
            ):
                yield module, out, holder, child, released, stop

    def test_slow_publication_finishes_before_device_release(self):
        with self.processes() as (module, out, holder, child, released, stop):

            def final(seconds):
                self.assertGreater(seconds, 0)
                self.assertFalse(released.is_set())
                time.sleep(0.25)
                self.assertFalse(released.is_set())
                self.assertIsNone(holder.poll())

            self.assertEqual(
                module.supervise(
                    ["cpu"],
                    ["holder"],
                    out,
                    lambda: False,
                    finalize=final,
                    publication_seconds=2,
                ),
                0,
            )
            self.assertTrue(released.is_set())
            stop.assert_called_once_with(child)

    def test_publication_failure_rejects_success_and_releases(self):
        with self.processes() as (module, out, _, _, released, _):
            final = Mock(side_effect=OSError("OBS unavailable"))
            with self.assertRaisesRegex(OSError, "OBS unavailable"):
                module.supervise(
                    ["cpu"],
                    ["holder"],
                    out,
                    lambda: False,
                    finalize=final,
                )
            final.assert_called_once()
            self.assertTrue(released.is_set())
            self.assertIn(
                "OBS unavailable",
                json.loads((out / "finalization_failure.json").read_text())["error"],
            )

    def test_blocked_publication_has_independent_deadline(self):
        unblock = threading.Event()
        try:
            with self.processes() as (module, out, _, _, released, _):
                started = time.monotonic()
                with self.assertRaisesRegex(TimeoutError, "publication timed out"):
                    module.supervise(
                        ["cpu"],
                        ["holder"],
                        out,
                        lambda: False,
                        finalize=lambda _: unblock.wait(20),
                        publication_seconds=0.15,
                    )
                self.assertLess(time.monotonic() - started, 2)
                self.assertTrue(released.is_set())
        finally:
            unblock.set()

    def test_holder_failure_during_publication_is_observed(self):
        unblock = threading.Event()
        try:
            with self.processes() as (module, out, holder, _, released, _):

                def final(_):
                    holder.returncode = 9
                    unblock.wait(20)

                with self.assertRaisesRegex(RuntimeError, "keepalive exited"):
                    module.supervise(
                        ["cpu"],
                        ["holder"],
                        out,
                        lambda: False,
                        finalize=final,
                        publication_seconds=2,
                    )
                self.assertTrue(released.is_set())
        finally:
            unblock.set()

    def test_child_error_survives_publication_and_release_errors(self):
        with self.processes(7, RuntimeError("release also failed")) as (
            module,
            out,
            _,
            _,
            released,
            _,
        ):
            self.assertEqual(
                module.supervise(
                    ["cpu"],
                    ["holder"],
                    out,
                    lambda: False,
                    finalize=Mock(side_effect=OSError("publish also failed")),
                ),
                7,
            )
            self.assertTrue(released.is_set())
            self.assertEqual(
                json.loads((out / "finalization_failure.json").read_text())[
                    "child_exit_code"
                ],
                7,
            )

    def test_finalization_error_survives_release_error(self):
        with (
            self.processes(release_error=RuntimeError("release also failed")) as (
                module,
                out,
                _,
                _,
                _,
                _,
            ),
            self.assertRaisesRegex(OSError, "publish failed"),
        ):
            module.supervise(
                ["cpu"],
                ["holder"],
                out,
                lambda: False,
                finalize=Mock(side_effect=OSError("publish failed")),
            )

    def test_invalid_limits_rejected(self):
        module = script("run_cpu_job.py")
        for limit in (-1, float("inf"), float("nan")):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                module.supervise(
                    [], [], Path("unused"), lambda: False, max_runtime_seconds=limit
                )
        for limit in (0, -1, float("inf"), float("nan")):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                module.finalize_while_active(lambda _: None, limit, lambda: None)

    def test_timeout_publishes_failed_status_before_release_and_preserves_timeout(self):
        for publication_fails in (False, True):
            with (
                self.subTest(publication_fails=publication_fails),
                self.processes() as (module, out, holder, child, released, stop),
            ):
                child.poll.return_value = None
                mirror = out / "remote-status.json"

                def publish(
                    seconds, mirror=mirror, publication_fails=publication_fails
                ):
                    self.assertGreater(seconds, 0)
                    self.assertTrue(stop.called)
                    self.assertFalse(released.is_set())
                    self.assertIsNone(holder.poll())
                    mirror.write_bytes((out / "status.json").read_bytes())
                    if publication_fails:
                        raise OSError("secondary publication failure")

                final = Mock(side_effect=publish)
                with self.assertRaisesRegex(TimeoutError, "CPU command timed out"):
                    module.supervise(
                        ["python", "prepare_inputs.py"],
                        ["holder"],
                        out,
                        lambda: False,
                        max_runtime_seconds=0.000001,
                        finalize=final,
                        publication_seconds=2,
                    )
                final.assert_called_once()
                self.assertTrue(released.is_set())
                status = json.loads(mirror.read_text())
                self.assertEqual(status["phase"], "failed")
                self.assertIn("CPU command timed out", status["error"])
                self.assertEqual(status["command"], "python prepare_inputs.py")
                self.assertGreater(status["elapsed_seconds"], 0)

    def test_real_command_timeout_stops_owned_processes(self):
        module = script("run_cpu_job.py")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "job"
            holder_script = Path(temp) / "holder.py"
            holder_script.write_text(
                "import json,os,sys,time\nfrom pathlib import Path\n"
                "p=Path(sys.argv[1]);p.mkdir()\n"
                "def write(name,phase):\n"
                " t=p/(name+'.tmp'); t.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),unix_time=time.time())))\n"
                " os.replace(t,p/name)\n"
                "write('status.json','active');write('ready.json','active')\n"
                "while not (p/'stop.request.json').exists():\n"
                " write('status.json','active');time.sleep(.02)\n"
                "write('status.json','released')\n",
                encoding="utf-8",
            )
            processes = []
            original = module.launch

            def launch(command, path):
                if Path(command[1]).name == "hold_npu_memory.py":
                    command = [
                        sys.executable,
                        str(holder_script),
                        str(out / "keepalive"),
                    ]
                result = original(command, path)
                processes.append(result[0])
                return result

            started = time.monotonic()
            argv = [
                "cpu-job",
                "--directory",
                str(out),
                "--max-runtime-seconds",
                "0.2",
                "--",
                sys.executable,
                "-c",
                "import time;time.sleep(30)",
            ]
            with (
                patch.object(module, "launch", side_effect=launch),
                patch.object(sys, "argv", argv),
                patch.object(module.signal, "signal"),
                self.assertRaisesRegex(TimeoutError, "CPU command timed out.*python"),
            ):
                module.main()
            self.assertLess(time.monotonic() - started, 5)
            self.assertEqual(len(processes), 2)
            self.assertTrue(all(process.poll() is not None for process in processes))
            self.assertEqual(
                json.loads((out / "keepalive/holder_release.json").read_text())[
                    "phase"
                ],
                "released",
            )
            status = json.loads((out / "status.json").read_text())
            self.assertEqual(status["phase"], "failed")
            self.assertIn("CPU command timed out", status["error"])
            self.assertIn("python", status["command"])
            self.assertGreater(status["elapsed_seconds"], 0)

    def test_blocked_publication_exits_supervisor_subprocess(self):
        module = script("run_cpu_job.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "job"
            fake = root / "holder.py"
            fake.write_text(
                "import json,os,sys,time\nfrom pathlib import Path\n"
                "p=Path(sys.argv[1]);p.mkdir()\n"
                "v=dict(phase='active',pid=os.getpid(),unix_time=time.time())\n"
                "(p/'status.json').write_text(json.dumps(v))\n"
                "(p/'ready.json').write_text(json.dumps(v))\n"
                "while not (p/'stop.request.json').exists():time.sleep(.02)\n"
                "v['phase']='released';(p/'status.json').write_text(json.dumps(v))\n",
                encoding="utf-8",
            )
            runner = root / "runner.py"
            runner.write_text(
                "import sys,threading,time\nfrom pathlib import Path\n"
                f"sys.path.insert(0,{str(Path(module.__file__).parent)!r})\n"
                "import run_cpu_job as m\n"
                "class Publisher:\n"
                " def __init__(self,*args):self.stop_event=threading.Event()\n"
                " def start(self):pass\n"
                " def close(self,seconds):time.sleep(30)\n"
                "m.Publisher=Publisher\noriginal=m.launch\n"
                "def launch(command,path):\n"
                " if Path(command[1]).name=='hold_npu_memory.py':\n"
                f"  command=[sys.executable,{str(fake)!r},{str(out / 'keepalive')!r}]\n"
                " return original(command,path)\n"
                "m.launch=launch\nm.main()\n",
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(runner),
                    "--directory",
                    str(out),
                    "--root",
                    str(root / "a"),
                    "--root",
                    str(root / "b"),
                    "--publication-timeout-seconds",
                    "0.15",
                    "--",
                    sys.executable,
                    "-c",
                    "print('CPU work completed')",
                ],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CPU job final publication timed out", result.stderr)
            self.assertEqual(
                json.loads((out / "status.json").read_text())["phase"], "failed"
            )
            self.assertEqual(
                json.loads((out / "keepalive/holder_release.json").read_text())[
                    "phase"
                ],
                "released",
            )


if __name__ == "__main__":
    unittest.main()
