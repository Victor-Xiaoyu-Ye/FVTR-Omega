import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_cluster_inputs import script

from fvtr.io.artifacts import atomic_json


class CPUJobTest(unittest.TestCase):
    def run_fake(self, directory, *, code=0, startup_fail=False, stale=False):
        module = script("run_cpu_job.py")
        holder = Mock(returncode=None)
        holder.poll.return_value = 9 if startup_fail else None
        if startup_fail:
            holder.returncode = 9
        child = Mock(returncode=code, pid=456)
        child.poll.side_effect = [None, code]
        started = []

        def launch(command, path):
            started.append(command)
            if command == ["holder"]:
                if not startup_fail:
                    health = dict(
                        phase="active", unix_time=time.time() - (121 if stale else 0)
                    )
                    atomic_json(directory / "keepalive/status.json", health)
                    atomic_json(directory / "keepalive/ready.json", health)
                return holder, Mock()
            return child, Mock()

        def stop(process):
            if process is not None:
                process.returncode = 0

        with (
            patch.object(module, "launch", side_effect=launch),
            patch.object(module, "stop_process", side_effect=stop) as cleanup,
            patch.object(
                module, "release_holder", side_effect=lambda p, _: stop(p)
            ) as release,
            patch.object(module.time, "sleep"),
        ):
            if startup_fail or stale:
                with self.assertRaisesRegex(
                    RuntimeError,
                    "startup failed" if startup_fail else "heartbeat failed",
                ):
                    module.supervise(["cpu"], ["holder"], directory, lambda: False)
            else:
                self.assertEqual(
                    module.supervise(["cpu"], ["holder"], directory, lambda: False),
                    code,
                )
            release.assert_called_once_with(holder, directory / "keepalive")
            self.assertNotIn(holder, [c.args[0] for c in cleanup.call_args_list])
            if not startup_fail:
                self.assertIn(child, [c.args[0] for c in cleanup.call_args_list])
        self.assertEqual(
            started, [["holder"]] if startup_fail else [["holder"], ["cpu"]]
        )

    def test_success_waits_for_activity_and_preserves_command_failure(self):
        for code in (0, 7):
            with tempfile.TemporaryDirectory() as temp:
                self.run_fake(Path(temp), code=code)

    def test_device_startup_failure_does_not_start_cpu_command(self):
        with tempfile.TemporaryDirectory() as temp:
            self.run_fake(Path(temp), startup_fail=True)

    def test_stale_heartbeat_stops_cpu_command(self):
        with tempfile.TemporaryDirectory() as temp:
            self.run_fake(Path(temp), stale=True)

    def test_release_failure_does_not_hide_cpu_failure(self):
        module = script("run_cpu_job.py")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            atomic_json(out / "keepalive/ready.json", {})
            atomic_json(
                out / "keepalive/status.json",
                dict(phase="active", unix_time=time.time()),
            )
            for code in (0, 7):
                with self.subTest(cpu_exit=code):
                    holder = Mock(returncode=None, poll=Mock(return_value=None))
                    child = Mock(pid=456, returncode=code, poll=Mock(return_value=code))
                    with (
                        patch.object(
                            module,
                            "launch",
                            side_effect=[(holder, Mock()), (child, Mock())],
                        ),
                        patch.object(module, "stop_process"),
                        patch.object(
                            module,
                            "release_holder",
                            side_effect=RuntimeError("release failed"),
                        ),
                    ):
                        if code == 0:
                            with self.assertRaisesRegex(RuntimeError, "release failed"):
                                module.supervise(
                                    ["cpu"], ["holder"], out, lambda: False
                                )
                        else:
                            self.assertEqual(
                                module.supervise(
                                    ["cpu"], ["holder"], out, lambda: False
                                ),
                                code,
                            )

    def test_all_cleanup_runs_when_child_cleanup_raises(self):
        module = script("run_cpu_job.py")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            atomic_json(out / "keepalive/ready.json", {})
            atomic_json(
                out / "keepalive/status.json",
                dict(phase="active", unix_time=time.time()),
            )
            holder = Mock(returncode=None, poll=Mock(return_value=None))
            child = Mock(pid=456, returncode=0, poll=Mock(return_value=0))
            threads = [Mock(), Mock()]
            with (
                patch.object(
                    module, "launch", side_effect=list(zip([holder, child], threads))
                ),
                patch.object(
                    module, "stop_process", side_effect=OSError("child cleanup failed")
                ),
                patch.object(module, "release_holder") as release,
            ):
                with self.assertRaisesRegex(OSError, "child cleanup failed"):
                    module.supervise(["cpu"], ["holder"], out, lambda: False)
            release.assert_called_once_with(holder, out / "keepalive")
            for thread in threads:
                thread.join.assert_called_once()

    def test_original_startup_error_survives_release_error(self):
        module = script("run_cpu_job.py")
        holder = Mock(returncode=9, poll=Mock(return_value=9))
        with tempfile.TemporaryDirectory() as temp:
            with (
                patch.object(module, "launch", return_value=(holder, Mock())),
                patch.object(module, "stop_process"),
                patch.object(
                    module, "release_holder", side_effect=RuntimeError("cleanup error")
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "startup failed: 9"):
                    module.supervise(["cpu"], ["holder"], Path(temp), lambda: False)

    def test_posix_cleanup_terminates_then_kills_process_group(self):
        module = script("run_cpu_job.py")
        process = Mock(pid=123, poll=Mock(return_value=None))
        process.wait.side_effect = [subprocess.TimeoutExpired("cpu", 1), 0]
        with (
            patch.object(module.os, "name", "posix"),
            patch.object(module.os, "killpg", create=True) as kill,
            patch.object(module.signal, "SIGKILL", 9, create=True),
        ):
            module.stop_process(process, grace=1)
        self.assertEqual(
            [c.args for c in kill.call_args_list],
            [(123, signal.SIGTERM), (123, 9)],
        )

    def test_real_child_is_stopped_when_simulated_holder_dies(self):
        module = script("run_cpu_job.py")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            fake = out / "simulated_holder.py"
            fake.write_text(
                "import json,time,sys\nfrom pathlib import Path\n"
                "p=Path(sys.argv[1]);p.mkdir()\n"
                "v=json.dumps(dict(phase='active',unix_time=time.time()))\n"
                "(p/'status.json').write_text(v)\n(p/'ready.json').write_text(v)\n"
                "time.sleep(1.5)\nraise SystemExit(9)\n",
                encoding="utf-8",
            )
            launched = []
            original = module.launch

            def track(command, path):
                result = original(command, path)
                launched.append(result[0])
                return result

            with patch.object(module, "launch", side_effect=track):
                with self.assertRaisesRegex(RuntimeError, "exited during CPU work"):
                    module.supervise(
                        [sys.executable, "-c", "import time;time.sleep(30)"],
                        [sys.executable, str(fake), str(out / "keepalive")],
                        out,
                        lambda: False,
                    )
            self.assertEqual(len(launched), 2)
            self.assertTrue(all(p.poll() is not None for p in launched))

    def test_process_exit_race_does_not_abort_remaining_cleanup(self):
        module = script("run_cpu_job.py")
        process = Mock(pid=123, poll=Mock(return_value=None))
        with (
            patch.object(module.os, "name", "posix"),
            patch.object(
                module.os, "killpg", create=True, side_effect=ProcessLookupError
            ),
        ):
            module.stop_process(process)
        process.wait.assert_called_once()

    def test_main_dual_writes_command_result_before_release(self):
        module = script("run_cpu_job.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for phase, code in (("complete", 0), ("failed", 7)):
                out = root / phase
                mirrors = [root / f"{phase}-a", root / f"{phase}-b"]
                argv = [
                    "cpu-job",
                    "--directory",
                    str(out),
                    "--root",
                    str(mirrors[0]),
                    "--root",
                    str(mirrors[1]),
                    "--",
                    "dummy-cpu",
                ]

                def supervise(
                    command,
                    holder,
                    directory,
                    stopping,
                    phase=phase,
                    code=code,
                    **options,
                ):
                    atomic_json(
                        directory / "status.json",
                        dict(
                            phase="publishing",
                            command_phase=phase,
                            exit_code=code,
                        ),
                    )
                    options["finalize"](5)
                    return code

                with (
                    patch.object(sys, "argv", argv),
                    patch.object(module, "supervise", side_effect=supervise),
                    patch.object(module.signal, "signal"),
                ):
                    with self.assertRaises(SystemExit) as exit_result:
                        module.main()
                self.assertEqual(exit_result.exception.code, code)
                self.assertEqual(
                    json.loads((out / "status.json").read_text())["phase"], phase
                )
                for mirror in mirrors:
                    status = json.loads((mirror / "status.json").read_text())
                    self.assertEqual(status["phase"], "publishing")
                    self.assertEqual(status["command_phase"], phase)
                    self.assertEqual(status["exit_code"], code)
                    self.assertEqual(
                        json.loads((mirror / "publication_status.json").read_text())[
                            "status"
                        ],
                        "synced",
                    )


if __name__ == "__main__":
    unittest.main()
