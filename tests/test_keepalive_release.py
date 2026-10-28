"""Release is proven by process exit, not by a stop request or receipt alone."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fvtr.io import keepalive_release as release
from fvtr.io.artifacts import atomic_json


class KeepaliveReleaseTest(unittest.TestCase):
    def fake_process(self, directory, pid, *, code=0):
        process = Mock(pid=pid, returncode=None)
        process.poll.side_effect = lambda: process.returncode

        def wait(timeout=None):
            self.assertTrue((directory / release.STOP_FILE).exists())
            atomic_json(directory / "status.json", dict(phase="released", pid=pid))
            process.returncode = code
            return code

        process.wait.side_effect = wait
        return process

    def test_every_worker_gets_stop_before_wait_and_no_signal(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            children = [
                self.fake_process(out / f"device{i}", 100 + i) for i in range(3)
            ]
            first_wait = children[0].wait.side_effect

            def wait(timeout=None):
                for i in range(3):
                    self.assertTrue((out / f"device{i}" / release.STOP_FILE).exists())
                return first_wait(timeout)

            children[0].wait.side_effect = wait
            report = release.release_workers(children, out, grace=1)
            self.assertEqual(report["phase"], "released")
            self.assertEqual(len(report["workers"]), 3)
            for process in children:
                process.terminate.assert_not_called()
                process.kill.assert_not_called()
                self.assertEqual(process.poll(), 0)
            self.assertEqual(
                json.loads((out / "release.json").read_text(encoding="utf-8"))["phase"],
                "released",
            )

    def test_real_delayed_worker_release_waits_for_exit_after_receipt(self):
        # A device runtime can take time to tear down after Python's finally block.
        code = (
            "import json,os,sys,time\nfrom pathlib import Path\n"
            "p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True)\n"
            "while not (p/'stop.request.json').exists(): time.sleep(.01)\n"
            "(p/'status.json').write_text(json.dumps(dict(phase='released',pid=os.getpid())))\n"
            "time.sleep(.25)\n"
        )
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            process = subprocess.Popen(
                [sys.executable, "-c", code, str(out / "device0")]
            )
            try:
                start = time.monotonic()
                with (
                    patch.object(
                        process, "terminate", wraps=process.terminate
                    ) as terminate,
                    patch.object(process, "kill", wraps=process.kill) as kill,
                ):
                    release.release_workers([process], out, grace=5)
                self.assertGreaterEqual(time.monotonic() - start, 0.20)
                self.assertEqual(process.poll(), 0)
                terminate.assert_not_called()
                kill.assert_not_called()
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)

    def test_worker_failure_still_releases_sibling(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            bad = Mock(
                pid=101,
                returncode=9,
                poll=Mock(return_value=9),
                wait=Mock(return_value=9),
            )
            atomic_json(out / "device0/status.json", dict(phase="failed", pid=101))
            good = self.fake_process(out / "device1", 102)
            with self.assertRaisesRegex(RuntimeError, "101"):
                release.release_workers([bad, good], out, grace=1)
            self.assertEqual(good.poll(), 0)
            self.assertTrue((out / "device1" / release.STOP_FILE).exists())
            rows = json.loads((out / "release.json").read_text(encoding="utf-8"))[
                "workers"
            ]
            self.assertTrue(rows[0]["error"])
            self.assertEqual(rows[1]["error"], [])

    def test_released_receipt_does_not_hide_later_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            process = self.fake_process(out / "device0", 101, code=9)
            with self.assertRaisesRegex(RuntimeError, "process exit code: 9"):
                release.release_workers([process], out, grace=1)
            report = json.loads((out / "release.json").read_text(encoding="utf-8"))
            row = report["workers"][0]
            self.assertEqual(row["last_status"], {"phase": "released", "pid": 101})
            self.assertEqual(row["returncode"], 9)
            self.assertEqual(report["phase"], "failed")
            self.assertFalse(row["forced"])

    def test_stop_request_write_failure_still_cleans_every_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            bad = Mock(pid=101, returncode=None)
            bad.poll.side_effect = lambda: bad.returncode
            bad.wait.side_effect = lambda timeout=None: (
                bad.returncode if bad.returncode is not None else self.timeout()
            )
            bad.terminate.side_effect = lambda: setattr(bad, "returncode", -15)
            good = self.fake_process(out / "device1", 102)

            def write(path, value):
                if path == out / "device0" / release.STOP_FILE:
                    raise OSError("stop request unavailable")
                atomic_json(path, value)

            with patch.object(release, "atomic_json", side_effect=write):
                with self.assertRaisesRegex(RuntimeError, "stop request unavailable"):
                    release.release_workers([bad, good], out, grace=0.01)
            self.assertTrue(all(p.poll() is not None for p in (bad, good)))
            bad.terminate.assert_called_once()
            good.terminate.assert_not_called()
            report = json.loads((out / "release.json").read_text(encoding="utf-8"))
            self.assertEqual(report["phase"], "failed")
            self.assertTrue(
                any(
                    "stop request unavailable" in e
                    for e in report["workers"][0]["error"]
                )
            )
            self.assertEqual(report["workers"][1]["error"], [])

    def test_holder_deadline_allows_worker_escalation_and_utilization_query(self):
        self.assertGreater(
            release.HOLDER_RELEASE_SECONDS,
            release.WORKER_RELEASE_SECONDS
            + release.TERM_SECONDS
            + release.KILL_SECONDS
            + 10,
        )

    def test_missing_corrupt_or_mismatched_receipt_blocks_success(self):
        for content in (
            None,
            "{broken",
            "[]",
            {"phase": "active", "pid": 101},
            {"phase": "released", "pid": 102},
        ):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as temp:
                out = Path(temp)
                directory = out / "device0"
                directory.mkdir()
                if content is not None:
                    (directory / "status.json").write_text(
                        content if isinstance(content, str) else json.dumps(content),
                        encoding="utf-8",
                    )
                process = Mock(
                    pid=101,
                    returncode=0,
                    poll=Mock(return_value=0),
                    wait=Mock(return_value=0),
                )
                with self.assertRaisesRegex(RuntimeError, "release receipt"):
                    release.release_workers([process], out, grace=1)

    def test_forced_cleanup_is_failure_even_with_zero_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            process = Mock(pid=101, returncode=None)
            process.poll.side_effect = lambda: process.returncode
            process.wait.side_effect = lambda timeout=None: (
                process.returncode if process.returncode is not None else self.timeout()
            )

            def terminate():
                atomic_json(
                    out / "device0/status.json", dict(phase="released", pid=101)
                )
                process.returncode = 0

            process.terminate.side_effect = terminate
            with self.assertRaisesRegex(RuntimeError, "forced cleanup"):
                release.release_workers([process], out, grace=0.01)
            row = json.loads((out / "release.json").read_text(encoding="utf-8"))[
                "workers"
            ][0]
            self.assertTrue(row["forced"])
            self.assertEqual(row["returncode"], 0)
            process.terminate.assert_called_once()

    @staticmethod
    def timeout():
        raise subprocess.TimeoutExpired("fake worker", 0.01)

    def test_signal_exit_race_does_not_skip_other_worker_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            children = [Mock(pid=100 + i, returncode=None) for i in range(2)]
            for process in children:
                process.poll.side_effect = lambda p=process: p.returncode
                process.wait.side_effect = lambda timeout=None, p=process: (
                    p.returncode if p.returncode is not None else self.timeout()
                )

            def race():
                children[0].returncode = 0
                atomic_json(
                    out / "device0/status.json", dict(phase="released", pid=100)
                )
                raise ProcessLookupError("already exited")

            def kill_second():
                children[1].returncode = -9

            children[0].terminate.side_effect = race
            children[1].kill.side_effect = kill_second
            with self.assertRaises(RuntimeError):
                release.release_workers(children, out, grace=0.01)
            children[1].terminate.assert_called_once()
            children[1].kill.assert_called_once()
            self.assertTrue(all(p.poll() is not None for p in children))
            self.assertEqual(
                len(
                    json.loads((out / "release.json").read_text(encoding="utf-8"))[
                        "workers"
                    ]
                ),
                2,
            )

    def test_holder_cooperates_without_process_group_signal(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            holder = self.fake_process(out, 100)
            fake_os = SimpleNamespace(name="posix", getpid=os.getpid, killpg=Mock())
            with patch.object(release, "os", fake_os):
                result = release.release_holder(holder, out, grace=1)
            self.assertEqual(result["phase"], "released")
            fake_os.killpg.assert_not_called()
            holder.terminate.assert_not_called()

    def test_holder_timeout_cleans_owned_group_but_cannot_start_model(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            holder = Mock(pid=100, returncode=None)
            holder.poll.side_effect = lambda: holder.returncode
            holder.wait.side_effect = lambda timeout=None: (
                holder.returncode if holder.returncode is not None else self.timeout()
            )

            def signal_group(pid, sig):
                if sig == getattr(signal, "SIGKILL", 9):
                    holder.returncode = -9

            fake_os = SimpleNamespace(
                name="posix", getpid=os.getpid, killpg=Mock(side_effect=signal_group)
            )
            with (
                patch.object(release, "os", fake_os),
                patch.object(release.signal, "SIGKILL", 9, create=True),
            ):
                with self.assertRaisesRegex(RuntimeError, "keepalive release failed"):
                    release.release_holder(holder, out, grace=0.01)
            self.assertIn(
                (100, signal.SIGTERM), [c.args for c in fake_os.killpg.call_args_list]
            )
            self.assertIn((100, 9), [c.args for c in fake_os.killpg.call_args_list])
            self.assertEqual(holder.poll(), -9)


if __name__ == "__main__":
    unittest.main()
