import importlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fvtr.io import fresh_metadata

FAKE_MOX = """
import atexit
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from .framework.file import file_io

print('fake MoX import log without newline', end='')
if os.environ.get('USE_MEMARTS') == '0':
    assert 'torch' not in __import__('sys').modules
cache = {}

class Stream(io.BytesIO):
    def close(self):
        Path(os.environ['FAKE_MOX_CLOSED']).write_text('closed')
        super().close()

def open_file(uri, mode):
    assert mode == 'rb'
    assert os.environ['USE_MEMARTS_PROXY'] == ('1' if file_io._USE_MEMARTS else '0')
    if os.environ.get('FAKE_MOX_SLEEP'):
        time.sleep(float(os.environ['FAKE_MOX_SLEEP']))
    if os.environ.get('FAKE_MOX_ERROR'):
        raise PermissionError('Access denied; security_token=' +
                              os.environ['FAKE_SECRET_TOKEN'])
    if os.environ.get('FAKE_MOX_HTTP_ERROR'):
        response = json.loads(os.environ['FAKE_MOX_HTTP_ERROR'])
        raise Exception(response, 'Error occurs when accessing to OBS.')
    path = Path(os.environ['FAKE_MOX_ROOT']) / uri.rsplit('/', 1)[-1]
    if not file_io._USE_MEMARTS or uri not in cache:
        try:
            value = path.read_bytes()
        except FileNotFoundError:
            value = None
        if file_io._USE_MEMARTS:
            cache[uri] = value
    else:
        value = cache[uri]
    if value is None:
        raise FileNotFoundError('NoSuchKey: ' + uri)
    return Stream(value)

file = SimpleNamespace(File=open_file)
if os.environ.get('FAKE_MOX_EXIT'):
    atexit.register(lambda: os._exit(int(os.environ['FAKE_MOX_EXIT'])))
"""


class FreshMetadataTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        package = self.root / "moxing"
        package.mkdir()
        (package / "__init__.py").write_text(textwrap.dedent(FAKE_MOX))
        for path in (package / "framework", package / "framework" / "file"):
            path.mkdir()
            (path / "__init__.py").write_text("")
        self.file_io = package / "framework" / "file" / "file_io.py"
        self.file_io.write_text(
            "import os\n_USE_MEMARTS = os.environ.get('USE_MEMARTS') != '0'\n"
        )
        self.uri = "obs://test-bucket/pointer.json"
        self.object = self.root / "pointer.json"
        self.closed = self.root / "closed"
        self.env = patch.dict(
            os.environ,
            {
                "PYTHONPATH": str(self.root),
                "FAKE_MOX_ROOT": str(self.root),
                "FAKE_MOX_CLOSED": str(self.closed),
                "USE_MEMARTS": "1",
                "USE_MEMARTS_PROXY": "1",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.modules = {
            name: module
            for name, module in list(sys.modules.items())
            if name == "moxing" or name.startswith("moxing.")
        }
        for name in self.modules:
            del sys.modules[name]
        sys.path.insert(0, str(self.root))
        self.addCleanup(self.restore_imports)

    def restore_imports(self):
        sys.path.remove(str(self.root))
        for name in list(sys.modules):
            if name == "moxing" or name.startswith("moxing."):
                del sys.modules[name]
        sys.modules.update(self.modules)

    def parent_read(self):
        mox = importlib.import_module("moxing")
        with mox.file.File(self.uri, "rb") as stream:
            return stream.read()

    def test_fresh_child_sees_same_and_different_length_overwrites(self):
        self.object.write_bytes(b"first")
        self.assertEqual(self.parent_read(), b"first")
        self.assertEqual(fresh_metadata.read_mox_fresh(self.uri, 64), b"first")
        for value in (b"other", b"different length"):
            self.object.write_bytes(value)
            self.assertEqual(self.parent_read(), b"first")
            self.assertEqual(fresh_metadata.read_mox_fresh(self.uri, 64), value)
        self.assertEqual(os.environ["USE_MEMARTS"], "1")
        self.assertEqual(os.environ["USE_MEMARTS_PROXY"], "1")
        self.assertTrue(sys.modules["moxing.framework.file.file_io"]._USE_MEMARTS)
        self.assertTrue(self.closed.exists())

    def test_fresh_child_sees_missing_then_present_with_negative_parent_cache(self):
        with self.assertRaises(FileNotFoundError):
            self.parent_read()
        with self.assertRaisesRegex(FileNotFoundError, "FileNotFoundError.*NoSuchKey"):
            fresh_metadata.read_mox_fresh(self.uri, 64)
        self.object.write_bytes(b"created")
        with self.assertRaises(FileNotFoundError):
            self.parent_read()
        self.assertEqual(fresh_metadata.read_mox_fresh(self.uri, 64), b"created")

    def test_missing_or_enabled_cache_capability_fails_closed(self):
        self.object.write_bytes(b"valid")
        for source in ("_USE_MEMARTS = True\n", "unrelated = False\n"):
            with self.subTest(source=source):
                self.file_io.write_text(source)
                with self.assertRaisesRegex(RuntimeError, "Cannot verify MoXing"):
                    fresh_metadata.read_mox_fresh(self.uri, 64)
                self.assertFalse(self.closed.exists())

    def test_limits_close_the_stream_and_accept_exact_boundary(self):
        for value, phrase in ((b"", "Empty metadata"), (b"12345", "read limit")):
            with self.subTest(value=value):
                self.object.write_bytes(value)
                with self.assertRaisesRegex(RuntimeError, phrase):
                    fresh_metadata.read_mox_fresh(self.uri, 4)
                self.assertTrue(self.closed.exists())
        self.object.write_bytes(b"1234")
        self.assertEqual(fresh_metadata.read_mox_fresh(self.uri, 4), b"1234")

    def test_child_errors_keep_kind_and_redact_secret_values(self):
        with (
            patch.dict(
                os.environ, FAKE_MOX_ERROR="1", FAKE_SECRET_TOKEN="private-token-value"
            ),
            self.assertRaises(PermissionError) as raised,
        ):
            fresh_metadata.read_mox_fresh(self.uri, 64)
        message = str(raised.exception)
        self.assertIn("PermissionError", message)
        self.assertIn("Access denied", message)
        self.assertNotIn("private-token-value", message)
        self.assertNotIn("fake MoX import", message)

    def test_timeout_is_bounded_and_subprocess_is_reaped(self):
        self.object.write_bytes(b"valid")
        processes = []
        original = subprocess.Popen

        def spawn(*args, **kwargs):
            process = original(*args, **kwargs)
            processes.append(process)
            return process

        before = time.monotonic()
        with (
            patch.dict(os.environ, FAKE_MOX_SLEEP="30"),
            patch.object(fresh_metadata.subprocess, "Popen", side_effect=spawn),
            self.assertRaisesRegex(TimeoutError, "exceeded"),
        ):
            fresh_metadata.read_mox_fresh(self.uri, 64, timeout_seconds=0.3)
        self.assertLess(time.monotonic() - before, 10)
        self.assertEqual(len(processes), 1)
        self.assertIsNotNone(processes[0].poll())

    def test_failure_exit_rejects_prior_successful_frame(self):
        self.object.write_bytes(b"valid")
        with (
            patch.dict(os.environ, FAKE_MOX_EXIT="9"),
            self.assertRaisesRegex(RuntimeError, "exited unsuccessfully.*9"),
        ):
            fresh_metadata.read_mox_fresh(self.uri, 64)

    def test_structured_mox_http_errors_preserve_status_classification(self):
        cases = [
            ({"status": 404, "reason": "Not Found"}, FileNotFoundError),
            ({"header": [["error-code", "NoSuchKey"]]}, FileNotFoundError),
            ({"errorCode": "NoSuchKey"}, FileNotFoundError),
            ({"status": 403, "reason": "Access Denied"}, PermissionError),
            ({"status": 503, "reason": "Service Unavailable"}, OSError),
            ({"reason": "Object named 404/report.json"}, RuntimeError),
        ]
        for response, expected in cases:
            with (
                self.subTest(response=response),
                patch.dict(os.environ, FAKE_MOX_HTTP_ERROR=json.dumps(response)),
                self.assertRaises(expected) as raised,
            ):
                fresh_metadata.read_mox_fresh(self.uri, 64)
            self.assertIn("Exception", str(raised.exception))
            self.assertIn("Error occurs when accessing to OBS", str(raised.exception))

    def test_failed_exit_does_not_turn_missing_reply_into_successful_probe(self):
        response = {"status": 404, "reason": "Not Found"}
        with (
            patch.dict(
                os.environ, FAKE_MOX_HTTP_ERROR=json.dumps(response), FAKE_MOX_EXIT="9"
            ),
            self.assertRaisesRegex(RuntimeError, "outside its error protocol.*9"),
        ):
            fresh_metadata.read_mox_fresh(self.uri, 64)

    def test_invalid_arguments_do_not_spawn_child(self):
        cases = [
            ("local.json", 32, 1),
            ("obs://bucket", 32, 1),
            ("obs://user:pass@bucket/object", 32, 1),
            (self.uri, True, 1),
            (self.uri, 0, 1),
            (self.uri, 32, 0),
            (self.uri, 32, float("inf")),
        ]
        with patch.object(fresh_metadata.subprocess, "run") as run:
            for args in cases:
                with self.subTest(args=args), self.assertRaises(ValueError):
                    fresh_metadata.read_mox_fresh(*args)
            run.assert_not_called()

    def test_invalid_frames_are_not_accepted(self):
        cases = [
            (None, 0, "no unique response"),
            ('{"ok":true,"body_base64":"dmFsaWQ="}', 2, "no unique response"),
            ("invalid-json", 1, "invalid JSON"),
            ("[]", 1, "invalid response"),
            ('{"ok":true,"body_base64":"!invalid"}', 1, "invalid bytes"),
            ('{"ok":true,"body_base64":""}', 1, "outside read limits"),
            ('{"ok":true,"body_base64":"dmFsaWQ="}', 1, "outside read limits"),
        ]
        for payload, count, error in cases:
            with self.subTest(payload=payload, count=count):

                def response(*args, payload=payload, count=count, **kwargs):
                    request = json.loads(kwargs["input"])
                    frame = (request["prefix"] + str(payload) + "\n").encode()
                    return subprocess.CompletedProcess(args[0], 0, frame * count, b"")

                with (
                    patch.object(
                        fresh_metadata.subprocess, "run", side_effect=response
                    ),
                    self.assertRaisesRegex(RuntimeError, error),
                ):
                    fresh_metadata.read_mox_fresh(self.uri, 4)


if __name__ == "__main__":
    unittest.main()
