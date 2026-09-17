"""Local verification must avoid SDK initialization without hiding bad artifacts."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fvtr.io.dependencies import REQUIRED, prepare_dependencies, read_bundle


class DependenciesTest(unittest.TestCase):
    def bundle(self, root, value=b"test-only"):
        files = []
        for name in (*REQUIRED, "licenses/test.txt"):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
            files.append(dict(path=name, sha256=hashlib.sha256(value).hexdigest()))
        (root / "bundle.json").write_text(
            json.dumps(dict(schema="fvtr-dependencies-v1", files=files))
        )

    def test_complete_local_bundle_never_initializes_remote_storage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.bundle(root)
            with patch(
                "fvtr.io.dependencies.Storage",
                side_effect=AssertionError("Unexpected SDK access"),
            ):
                receipt = prepare_dependencies(root, ["obs://unused/dependencies/v1"])
            self.assertEqual(receipt["mode"], "local")
            self.assertTrue(
                all(f["source"] == "verified_local" for f in receipt["files"])
            )

    def test_cli_local_verification_without_torch_or_sdk_imports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.bundle(root)
            script = (
                Path(__file__).resolve().parents[1] / "scripts/prepare_dependencies.py"
            )
            code = """
import builtins, runpy, sys
original = builtins.__import__
def checked(name, *args, **kwargs):
    if name.split('.')[0] in {'moxing', 'obs', 'torch', 'torch_npu'}:
        raise AssertionError('Unexpected heavyweight import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = checked
script, local = sys.argv[1:]
sys.argv = [script, '--local', local, '--root', 'obs://unused/dependencies/v1']
runpy.run_path(script, run_name='__main__')
"""
            result = subprocess.run(
                [sys.executable, "-c", code, str(script), str(root)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("no OBS client initialized", result.stdout)

    def test_missing_and_corrupt_files_repair_through_mirror(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache, remote = root / "cache", root / "remote"
            self.bundle(cache)
            self.bundle(remote)
            (cache / REQUIRED[0]).write_bytes(b"broken")
            (cache / REQUIRED[1]).unlink()
            receipt = prepare_dependencies(
                cache, [str(root / "missing"), str(remote)], backend="local"
            )
            self.assertEqual(receipt["mode"], "staged")
            self.assertEqual((cache / REQUIRED[0]).read_bytes(), b"test-only")
            self.assertEqual((cache / REQUIRED[1]).read_bytes(), b"test-only")

    def test_stale_success_receipt_does_not_hide_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache, remote = root / "cache", root / "remote"
            self.bundle(cache)
            self.bundle(remote)
            prepare_dependencies(cache, [str(remote)], backend="local")
            (cache / REQUIRED[0]).write_bytes(b"broken")
            (remote / REQUIRED[0]).write_bytes(b"broken")
            with self.assertRaisesRegex(IOError, "SHA256 mismatch"):
                prepare_dependencies(cache, [str(remote)], backend="local")

    def test_refresh_is_explicit_and_remote_failure_is_not_ignored(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache, remote = root / "cache", root / "remote"
            self.bundle(cache, b"v1")
            self.bundle(remote, b"v2")
            prepare_dependencies(cache, [str(remote)], backend="local")
            self.assertEqual((cache / REQUIRED[0]).read_bytes(), b"v1")
            prepare_dependencies(cache, [str(remote)], backend="local", refresh=True)
            self.assertEqual((cache / REQUIRED[0]).read_bytes(), b"v2")
            with self.assertRaises(IOError):
                prepare_dependencies(
                    cache, [str(root / "missing")], backend="local", refresh=True
                )

    def test_invalid_manifest_cannot_take_local_fast_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.bundle(root)
            path = root / "bundle.json"
            original = json.loads(path.read_text())
            for invalid in (
                "../outside",
                "C:/outside",
                "a\\..\\outside",
                "bundle.json",
            ):
                with self.subTest(path=invalid):
                    candidate = json.loads(json.dumps(original))
                    candidate["files"].append(dict(path=invalid, sha256="0" * 64))
                    path.write_text(json.dumps(candidate))
                    with self.assertRaises(ValueError):
                        read_bundle(path)
            path.write_text(json.dumps(dict(schema="fvtr-dependencies-v1", files=[])))
            with self.assertRaises(ValueError):
                read_bundle(path)

    def test_experiment_bundle_pin_rejects_valid_but_different_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache, remote = root / "cache", root / "remote"
            self.bundle(cache, b"old")
            self.bundle(remote, b"new")
            for folder in (cache, remote):
                path = folder / "bundle.json"
                bundle = json.loads(path.read_text())
                bundle["schema"] = "fvtr-experiment-v1"
                path.write_text(json.dumps(bundle))
            expected = hashlib.sha256((remote / "bundle.json").read_bytes()).hexdigest()
            options = dict(
                required=REQUIRED, schema="fvtr-experiment-v1", bundle_sha256=expected
            )
            receipt = prepare_dependencies(
                cache, [str(remote)], backend="local", **options
            )
            self.assertEqual(receipt["mode"], "staged")
            self.assertEqual((cache / REQUIRED[0]).read_bytes(), b"new")
            with patch(
                "fvtr.io.dependencies.Storage", side_effect=AssertionError("SDK access")
            ):
                receipt = prepare_dependencies(cache, ["obs://unused"], **options)
            self.assertEqual(receipt["mode"], "local")
            with self.assertRaisesRegex(IOError, "SHA256 mismatch"):
                prepare_dependencies(
                    cache,
                    [str(remote)],
                    backend="local",
                    required=REQUIRED,
                    schema="fvtr-experiment-v1",
                    bundle_sha256="0" * 64,
                )


class DistributedEntryPointTest(unittest.TestCase):
    def test_preimported_torchrun_module_does_not_warn_or_reexecute(self):
        script = Path(__file__).resolve().parents[1] / "scripts/launch_distributed.py"
        code = """
import runpy, sys
import torch.distributed.run
sys.argv = [sys.argv[1], '--help']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
        env = dict(os.environ, PYTHONWARNINGS="error::RuntimeWarning")
        result = subprocess.run(
            [sys.executable, "-c", code, str(script)],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--nproc-per-node", result.stdout)
        self.assertNotIn("found in sys.modules", result.stderr)


if __name__ == "__main__":
    unittest.main()
