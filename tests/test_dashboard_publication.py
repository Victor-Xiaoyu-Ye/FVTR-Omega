"""Atomic dashboard replacement tolerates only brief Windows sharing conflicts."""

import errno
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from fvtr.training.observability import dashboard


def windows_permission_error(code):
    error = PermissionError(errno.EACCES, "injected Windows sharing/access conflict")
    error.winerror = code
    return error


class DashboardPublicationTests(unittest.TestCase):
    def test_transient_windows_conflicts_preserve_old_page_until_atomic_success(self):
        original_replace = Path.replace
        for code in (5, 32):
            with (
                self.subTest(winerror=code),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                target = root / "dashboard.html"
                target.write_text("previous complete dashboard", encoding="utf-8")
                attempts = []

                def replace(source, destination):
                    attempts.append((source, destination))
                    self.assertEqual(
                        target.read_text(encoding="utf-8"),
                        "previous complete dashboard",
                    )
                    self.assertTrue(
                        source.read_text(encoding="utf-8").startswith("<!doctype html>")
                    )
                    if len(attempts) <= 2:
                        raise windows_permission_error(code)
                    return original_replace(source, destination)

                with (
                    patch.object(Path, "replace", autospec=True, side_effect=replace),
                    patch("fvtr.training.observability.time.sleep") as sleep,
                ):
                    dashboard(root)
                self.assertEqual(len(attempts), 3)
                self.assertEqual(sleep.call_args_list, [call(0.1), call(0.2)])
                self.assertTrue(
                    target.read_text(encoding="utf-8").startswith("<!doctype html>")
                )
                self.assertFalse((root / "dashboard.html.partial").exists())

    def test_persistent_windows_failure_stays_bounded_and_is_not_swallowed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "dashboard.html"
            target.write_text("previous complete dashboard", encoding="utf-8")
            error = windows_permission_error(5)
            with (
                patch.object(Path, "replace", side_effect=error) as replace,
                patch("fvtr.training.observability.time.sleep") as sleep,
            ):
                with self.assertRaises(PermissionError) as caught:
                    dashboard(root)
            self.assertIs(caught.exception, error)
            self.assertEqual(replace.call_count, 5)
            self.assertEqual(
                sleep.call_args_list, [call(0.1), call(0.2), call(0.4), call(0.8)]
            )
            self.assertEqual(
                target.read_text(encoding="utf-8"), "previous complete dashboard"
            )
            self.assertTrue((root / "dashboard.html.partial").is_file())

    def test_non_windows_permission_errors_are_not_retried(self):
        for error in (
            PermissionError(errno.EACCES, "ordinary permission denied"),
            windows_permission_error(19),
        ):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory:
                with (
                    patch.object(Path, "replace", side_effect=error) as replace,
                    patch("fvtr.training.observability.time.sleep") as sleep,
                ):
                    with self.assertRaises(PermissionError) as caught:
                        dashboard(directory)
                self.assertIs(caught.exception, error)
                replace.assert_called_once()
                sleep.assert_not_called()

    def test_other_filesystem_errors_are_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            error = OSError(errno.ENOSPC, "out of disk space")
            with (
                patch.object(Path, "replace", side_effect=error) as replace,
                patch("fvtr.training.observability.time.sleep") as sleep,
            ):
                with self.assertRaises(OSError) as caught:
                    dashboard(directory)
            self.assertIs(caught.exception, error)
            replace.assert_called_once()
            sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
