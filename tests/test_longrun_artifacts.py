"""Fault injection for pinned recovery, durable publication and local retention."""

import gc
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import torch

from fvtr.io.artifacts import (
    Publisher,
    atomic_json,
    restore_checkpoint,
    save_checkpoint,
    select_checkpoint_pointer,
    stage_checked,
)
from fvtr.io.storage import Storage


def save(pub, step, **options):
    return save_checkpoint(
        pub,
        dict(
            step=step,
            contract_sha256="contract",
            model={"w": torch.tensor([step])},
            **options.pop("state", {}),
        ),
        step,
        **options,
    )


class LongrunArtifactsTests(unittest.TestCase):
    def test_close_timeout_bounds_stuck_periodic_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            pub = Publisher(Path(directory) / "run", [], Storage("local"))
            release = threading.Event()
            pub.thread = threading.Thread(target=release.wait, daemon=True)
            pub.thread.start()
            try:
                started = time.monotonic()
                with patch.object(pub, "publish") as final_publish:
                    with self.assertRaisesRegex(
                        TimeoutError, "periodic publication.*NOT confirmed"
                    ):
                        pub.close(timeout_seconds=0.05)
                    final_publish.assert_not_called()
                self.assertLess(time.monotonic() - started, 1)
                self.assertIn("NOT confirmed", pub.health()["close_error"])
            finally:
                release.set()
                pub.thread.join(1)

    def test_close_timeout_bounds_final_publish_and_propagates_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            pub = Publisher(Path(directory) / "run", [], Storage("local"))
            release, finished = threading.Event(), threading.Event()

            def stuck_final():
                try:
                    release.wait(5)
                finally:
                    finished.set()

            try:
                with patch.object(pub, "publish", side_effect=stuck_final):
                    with self.assertRaisesRegex(
                        TimeoutError, "final publication.*NOT confirmed"
                    ):
                        pub.close(timeout_seconds=0.05)
            finally:
                release.set()
                self.assertTrue(finished.wait(1))
            with patch.object(pub, "publish", side_effect=IOError("mirror failed")):
                with self.assertRaisesRegex(IOError, "mirror failed"):
                    pub.close(timeout_seconds=1)

    def test_close_uses_one_deadline_for_periodic_and_final_operations(self):
        class FinishedThread:
            def __init__(self):
                self.timeouts = []

            def join(self, timeout):
                self.timeouts.append(timeout)

            def is_alive(self):
                return False

            def start(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            pub = Publisher(Path(directory) / "run", [], Storage("local"))
            periodic, final = FinishedThread(), FinishedThread()
            pub.thread = periodic
            with (
                patch("fvtr.io.artifacts.time.monotonic", side_effect=[100, 106, 109]),
                patch(
                    "fvtr.io.artifacts.threading.Thread", return_value=final
                ) as create,
            ):
                pub.close(timeout_seconds=10)
            self.assertEqual(periodic.timeouts, [4])
            self.assertEqual(final.timeouts, [1])
            self.assertTrue(create.call_args.kwargs["daemon"])

    def test_failed_save_removes_partial_without_replacing_last_pointer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pub = Publisher(root / "run", [], Storage("local"))
            old = save(pub, 0)

            def fail_save(state, path):
                Path(path).write_bytes(b"incomplete checkpoint")
                raise OSError("no space left")

            with patch("torch.save", side_effect=fail_save):
                with self.assertRaisesRegex(OSError, "no space left"):
                    save(pub, 1)
            self.assertEqual(json.loads((pub.source / "latest.json").read_text()), old)
            self.assertFalse(list(pub.source.rglob("*.partial.*")))

    def test_retention_refuses_changed_owned_local_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pub = Publisher(
                root / "run",
                [str(root / "a"), str(root / "b")],
                Storage("local"),
                local_keep_last=1,
            )
            pointer = save(pub, 0)
            (pub.source / pointer["path"]).write_bytes(b"corruption after save")
            with self.assertRaises(IOError):
                pub.flush()
            self.assertFalse((root / "a/latest.json").exists())
            self.assertFalse((root / "b/latest.json").exists())
            self.assertTrue((pub.source / pointer["path"]).is_file())

    def test_retention_preserves_aliases_selection_recent_and_unowned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pub = Publisher(
                root / "run",
                [str(root / "a"), str(root / "b")],
                Storage("local"),
                local_keep_last=3,
            )
            old = pub.source / "checkpoints/old-main-run.pt"
            old.parent.mkdir()
            old.write_bytes(b"unmanaged old checkpoint")
            pointers = [save(pub, 0, best=True)]
            for step in range(1, 10):
                state = (
                    dict(selection_checkpoints={"best_pose": pointers[2]})
                    if step >= 3
                    else {}
                )
                pointers.append(save(pub, step, state=state, final=step == 9))
            atomic_json(pub.source / "best_pose.json", pointers[1])
            pub.flush()
            for step, pointer in enumerate(pointers):
                self.assertEqual(
                    (pub.source / pointer["path"]).exists(), step in {0, 1, 2, 7, 8, 9}
                )
                for destination in (root / "a", root / "b"):
                    self.assertTrue((destination / pointer["path"]).is_file())
            self.assertTrue(old.is_file())
            self.assertFalse(pub.health()["errors"])
            self.assertIsNotNone(pub.health()["last_success_unix"])
            self.assertTrue((pub.source / "publication_health.json").is_file())

    def test_corrupt_destination_blocks_pointer_and_pruning_but_attempts_mirror(self):
        class Corrupt(Storage):
            corrupt = True

            def copy(self, source, destination):
                super().copy(source, destination)
                if self.corrupt and "/a/checkpoints/" in destination.replace("\\", "/"):
                    Path(destination).write_bytes(b"corrupt")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            storage = Corrupt("local", retries=1)
            pub = Publisher(
                root / "run",
                [str(root / "a"), str(root / "b")],
                storage,
                local_keep_last=1,
            )
            pointers = [save(pub, step) for step in range(3)]
            with self.assertRaises(IOError):
                pub.flush()
            self.assertFalse((root / "a/latest.json").exists())
            self.assertTrue((root / "b/latest.json").is_file())
            self.assertEqual(len(list((pub.source / "checkpoints").glob("*.pt"))), 3)
            self.assertTrue(pub.health()["errors"])
            with patch(
                "fvtr.io.artifacts.time.time",
                return_value=pub.health()["failure_since_unix"] + 11,
            ):
                with self.assertRaisesRegex(IOError, "pending interval"):
                    pub.raise_if_unhealthy(max_pending_seconds=10)
            storage.corrupt = False
            pub.flush()
            self.assertEqual(len(list((pub.source / "checkpoints").glob("*.pt"))), 1)
            self.assertTrue((pub.source / pointers[-1]["path"]).exists())

    def test_failed_receipt_readback_prevents_deletion_and_restart_reverifies(self):
        class ReceiptFailure(Storage):
            fail = True

            def read_bytes(self, uri, **kwargs):
                if self.fail and uri.endswith("publication_status.json"):
                    return b"wrong receipt"
                return super().read_bytes(uri, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destinations = [str(root / "a"), str(root / "b")]
            storage = ReceiptFailure("local", retries=1)
            pub = Publisher(root / "run", destinations, storage, local_keep_last=1)
            pointers = [save(pub, step) for step in range(2)]
            with self.assertRaises(IOError):
                pub.publish()
            self.assertTrue((pub.source / pointers[0]["path"]).is_file())
            storage.fail = False
            resumed = Publisher(root / "run", destinations, storage, local_keep_last=1)
            with patch.object(storage, "checksum", wraps=storage.checksum) as checksum:
                resumed.flush()
            self.assertEqual(checksum.call_count, 4)
            self.assertFalse((pub.source / pointers[0]["path"]).exists())

    def test_cache_never_published_and_disabled_retention_keeps_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pub = Publisher(
                root / "run", [str(root / "a"), str(root / "b")], Storage("local")
            )
            cache = pub.source / ".checkpoint-cache/cache.pt"
            cache.parent.mkdir()
            cache.write_bytes(b"cache-only")
            for step in range(4):
                save(pub, step)
            pub.flush()
            self.assertEqual(len(list((pub.source / "checkpoints").glob("*.pt"))), 4)
            self.assertFalse((root / "a/.checkpoint-cache").exists())

    def test_pinned_resume_never_falls_back_to_a_different_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            storage = Storage("local", retries=1)
            roots = [str(root / "a"), str(root / "b")]
            pub = Publisher(root / "run", roots, storage)
            old = save(pub, 1)
            pub.flush()
            new = save(pub, 2)
            pub.flush()
            atomic_json(root / "b/latest.json", old)
            selected = select_checkpoint_pointer(storage, roots, "contract")
            self.assertEqual(selected, new)
            (root / "a" / new["path"]).write_bytes(b"broken")
            state, source = restore_checkpoint(
                storage, root / "resume", roots, "contract", pinned_pointer=selected
            )
            self.assertEqual(state["step"], 2)
            self.assertEqual(source, str(root / "b") + "/" + new["path"])
            del state
            gc.collect()
            (root / "b" / new["path"]).unlink()
            with self.assertRaisesRegex(IOError, "No valid artifact candidate"):
                restore_checkpoint(
                    storage, root / "resume", roots, "contract", pinned_pointer=selected
                )

    def test_prepared_cache_checks_hash_size_state_without_remote_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            storage = Storage("local", retries=1)
            pub = Publisher(root / "run", [], storage)
            pointer = save(pub, 3)
            cache = root / "cache.pt"
            stage_checked(
                storage, cache, [str(pub.source / pointer["path"])], pointer["sha256"]
            )
            with patch.object(
                storage, "copy", side_effect=AssertionError("network forbidden")
            ):
                state, _ = restore_checkpoint(
                    storage,
                    root / "resume",
                    ["obs://unused"],
                    "contract",
                    pinned_pointer=pointer,
                    prepared_path=cache,
                )
                self.assertEqual(state["step"], 3)
                del state
                gc.collect()
                with self.assertRaisesRegex(ValueError, "Checkpoint/pointer"):
                    restore_checkpoint(
                        storage,
                        root / "resume",
                        [],
                        "contract",
                        pinned_pointer=dict(pointer, step=4),
                        prepared_path=cache,
                    )
                gc.collect()
                cache.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Prepared checkpoint"):
                    restore_checkpoint(
                        storage,
                        root / "resume",
                        [],
                        "contract",
                        pinned_pointer=pointer,
                        prepared_path=cache,
                    )

    def test_copy_has_bounded_same_object_retry_and_final_failure(self):
        storage = Storage("local", retries=3)
        with (
            patch.object(
                storage, "_copy_once", side_effect=[OSError("transient"), None]
            ) as copy,
            patch("fvtr.io.storage.time.sleep") as sleep,
        ):
            storage.copy("same-source", "same-destination")
            self.assertEqual(copy.call_count, 2)
            self.assertTrue(
                all(
                    c.args == ("same-source", "same-destination")
                    for c in copy.call_args_list
                )
            )
            sleep.assert_called_once_with(0.25)
        with (
            patch.object(
                storage, "_copy_once", side_effect=OSError("still down")
            ) as copy,
            patch("fvtr.io.storage.time.sleep"),
        ):
            with self.assertRaisesRegex(OSError, "still down"):
                storage.copy("source", "destination")
            self.assertEqual(copy.call_count, 3)


if __name__ == "__main__":
    unittest.main()
