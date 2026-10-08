"""Cold selection recovery keeps collectives live and reuses verified node cache."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fvtr.io.selection import restore_selections
from fvtr.io.storage import Storage
from fvtr.training.longrun import run_cpu_task, stage_node_checkpoint


class CollectivePair:
    """Two cooperative CPU ranks; barrier order mismatches fail instead of hanging."""

    def __init__(self):
        self.barrier = threading.Barrier(2, timeout=3)
        self.slots = [None, None]
        self.calls = [0, 0]
        self.statuses = []

    def runtime(self, rank):
        def all_objects(value):
            self.slots[rank] = value
            self.calls[rank] += 1
            self.barrier.wait()
            result = list(self.slots)
            if rank == 0 and isinstance(value, dict):
                self.statuses.extend(result)
            self.barrier.wait()
            return result

        def reduce(value, maximum=False):
            values = all_objects(value)
            result = max(values) if maximum else sum(values)
            return SimpleNamespace(item=lambda: result)

        return SimpleNamespace(
            rank=rank, local_rank=rank, all_objects=all_objects, reduce=reduce
        )

    def run(self, function):
        def captured(rank):
            try:
                return function(self.runtime(rank))
            except Exception as exc:
                return exc

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(captured, rank) for rank in range(2)]
            return [future.result(timeout=5) for future in futures]


def pointer(payload, step=7):
    return dict(
        path=f"checkpoints/step_{step:08d}_test.pt",
        step=step,
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
        contract_sha256="fixed-contract",
    )


def selected_state(latest):
    return dict(
        step=latest["step"],
        contract_sha256=latest["contract_sha256"],
        selection_checkpoints=dict(
            best_depth={"current_checkpoint": True}, best_pose=None
        ),
    )


class SelectionStagingTests(unittest.TestCase):
    def test_background_io_keeps_both_ranks_polling_and_result_local(self):
        pair = CollectivePair()
        action_threads, results = [], []

        def operation(runtime):
            caller = threading.get_ident()

            def action():
                action_threads.append(threading.get_ident())
                self.assertNotEqual(threading.get_ident(), caller)
                time.sleep(0.08)
                return {"selection": "large result is not gathered"}

            return run_cpu_task(
                runtime,
                action,
                active=runtime.rank == 0,
                label="Selection recovery",
                timeout_seconds=2,
                poll_seconds=0.005,
            )

        results = pair.run(operation)
        self.assertEqual(results, [{"selection": "large result is not gathered"}, None])
        self.assertEqual(len(action_threads), 1)
        self.assertGreater(pair.calls[0], 2)
        self.assertEqual(pair.calls[0], pair.calls[1])
        self.assertTrue(
            all(set(status) == {"done", "error"} for status in pair.statuses)
        )

    def test_action_failure_is_seen_by_every_rank(self):
        pair = CollectivePair()

        def action():
            raise OSError("injected selected checkpoint read failure")

        results = pair.run(
            lambda runtime: run_cpu_task(
                runtime,
                action,
                active=runtime.rank == 0,
                label="Selection recovery",
                timeout_seconds=2,
                poll_seconds=0.005,
            )
        )
        for result in results:
            self.assertIsInstance(result, IOError)
            self.assertIn("rank=0", str(result))
            self.assertIn("injected selected checkpoint read failure", str(result))

    def test_shortest_rank_timeout_reaches_every_rank(self):
        pair = CollectivePair()
        release, finished = threading.Event(), threading.Event()

        def action():
            try:
                release.wait(5)
            finally:
                finished.set()

        try:
            results = pair.run(
                lambda runtime: run_cpu_task(
                    runtime,
                    action,
                    active=runtime.rank == 0,
                    label="Selection recovery",
                    timeout_seconds=2 if runtime.rank == 0 else 0.05,
                    poll_seconds=0.005,
                )
            )
            self.assertTrue(all(isinstance(result, TimeoutError) for result in results))
        finally:
            release.set()
            self.assertTrue(finished.wait(1))

    def test_node_staging_copies_once_and_reuses_same_sha_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"verified full checkpoint"
            latest = pointer(payload)
            remote = root / "remote" / latest["path"]
            remote.parent.mkdir(parents=True)
            remote.write_bytes(payload)
            cache = root / ".checkpoint-cache" / (latest["sha256"] + ".pt")
            cache.parent.mkdir()
            old = cache.parent / ("f" * 64 + ".pt")
            old.write_bytes(b"old cache")
            unrelated = cache.parent / "unmanaged.pt"
            unrelated.write_bytes(b"keep")
            storage = Storage("local", retries=1)
            with patch.object(storage, "copy", wraps=storage.copy) as copy:
                for _ in range(2):
                    results = CollectivePair().run(
                        lambda runtime: stage_node_checkpoint(
                            runtime,
                            storage,
                            cache,
                            latest,
                            [str(root / "remote")],
                            timeout_seconds=2,
                            poll_seconds=0.005,
                        )
                    )
                    self.assertEqual(results, [None, None])
                self.assertEqual(copy.call_count, 1)
            self.assertEqual(cache.read_bytes(), payload)
            self.assertFalse(old.exists())
            self.assertTrue(unrelated.exists())

    def test_prepared_latest_recovers_alias_without_remote_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"latest checkpoint"
            latest = pointer(payload)
            cache = root / "shared.pt"
            cache.write_bytes(payload)
            storage = Storage("local", retries=1)
            with patch.object(storage, "copy", wraps=storage.copy) as copy:
                result = restore_selections(
                    storage,
                    root / "out",
                    ["obs://unused"],
                    selected_state(latest),
                    latest,
                    prepared_latest=cache,
                )
            self.assertEqual(result, dict(best_depth=latest, best_pose=None))
            self.assertEqual(copy.call_count, 1)
            self.assertEqual(copy.call_args.args[0], str(cache))
            self.assertEqual((root / "out" / latest["path"]).read_bytes(), payload)
            self.assertEqual(json.loads((root / "out/best.json").read_text()), latest)

    def test_corrupt_prepared_latest_falls_back_only_to_matching_sha(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"right checkpoint"
            latest = pointer(payload)
            cache = root / "shared.pt"
            cache.write_bytes(b"corrupt cached checkpoint")
            remote = root / "remote" / latest["path"]
            remote.parent.mkdir(parents=True)
            remote.write_bytes(payload)
            restore_selections(
                Storage("local", retries=1),
                root / "out",
                [str(root / "remote")],
                selected_state(latest),
                latest,
                prepared_latest=cache,
            )
            self.assertEqual((root / "out" / latest["path"]).read_bytes(), payload)
            remote.write_bytes(b"also corrupt")
            with self.assertRaisesRegex(IOError, "No valid artifact candidate"):
                restore_selections(
                    Storage("local", retries=1),
                    root / "bad",
                    [str(root / "remote")],
                    selected_state(latest),
                    latest,
                    prepared_latest=cache,
                )
            self.assertFalse((root / "bad/best.json").exists())

    def test_legacy_resume_candidate_still_works_without_new_option(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"legacy cached checkpoint"
            latest = pointer(payload)
            cache = root / "resume/resume.pt"
            cache.parent.mkdir()
            cache.write_bytes(payload)
            restore_selections(
                Storage("local", retries=1), root, [], selected_state(latest), latest
            )
            self.assertEqual((root / latest["path"]).read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
