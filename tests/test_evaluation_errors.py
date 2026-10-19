"""Opt-in evaluation error collectives preserve uneven-window sum/count results."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from fvtr.io.artifacts import atomic_json
from fvtr.training.evaluation import METRICS, evaluate, evaluation_rounds


class ThreadCollectives:
    """Require the same collective order on every rank, with bounded waits."""

    def __init__(self, world):
        self.world = world
        self.barrier = threading.Barrier(world, timeout=5)
        self.calls = [[] for _ in range(world)]
        self.slots = [None] * world

    def exchange(self, rank, kind, value):
        self.calls[rank].append(kind)
        self.slots[rank] = (kind, value)
        self.barrier.wait()
        kinds = {slot[0] for slot in self.slots}
        if kinds != {kind}:
            self.barrier.abort()
            raise AssertionError(f"Collective order differs: {kinds}")
        values = [slot[1] for slot in self.slots]
        self.barrier.wait()
        return values


class ThreadRuntime:
    def __init__(self, rank, collectives):
        self.rank, self.world = rank, collectives.world
        self.device = torch.device("cpu")
        self.collectives = collectives
        self.restored = False

    def rng_state(self):
        return {"rank": self.rank}

    def restore_rng(self, state):
        if state != {"rank": self.rank}:
            raise AssertionError("Wrong rank RNG restored")
        self.restored = True

    def all_objects(self, value):
        return self.collectives.exchange(self.rank, "objects", value)

    def reduce(self, value, average=False, maximum=False):
        kind = "maximum" if maximum else "sum"
        values = self.collectives.exchange(self.rank, kind, value)
        result = max(values) if maximum else sum(values)
        return result / len(values) if average else result

    def sync(self):
        self.collectives.exchange(self.rank, "sync", None)


class FixedData:
    window_fingerprint = "test-fixed-window-identity"
    views = 2

    def __init__(self, total, bad_index=None):
        self.windows = [{"scene_id": f"scene-{i}"} for i in range(total)]
        self.bad_index = bad_index
        self.accesses = []

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        self.accesses.append(index)
        if index == self.bad_index:
            raise OSError("injected fixed-window read failure")
        return {
            "images": torch.tensor([float(index)]),
            "scene_id": f"scene-{index}",
            "frame_ids": [f"frame-{index}-a", f"frame-{index}-b"],
        }


class TinyModel(torch.nn.Module):
    def __init__(self, bad_index=None):
        super().__init__()
        self.bad_index = bad_index

    def forward(self, images):
        if int(images.item()) == self.bad_index:
            raise ValueError("injected model failure")
        return images


def simple_loss(prediction, batch, weights, pose_metrics=False):
    # Unequal shard means must not accidentally equal the true global mean.
    value = (prediction.reshape(()) + 1).square()
    metrics = {name: value * (i + 1) for i, name in enumerate(METRICS)}
    return value, metrics, {}


class EvaluationErrorsTest(unittest.TestCase):
    def run_threads(self, total, world, *, synchronized, failure=None, groups=None):
        collective = ThreadCollectives(world)
        results, errors = [None] * world, [None] * world
        datasets = [
            FixedData(total, bad_index=3 if failure == "data" else None)
            for _ in range(world)
        ]
        models = [TinyModel(3 if failure == "model" else None) for _ in range(world)]
        runtimes = [ThreadRuntime(rank, collective) for rank in range(world)]
        config = {"train": {"bf16": False, "loss_weights": {"point": 0}}}
        if synchronized:
            config["evaluation"] = {"synchronized_errors": True}
        previews = []
        thread_rank = threading.local()
        original_zeros = torch.zeros

        def group_loader(evaluation_config, dataset):
            if failure == "groups" and dataset is datasets[1]:
                raise FileNotFoundError("injected group-file failure")
            return groups or {}, None

        def allocate(*args, **kwargs):
            if failure == "allocation" and thread_rank.rank == 1:
                raise RuntimeError("injected device allocation failure")
            return original_zeros(*args, **kwargs)

        def write_report(path, payload):
            if failure == "report" and payload["rank"] == 1:
                raise OSError("injected window-report write failure")
            atomic_json(path, payload)

        def loss(*args, **kwargs):
            output = simple_loss(*args, **kwargs)
            if failure == "nonfinite" and int(args[0].item()) == 3:
                output[1]["loss"] = torch.tensor(float("nan"))
            return output

        with tempfile.TemporaryDirectory(prefix="fvtr-evaluation-test-") as directory:
            root = Path(directory)

            def worker(rank):
                thread_rank.rank = rank
                publisher = SimpleNamespace(
                    source=root / str(rank), lock=threading.Lock()
                )
                try:
                    results[rank] = evaluate(
                        models[rank],
                        datasets[rank],
                        config,
                        runtimes[rank],
                        publisher,
                        7,
                        lambda value, device: value,
                    )
                except Exception as exc:  # noqa: BLE001 - collect every rank's failure.
                    errors[rank] = exc

            with (
                patch("fvtr.training.evaluation.reconstruction_loss", side_effect=loss),
                patch(
                    "fvtr.training.evaluation.load_groups",
                    side_effect=group_loader,
                ),
                patch("fvtr.training.evaluation.torch.zeros", side_effect=allocate),
                patch("fvtr.training.evaluation.atomic_json", side_effect=write_report),
                patch(
                    "fvtr.training.evaluation.preview",
                    side_effect=lambda *a, **k: previews.append(a[2]["scene_id"][0]),
                ),
            ):
                threads = [
                    threading.Thread(target=worker, args=(rank,), daemon=True)
                    for rank in range(world)
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(8)
                alive = [thread.is_alive() for thread in threads]
                if any(alive):
                    collective.barrier.abort()
                    for thread in threads:
                        thread.join(1)
                self.assertFalse(
                    any(alive), "Evaluation stalled on uneven/failing rank"
                )
            saved = []
            for rank in range(world):
                path = root / str(rank) / "evaluations/step_00000007.json"
                saved.append(json.loads(path.read_text()) if path.exists() else None)
        self.assertTrue(all(runtime.restored for runtime in runtimes))
        self.assertTrue(all(model.training for model in models))
        return SimpleNamespace(
            results=results,
            errors=errors,
            calls=collective.calls,
            datasets=datasets,
            saved=saved,
            previews=previews,
        )

    def test_padded_rounds_cover_exact_windows_including_empty_ranks(self):
        for total, world in ((8, 3), (2, 5), (0, 4)):
            with self.subTest(total=total, world=world):
                data = FixedData(total)
                rounds = [
                    list(
                        evaluation_rounds(
                            data,
                            SimpleNamespace(rank=rank, world=world),
                            synchronized_errors=True,
                        )
                    )
                    for rank in range(world)
                ]
                self.assertEqual(
                    {len(row) for row in rounds}, {(total + world - 1) // world}
                )
                self.assertEqual(
                    sorted(i for row in rounds for i in row if i is not None),
                    list(range(total)),
                )
                original = [
                    list(
                        evaluation_rounds(data, SimpleNamespace(rank=rank, world=world))
                    )
                    for rank in range(world)
                ]
                self.assertEqual(
                    original, [[i for i in row if i is not None] for row in rounds]
                )

    def test_nonfixed_legacy_round_count_is_unchanged(self):
        data = SimpleNamespace(windows=None)
        for rank in range(3):
            runtime = SimpleNamespace(rank=rank, world=3)
            self.assertEqual(
                list(evaluation_rounds(data, runtime, 2, True)), [rank, rank + 3]
            )
            self.assertEqual(
                list(evaluation_rounds(data, runtime, 2, False)), [rank, rank + 3]
            )

    def test_uneven_results_equal_default_sum_count_with_exact_saved_coverage(self):
        groups = {
            "even": {"scene-0", "scene-2", "scene-4"},
            "odd": {"scene-1", "scene-3"},
        }
        regular = self.run_threads(5, 3, synchronized=False, groups=groups)
        synced = self.run_threads(5, 3, synchronized=True, groups=groups)
        self.assertEqual(regular.errors, [None] * 3)
        self.assertEqual(synced.errors, [None] * 3)
        for old, new in zip(regular.results, synced.results):
            old.pop("eval_seconds")
            new.pop("eval_seconds")
            self.assertEqual(new, old)
            self.assertEqual(new["eval_samples"], 5)
            self.assertEqual(new["loss"], 11)
            self.assertEqual(new["even_eval_samples"], 3)
            self.assertEqual(new["odd_eval_samples"], 2)
            self.assertAlmostEqual(new["even_loss"], 35 / 3, places=5)
            self.assertEqual(new["odd_loss"], 10)
        self.assertEqual(
            synced.calls,
            [["objects", "objects", "objects", "sum", "objects", "sync", "maximum"]]
            * 3,
        )
        self.assertEqual(regular.calls, [["sum", "sync", "maximum"]] * 3)
        for run in (regular, synced):
            samples = [sample for record in run.saved for sample in record["samples"]]
            self.assertEqual(
                sorted(sample["sample_index"] for sample in samples), list(range(5))
            )
            self.assertTrue(
                all(
                    record["window_sha256"] == FixedData.window_fingerprint
                    for record in run.saved
                )
            )

    def test_world_exceeds_windows_empty_ranks_participate_without_fake_samples(self):
        run = self.run_threads(2, 5, synchronized=True)
        self.assertEqual(run.errors, [None] * 5)
        self.assertEqual(
            run.calls, [["objects", "objects", "sum", "objects", "sync", "maximum"]] * 5
        )
        self.assertEqual(
            [data.accesses for data in run.datasets], [[0], [1], [], [], []]
        )
        self.assertEqual(
            [len(record["samples"]) for record in run.saved], [1, 1, 0, 0, 0]
        )
        self.assertEqual(sorted(run.previews), ["scene-0", "scene-1"])
        for result in run.results:
            self.assertEqual(result["eval_samples"], 2)
            self.assertEqual(result["loss"], 2.5)

    def test_data_model_and_nonfinite_failures_reach_all_ranks_before_sum(self):
        for failure in ("data", "model", "nonfinite"):
            with self.subTest(failure=failure):
                run = self.run_threads(8, 3, synchronized=True, failure=failure)
                self.assertEqual(run.calls, [["objects", "objects", "objects"]] * 3)
                self.assertEqual(run.saved, [None] * 3)
                for error in run.errors:
                    self.assertIsInstance(error, RuntimeError)
                    self.assertIn("Fixed-window evaluation failed", str(error))
                    self.assertIn("rank=0, window=3", str(error))
                self.assertEqual(len({str(error) for error in run.errors}), 1)

    def test_group_file_and_allocation_failures_reach_all_ranks_before_windows(self):
        for failure in ("groups", "allocation"):
            with self.subTest(failure=failure):
                run = self.run_threads(5, 3, synchronized=True, failure=failure)
                self.assertEqual(run.calls, [["objects"]] * 3)
                self.assertEqual([data.accesses for data in run.datasets], [[], [], []])
                self.assertEqual(run.saved, [None] * 3)
                for error in run.errors:
                    self.assertIsInstance(error, RuntimeError)
                    self.assertIn("evaluation setup failed", str(error))
                    self.assertIn("rank=1", str(error))
                self.assertEqual(len({str(error) for error in run.errors}), 1)

    def test_window_report_write_failure_reaches_all_ranks_before_sync(self):
        run = self.run_threads(5, 3, synchronized=True, failure="report")
        self.assertEqual(
            run.calls, [["objects", "objects", "objects", "sum", "objects"]] * 3
        )
        self.assertIsNone(run.saved[1])
        self.assertTrue(all(run.saved[rank] is not None for rank in (0, 2)))
        for error in run.errors:
            self.assertIsInstance(error, RuntimeError)
            self.assertIn("report publication failed", str(error))
            self.assertIn("rank=1", str(error))
            self.assertIn("window-report write failure", str(error))
        self.assertEqual(len({str(error) for error in run.errors}), 1)

    def test_default_single_rank_still_raises_original_exception(self):
        run = self.run_threads(8, 1, synchronized=False, failure="data")
        self.assertIsInstance(run.errors[0], IOError)
        self.assertNotIsInstance(run.errors[0], RuntimeError)
        self.assertEqual(run.calls, [[]])


if __name__ == "__main__":
    unittest.main()
