"""Check per-device token accounting with actual cross-rank reductions."""

import json
import os
from pathlib import Path
import socket
import tempfile
import unittest

import torch
import torch.multiprocessing as mp

from fvtr.io.artifacts import atomic_json
from fvtr.training.observability import (
    encoder_patch_tokens_per_view,
    training_throughput,
)
from fvtr.training.runtime import Runtime


def throughput_worker(rank, world, port, root):
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    torch.set_num_threads(1)
    rt = Runtime("cpu")
    try:
        seconds = float(rt.reduce(rank + 1, maximum=True))
        results = {"seconds": seconds}
        # Equal batches must never acquire an extra world-size multiplier.
        # Unequal batches exercise rank averaging instead of rank-0-only counts.
        for name, batches in (("equal", 1), ("unequal", rank + 1)):
            results[name] = training_throughput(
                rt,
                local_patch_tokens=56 * batches,
                local_images=2 * batches,
                seconds=seconds,
            )
        atomic_json(Path(root) / f"rank{rank}.json", results)
    finally:
        rt.close()


class ThroughputTest(unittest.TestCase):
    def test_pooling_counts_native_encoder_tokens_and_preserves_old_models(self):
        # Both DINO controls compute 448 encoder patches; only one pools to 28.
        for backend_tokens in (448, 28):
            prediction = dict(
                patch_tokens_per_view=backend_tokens,
                native_encoder_patch_tokens_per_view=448,
            )
            self.assertEqual(encoder_patch_tokens_per_view(prediction), 448)
        self.assertEqual(
            encoder_patch_tokens_per_view({"patch_tokens_per_view": 28}), 28
        )

    def test_three_ranks_use_mean_token_count_and_slowest_rank_time(self):
        with tempfile.TemporaryDirectory() as temp:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            mp.spawn(throughput_worker, args=(3, port, temp), nprocs=3, join=True)
            for rank in range(3):
                results = json.loads((Path(temp) / f"rank{rank}.json").read_text())
                self.assertEqual(results["seconds"], 3)
                for name, mean_tokens, global_images in (
                    ("equal", 56, 6),
                    ("unequal", 112, 12),
                ):
                    row = results[name]
                    self.assertAlmostEqual(row["DI_throughput"], mean_tokens / 3)
                    self.assertEqual(row["patch_tokens_per_step_per_rank"], mean_tokens)
                    self.assertEqual(row["global_images_per_second"], global_images / 3)
                    self.assertEqual(row["DI_throughput_unit"], "tokens/s/cpu")


if __name__ == "__main__":
    unittest.main()
