"""Real Gloo equivalence; expand via FVTR_TEST_SP_SIZES=1,2,4,8 pytest -s."""

import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from fvtr.parallel import (
    create_scene_parallel,
    gather_frames,
    scene_layout,
    shard_scene_batch,
)
from fvtr.parallel.validation import check_fixture, scene_fixture
from fvtr.sp_geometry import normalize_targets_sp


@pytest.mark.parametrize("size", [1, 2, 4, 8])
def test_world64_contiguous_node_local_layout(size):
    for rank in range(64):
        layout = scene_layout(size, rank, 64)
        assert layout.rank == rank % size
        assert layout.scene_rank == rank // size
        assert layout.scene_world == 64 // size
        assert layout.ranks == tuple(
            range(rank // size * size, (rank // size + 1) * size)
        )
        assert all(member // 8 == rank // 8 for member in layout.ranks)
        part = layout.frame_slice(16)
        assert part == slice(
            rank % size * (16 // size), (rank % size + 1) * (16 // size)
        )
    assert scene_layout(4, 7, 64).reference_rank == 4
    assert scene_layout(4, 11, 64).reference_rank == 8


@pytest.mark.parametrize(
    "args",
    [
        (3, 0, 64, 8),
        (8, 0, 4, 4),
        (4, 0, 63, 8),
        (4, 64, 64, 8),
        (4, 0, 64, 16),
        (2, 0, 6, 3),
    ],
)
def test_invalid_layout_fails_closed(args):
    with pytest.raises(ValueError):
        scene_layout(*args)


def test_creation_rejects_launcher_layout_mismatch(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    with pytest.raises(ValueError, match="LOCAL_WORLD_SIZE"):
        create_scene_parallel(1)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "1")
    with pytest.raises(ValueError, match="LOCAL_RANK"):
        create_scene_parallel(1)


def test_contiguous_cpu_shard_preserves_global_reference_and_ids():
    full = scene_fixture(9)
    layout = scene_layout(4, 7, 8)
    local = shard_scene_batch(full, layout)
    assert local["images"].shape[1] == 2
    assert local["local_frame_positions"] == [6, 7]
    assert local["frame_ids"] == full["frame_ids"][6:8]
    assert local["global_frame_ids"] == full["frame_ids"]
    assert local["reference_frame_ids"] == full["frame_ids"][0]
    assert local["scene_parallel"]["reference_rank"] == 4
    assert local["local_reference_index"] == -1
    assert torch.equal(local["reference_index"], torch.zeros(2, dtype=torch.int64))
    assert torch.equal(local["frame_indices"], full["frame_indices"][:, 6:8])
    assert torch.equal(local["content_rect"], full["content_rect"])
    for key in ("images", "depth", "valid", "camera_to_world", "intrinsics"):
        torch.testing.assert_close(local[key], full[key][:, 6:8], rtol=0, atol=0)
        assert (
            local[key].untyped_storage().nbytes()
            == local[key].numel() * local[key].element_size()
        )
    with pytest.raises(ValueError, match="already"):
        shard_scene_batch(local, layout)
    with pytest.raises(ValueError, match="evenly"):
        layout.frame_slice(15)
    full["reference_index"].fill_(1)
    with pytest.raises(ValueError, match="reference_index"):
        shard_scene_batch(full, layout)


def _worker(rank, world, size, init_url, output):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_url,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=180),
    )
    try:
        parallel = create_scene_parallel(size, local_world_size=min(world, 8))
        # Direct adjoint check distinguishes SUM-before-slice from slice-before-SUM.
        local = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3).requires_grad_()
        gathered = gather_frames(local, parallel)
        coefficients = (
            torch.arange(2 * size, dtype=torch.float32)[None, :, None]
            + 100 * parallel.rank
        )
        (gathered * coefficients).sum().backward()
        offset = parallel.rank * 2
        expected = torch.arange(
            offset, offset + 2, dtype=torch.float32
        ) * size + 100 * sum(range(size))
        torch.testing.assert_close(
            local.grad, expected[None, :, None].expand_as(local), rtol=0, atol=0
        )
        result = check_fixture(parallel, SimpleNamespace(device=torch.device("cpu")))
        # Fewer than 100 valid pixels is checked globally, never locally.
        invalid = shard_scene_batch(scene_fixture(parallel.scene_rank), parallel)
        invalid["valid"].zero_()
        with pytest.raises(ValueError, match="Less than 100"):
            normalize_targets_sp(invalid, parallel)
        Path(output, f"rank{rank}.json").write_text(
            json.dumps(result), encoding="utf-8"
        )
    finally:
        dist.destroy_process_group()


_SIZES = [int(x) for x in os.environ.get("FVTR_TEST_SP_SIZES", "1,2").split(",")]


@pytest.mark.parametrize("size", _SIZES)
def test_gloo_outputs_all_losses_gradients_adam_and_resume(size, tmp_path):
    # SP4's two groups prove global rank4 (not rank0) owns its scene reference.
    world = min(size * 2, 8)
    init_url = (tmp_path / "rendezvous").resolve().as_uri()
    mp.spawn(
        _worker, args=(world, size, init_url, str(tmp_path)), nprocs=world, join=True
    )
    reports = [
        json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(world)
    ]
    differences = {}
    for row in reports:
        assert row["checkpoint_restore_exact"] and row["status"] == "passed"
        for name, value in row["max_abs_differences"].items():
            category = name.split("/")[0]
            differences[category] = max(differences.get(category, 0), value)
    if size == 4:
        assert reports[4]["reference_rank"] == 4
    print(
        json.dumps(
            {"sp_size": size, "world": world, "max_abs_differences": differences},
            sort_keys=True,
        )
    )
