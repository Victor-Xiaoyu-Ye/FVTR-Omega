"""Run the device gate's control flow with a tiny CPU model on two real ranks."""

import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

import torch
import torch.multiprocessing as mp
import pytest
from test_capacity_preflight import TinySPModel

from fvtr.training.runtime import Runtime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


class GateModel(TinySPModel):
    def __init__(self):
        super().__init__()
        self.adapter = torch.nn.Identity()

    def forward(self, images, quality_auxiliary=False):
        prediction = super().forward(self.adapter(images))
        prediction["quality_coarse_depth"] = prediction["depth"]
        return prediction


class GateData:
    fingerprint = "gate-manifest"
    window_fingerprint = "gate-window"

    def __len__(self):
        return 1

    def __getitem__(self, index):
        return dict(
            images=torch.zeros(4, 3, 256, 448),
            depth=torch.ones(4, 256, 448) * 2,
            valid=torch.ones(4, 256, 448, dtype=torch.bool),
            intrinsics=torch.tensor(
                [[200.0, 0, 224.0], [0, 200.0, 128.0], [0, 0, 1.0]]
            ).repeat(4, 1, 1),
            camera_to_world=torch.eye(4).repeat(4, 1, 1),
            scene_id="test",
            frame_ids=["a", "b", "c", "d"],
            reference_index=0,
        )


def _worker(rank, directory, port, corrupt):
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_WORLD_SIZE="2",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        USE_LIBUV="0",
    )
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location(
        "sp_gate_entry", ROOT / "scripts/check_scene_parallel.py"
    )
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    runtime = Runtime("cpu")
    config = dict(
        model={},
        initialization={"full_model_receipt": "test-only"},
        train=dict(
            seed=42,
            learning_rate=0.001,
            weight_decay=0.01,
            gradient_clip=1.0,
            loss_weights=dict(depth=1.0, camera=1.0, gradient=0.1),
        ),
    )
    trusted = dict(data={"views": 4}, evaluation={"windows": "unused"})
    compare = entry.compare_gradients
    compared_steps = []

    def check_gradients(model, expected, *, same_state=True):
        compared_steps.append(same_state)
        target = {"step1": 1, "trajectory": 2, "common_state": 3}.get(corrupt)
        if len(compared_steps) == target and rank == 0:
            # Corrupt only one rank AFTER world reduction. Every peer must still
            # record both finite updates and reject collectively, without a hang.
            model.value.grad.mul_(2)
        return compare(model, expected, same_state=same_state)

    try:
        with (
            patch.object(entry, "create_dataset", return_value=GateData()),
            patch.object(entry, "build_model", side_effect=lambda _: GateModel()),
            patch.object(entry, "full_model_metadata", return_value=({}, {})),
            patch.object(entry, "validate_full_model_source"),
            patch.object(entry, "compare_gradients", side_effect=check_gradients),
            patch.object(
                entry,
                "initialize_full_model",
                return_value={"verified_source": {"sha256": "test-parent"}},
            ),
        ):
            try:
                result = entry.trusted_four(
                    config,
                    trusted,
                    runtime,
                    Path(directory),
                    Path(directory) / "reports",
                )
            except RuntimeError as exc:
                if not corrupt:
                    raise
                result = dict(passed=False, error=str(exc))
        result["compared_steps"] = compared_steps
        (Path(directory) / f"rank{rank}.json").write_text(json.dumps(result))
    finally:
        runtime.close()


@pytest.mark.parametrize("corrupt", [None, "step1", "trajectory", "common_state"])
def test_trusted_gate_two_updates_gradient_adam_and_restoration(tmp_path, corrupt):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    context = mp.spawn(
        _worker, args=(str(tmp_path), port, corrupt), nprocs=2, join=False
    )
    deadline = time.monotonic() + 90
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                raise TimeoutError("Trusted SP gate did not finish")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=3)
            if process.is_alive():
                process.kill()
                process.join(timeout=3)
    for rank in range(2):
        result = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert result["compared_steps"] == [True, False, True]
        common = json.loads(
            (
                tmp_path
                / "reports"
                / f"common_state_comparison_step2_rank_{rank:05d}.json"
            ).read_text()
        )
        assert common["state_relation"] == "common_state"
        restores = json.loads(
            (
                tmp_path / "reports" / f"common_state_restore_rank_{rank:05d}.json"
            ).read_text()
        )
        assert all(row["passed"] and row["exact"] for row in restores.values())
        if corrupt:
            assert (
                not result["passed"]
                and "SP2 common-state and trajectory checks:" in result["error"]
                and ("step1:" if corrupt == "step1" else "step2:") in result["error"]
            )
            if corrupt == "trajectory":
                # Restoring SP1 must isolate step2 from the deliberately damaged
                # trajectory, while the overall two-arm gate still rejects it.
                assert common["passed"]
            elif corrupt == "common_state" and rank == 0:
                assert not common["passed"]
            assert (
                tmp_path / "reports" / f"state_step1_rank_{rank:05d}.json"
            ).is_file()
            assert (
                tmp_path / "reports" / f"comparison_step2_rank_{rank:05d}.json"
            ).exists()
            assert (tmp_path / "reports" / f"state_step2_rank_{rank:05d}.json").exists()
            assert (
                tmp_path / "sp2-resume.pt"
            ).exists()  # Disposable, not a training ckpt.
            continue
        assert result["passed"] and result["updates"] == 2
        assert common["passed"]
        assert entry_receipt_complete(result)
        assert result["checks"][-1] == "exact_save_restore_then_next_update"
        for step in (1, 2):
            comparison = json.loads(
                (
                    tmp_path / "reports" / f"comparison_step{step}_rank_{rank:05d}.json"
                ).read_text()
            )
            assert comparison["passed"] and comparison["gradients_checked"]
            assert comparison["gradients_completed"]
            assert comparison["gradients"]["summary"]["tensors_failed"] == 0
            assert comparison["forward"]["boundaries"]["adapter"]["passed"]
            state = json.loads(
                (
                    tmp_path / "reports" / f"state_step{step}_rank_{rank:05d}.json"
                ).read_text()
            )
            assert state["passed"] and state["comparisons"]


def entry_receipt_complete(receipt):
    from sp_gate_policy import complete_comparison_receipt

    return complete_comparison_receipt(receipt)
