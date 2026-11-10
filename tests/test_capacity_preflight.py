"""Capacity lifecycle, actual recomputation gradients, and cheap failure ordering."""

import copy
import contextlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import test_measurement_launcher as launcher_fixture
import torch
from test_training_resume import TinyModel
from torch import nn

from fvtr.io.storage import Storage
from fvtr.models.encoders.fastvithd import FastViTHDEncoder
from fvtr.training.capacity import probe
from fvtr.training.memory import check_memory
from fvtr.training.trainer import train

ROOT = Path(__file__).resolve().parents[1]


class TinySPModel(TinyModel):
    scene_parallel_size = 2

    def __init__(self):
        super().__init__()
        self.dropout.p = 0
        self.scene_parallel = None

    def set_scene_parallel(self, context):
        self.scene_parallel = context

    @contextlib.contextmanager
    def scene_parallel_disabled(self):
        previous = self.scene_parallel
        self.scene_parallel = None
        try:
            yield
        finally:
            self.scene_parallel = previous


def _capacity_worker(rank, cfg, directory, port):
    import os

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
    with (
        patch(
            "fvtr.training.capacity.build_model",
            return_value=TinySPModel()
            if cfg["model"].get("scene_parallel_size") == 2
            else TinyModel(),
        ),
        patch("fvtr.training.capacity.full_model_metadata", return_value=({}, {})),
        patch("fvtr.training.capacity.validate_full_model_source"),
        patch("fvtr.training.capacity.initialize_full_model"),
    ):
        probe(cfg, directory)


@pytest.mark.parametrize("sp", [1, 2])
def test_two_rank_gloo_capacity_lifecycle(tmp_path, sp):
    import socket
    import time

    import torch.multiprocessing as mp

    cfg = capacity_config(tmp_path)
    cfg["model"]["scene_parallel_size"] = sp
    cfg["evaluation"]["execution"] = "replicated_sp1"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    context = mp.spawn(
        _capacity_worker,
        args=(cfg, str(tmp_path / "probe"), port),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + 60
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                raise TimeoutError("Two-rank capacity probe did not finish")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
    for rank in range(2):
        report = json.loads((tmp_path / f"probe/rank{rank}/result.json").read_text())
        assert report["status"] == "passed" and report["updates"] == 3
        assert report["identity"]["world"] == 2


def encoder_fixture():
    encoder = FastViTHDEncoder.__new__(FastViTHDEncoder)
    nn.Module.__init__(encoder)
    encoder.channels = 4
    body = nn.Module()
    body.forward_embeddings = nn.Sequential(nn.Conv2d(3, 4, 3, 2, 1), nn.Dropout(0.1))
    body.network = nn.ModuleList(
        [
            nn.Sequential(
                nn.AvgPool2d(2) if i in (0, 2, 5, 8, 10) else nn.Identity(),
                nn.Conv2d(4, 4, 1),
                nn.BatchNorm2d(4),
                nn.SiLU(),
                nn.Dropout(0.1),
            )
            for i in range(11)
        ]
    )
    encoder.body = body
    encoder.train()
    for module in encoder.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
    return encoder


def test_recompute_preserves_outputs_rng_gradients_and_state_without_input_grad():
    normal = encoder_fixture()
    recompute = copy.deepcopy(normal)
    recompute.checkpoint_activations = True
    images = torch.rand(1, 4, 3, 64, 64)
    outputs, rng = [], []
    for model in (normal, recompute):
        torch.manual_seed(3409)
        output = model(images)
        (
            output["tokens"].square().mean()
            + sum(v.square().mean() for v in output["features"].values())
        ).backward()
        outputs.append(output)
        rng.append(torch.get_rng_state())
    torch.testing.assert_close(
        outputs[0]["tokens"], outputs[1]["tokens"], rtol=0, atol=0
    )
    assert normal.state_dict().keys() == recompute.state_dict().keys()
    for p, q in zip(normal.parameters(), recompute.parameters()):
        assert p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    for (name, a), b in zip(
        normal.state_dict().items(), recompute.state_dict().values()
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=name)
    torch.testing.assert_close(rng[0], rng[1], rtol=0, atol=0)
    recompute.eval()
    with patch(
        "fvtr.models.encoders.fastvithd.checkpoint",
        side_effect=AssertionError("inference must not recompute"),
    ):
        recompute(images)
    recompute.train()
    with pytest.raises(ValueError, match="frozen BN"):
        recompute(images)


def capacity_config(tmp_path):
    path = tmp_path / "placeholder.pt"
    path.write_bytes(b"unit fixture")
    return dict(
        model=dict(encoder_checkpoint=str(path), omega_checkpoint=str(path)),
        initialization=dict(
            full_model_receipt="fixture", expected_source_sha256="test"
        ),
        data=dict(resolution=[16, 16], content_resolution=[14, 14], views=4),
        train=dict(
            seed=3407,
            scenes_per_rank=1,
            accumulation_steps=2,
            steps=1000,
            warmup_steps=50,
            learning_rate=1e-3,
            weight_decay=0.01,
            bf16=False,
            gradient_clip=1.0,
            workers=0,
            pose_metrics=True,
            loss_weights=dict(depth=1.0, camera=1.0, gradient=0.1, point=0.5),
        ),
        evaluation=dict(
            protocol_version=2,
            synchronized_errors=True,
            consolidate_windows=True,
            detail_metrics=dict(log_edge_threshold=0.05),
            scene_preview=True,
            additional=[dict(views=1), dict(views=2)],
        ),
        runtime=dict(device="cpu"),
        longrun=dict(
            version=1,
            publication_timeout_seconds=60,
            max_device_memory_fraction=0.85,
            local_keep_last=3,
            minimum_free_gib=0,
        ),
    )


def test_real_three_updates_adam_resident_all_evaluations_no_training_artifacts(
    tmp_path,
):
    model = TinyModel()
    with (
        patch("fvtr.training.capacity.build_model", return_value=model),
        patch("fvtr.training.capacity.full_model_metadata", return_value=({}, {})),
        patch("fvtr.training.capacity.validate_full_model_source"),
        patch("fvtr.training.capacity.initialize_full_model"),
    ):
        report = probe(capacity_config(tmp_path), tmp_path / "capacity")
    assert report["status"] == "passed" and report["optimizer_state_tensors"] == 1
    assert [
        r["step"] for r in report["history"] if r["phase"] == "after_optimizer"
    ] == [1, 2, 3]
    assert [
        r["phase"]
        for r in report["history"]
        if r["phase"].startswith("resident_optimizer_evaluation_")
    ] == [f"resident_optimizer_evaluation_{v}v" for v in (4, 1, 2)]
    assert report["checkpoint_roundtrip"]["status"] == "passed"
    assert not list((tmp_path / "capacity").rglob("*.pt"))
    assert not list((tmp_path / "capacity").rglob("*.npz"))
    assert not list((tmp_path / "capacity").rglob("metrics.jsonl"))
    assert not list((tmp_path / "capacity").rglob("latest.json"))


def test_training_and_evaluation_release_previous_dense_predictions(tmp_path):
    import weakref

    from test_training_resume import TinyData

    class LifetimeModel(TinyModel):
        previous = None

        def forward(self, images):
            assert self.previous is None or self.previous() is None, (
                "previous dense prediction survived into next forward"
            )
            result = super().forward(images)
            self.previous = weakref.ref(result["depth"])
            return result

    cfg = capacity_config(tmp_path)
    cfg.pop("initialization")
    cfg.pop("longrun")
    cfg["train"]["loss_weights"].pop("point")
    cfg["data"].update(
        manifest="fixture", views=2, seed=42, max_stride=1, backend="local"
    )
    cfg["train"].update(
        steps=3, eval_every=1, save_every=1, pose_metrics=False, eval_samples_per_rank=1
    )
    cfg["evaluation"] = dict(at_start=True)
    cfg["runtime"].update(
        output_dir=str(tmp_path / "run"),
        destinations=[str(tmp_path / "a"), str(tmp_path / "b")],
        require_dual_write=True,
        sync_seconds=60,
        resume=False,
    )
    with (
        patch("fvtr.training.trainer.create_dataset", TinyData),
        patch("fvtr.training.trainer.build_model", return_value=LifetimeModel()),
    ):
        train(cfg)
    assert json.loads((tmp_path / "run/final.json").read_text())["step"] == 3


def test_memory_failure_persists_offending_global_rank_and_raw_bytes(tmp_path):
    row = dict(
        rank=0,
        local_rank=0,
        device="npu:0",
        step=2,
        phase="train",
        peak_reserved_fraction=0.81,
        peak_reserved_bytes=81,
        total_bytes=100,
    )
    peer = dict(
        row, rank=15, local_rank=7, peak_reserved_fraction=0.89, peak_reserved_bytes=89
    )
    runtime = SimpleNamespace(
        reduce=lambda *a, **kw: torch.tensor(1), all_objects=lambda local: [local, peer]
    )
    with (
        patch("fvtr.training.memory.memory_snapshot", return_value=row),
        pytest.raises(RuntimeError, match='"rank": 15'),
    ):
        check_memory(runtime, tmp_path, phase="train", step=2, limit=0.85)
    report = json.loads((tmp_path / "memory_failure.json").read_text())
    assert report["ranks"][1]["peak_reserved_bytes"] == 89
    assert report["ranks"][0]["limit_fraction"] == 0.85


def test_fresh_guard_accepts_only_launcher_and_keeps_existing_results(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "check_run_start", ROOT / "scripts/check_run_start.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    local, a, b = [tmp_path / name for name in ("local", "a", "b")]
    for root in (local, a, b):
        (root / "launcher").mkdir(parents=True)
    script.check_fresh(Storage("local"), local, [str(a), str(b)])
    (b / "run.json").write_text("retained")
    with pytest.raises(FileExistsError, match="new RUN_NAME"):
        script.check_fresh(Storage("local"), local, [str(a), str(b)])
    assert (b / "run.json").read_text() == "retained"


def test_shell_probes_before_dataset_and_stops_on_failure(tmp_path):
    case = launcher_fixture.MeasurementLauncherTest()
    case.prepare(tmp_path)
    script = tmp_path / "scripts/cluster/train_baseline.sh"
    for name in (
        "check_run_start.py",
        "prepare_full_model_source.py",
        "prepare_multiframe_inputs.py",
    ):
        (tmp_path / "scripts" / name).write_text(launcher_fixture.STUB)
    launch = tmp_path / "scripts/launch_distributed.py"
    launch.write_text(
        launcher_fixture.STUB
        + '\nif os.getenv("TEST_CAPACITY_FAIL") == "1": raise SystemExit(29)\n'
    )
    env = case.environment(
        tmp_path,
        SCANNET_MULTIFRAME_PREPARE="1",
        TASK_MODE="capacity",
        FVTR_EXPERIMENT=(tmp_path / "input").as_posix(),
        EXPERIMENT_URL="obs://unit/input-a",
        EXPERIMENT_MIRROR_URL="obs://unit/input-b",
        FULL_INIT_SOURCE_ROOT="obs://unit/source",
        SOURCE_SHA256="pinned",
        CONFIG="unused",
        INPUT_ATTEMPT_ID="test",
        SCANNET_PARENT_CACHE="unused",
        SCANNET_PARENT_URL="unused",
        SCANNET_PARENT_MIRROR_URL="unused",
    )
    events = case.run_launcher(script, env)
    names = [row["name"] for row in events]
    assert names.index("check_run_start.py") < names.index("prepare_dependencies.py")
    assert names.index("check_publication_storage.py") < names.index(
        "prepare_dependencies.py"
    )
    assert names.index("prepare_full_model_source.py") < names.index(
        "launch_distributed.py"
    )
    assert "prepare_multiframe_inputs.py" not in names
    args = case.named(events, "launch_distributed.py")[0]["args"]
    assert any(arg.endswith("check_training_capacity.py") for arg in args)
    # A real failing subprocess must prevent subsequent preparation and training.
    Path(env["TEST_EVENTS"]).unlink()
    env.update(TASK_MODE="train", TEST_CAPACITY_FAIL="1")
    import subprocess

    from test_measurement_launcher import BASH

    result = subprocess.run(
        [BASH, script.as_posix()],
        env=env,
        text=True,
        capture_output=True,
        cwd=tmp_path / "src",
        check=False,
        timeout=30,
    )
    assert result.returncode == 29, result.stderr
    events = [
        json.loads(line) for line in Path(env["TEST_EVENTS"]).read_text().splitlines()
    ]
    assert not any(row["name"] == "prepare_multiframe_inputs.py" for row in events)
    Path(env["TEST_EVENTS"]).unlink()
    env["TEST_CAPACITY_FAIL"] = "0"
    events = case.run_launcher(script, env)
    names = [row["name"] for row in events]
    assert names.count("launch_distributed.py") == 2
    assert names.index("launch_distributed.py") < names.index(
        "prepare_multiframe_inputs.py"
    )
    assert names.index("prepare_multiframe_inputs.py") < len(names) - 1 - names[
        ::-1
    ].index("launch_distributed.py")
