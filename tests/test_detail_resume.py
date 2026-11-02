"""Exercise v10 contract, optional loss telemetry and exact cold continuation."""

import contextlib
import copy
import io
import json
from pathlib import Path
from unittest.mock import patch

import torch

from fvtr.detail_losses import CONFIG
from fvtr.io.artifacts import sha256
from fvtr.training.trainer import train
import test_full_initialization as source_fixture
from test_scene_training import SceneData
from test_training_resume import TinyModel


def test_detail_trainer_cold_resume_and_data_pins():
    fixture = source_fixture.FullInitializationTest()
    fixture.setUp()
    try:
        base = fixture.root / "base.pt"
        base.write_bytes(b"base identity")
        fixture.config = dict(
            name="tiny", encoder_checkpoint=str(base), omega_checkpoint=str(base)
        )
        fixture.hashes = dict(encoder_sha256=sha256(base), omega_sha256=sha256(base))
        path, receipt = fixture.prepare(model=TinyModel())
        cfg = dict(
            model=fixture.config,
            initialization=dict(
                full_model_receipt=str(path),
                expected_source_sha256=receipt["pointer"]["sha256"],
            ),
            data=dict(
                dataset="dl3dv",
                manifest="unused",
                resolution=[16, 16],
                views=2,
                seed=42,
                max_stride=1,
                backend="local",
            ),
            evaluation=dict(
                protocol_version=2,
                at_start=True,
                at_steps=[1, 2],
                additional=[dict(name="1v", views=1, windows="unused", every=2)],
                expected_data=dict(
                    manifest_sha256="fixed-test-manifest",
                    window_sha256="fixed-2",
                    additional_window_sha256=["fixed-1"],
                ),
            ),
            train=dict(
                seed=42,
                steps=2,
                warmup_steps=1,
                learning_rate=0.01,
                weight_decay=0,
                accumulation_steps=1,
                scenes_per_rank=1,
                workers=0,
                bf16=False,
                gradient_clip=1,
                save_every=1,
                eval_every=2,
                sample_offset=0,
                detail_experiment=1,
                loss_weights=dict(
                    depth=1, camera=1, gradient=0.1, point=0.5, detail=CONFIG
                ),
            ),
            longrun=dict(
                version=1,
                local_keep_last=2,
                minimum_free_gib=0,
                publication_timeout_seconds=60,
                max_device_memory_fraction=0.85,
            ),
            runtime=dict(
                device="cpu",
                output_dir=str(fixture.root / "run"),
                destinations=[str(fixture.root / "a"), str(fixture.root / "b")],
                sync_seconds=60,
                resume=False,
            ),
        )
        with (
            patch("fvtr.training.trainer.create_dataset", SceneData),
            patch("fvtr.training.trainer.build_model", lambda c: TinyModel()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            bad = copy.deepcopy(cfg)
            bad["evaluation"]["expected_data"]["window_sha256"] = "bad"
            try:
                train(bad)
            except ValueError as exc:
                assert "data/windows" in str(exc)
            else:
                raise AssertionError("mismatched windows accepted")
            train(cfg, stop_after=1)
            Path(receipt["path"]).unlink()
            cfg["runtime"]["resume"] = True
            train(cfg)
        pointer = json.loads((fixture.root / "run/final.json").read_text())
        state = torch.load(fixture.root / "run" / pointer["path"], weights_only=False)
        assert state["contract"]["schema"] == "fvtr-training-v10"
        assert state["consumed_samples"] == 2 and state["scheduler"]["last_epoch"] == 2
        rows = [json.loads(x) for x in state["metrics_history"].splitlines()]
        assert all("detail_weighted_loss" in r for r in rows)
        assert [r["step"] for r in rows if r["phase"] == "train"] == [1, 2]
    finally:
        fixture.doCleanups()
