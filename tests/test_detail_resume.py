"""Exercise v10 contract, optional loss telemetry and exact cold continuation."""

import contextlib
import copy
import io
import json
from pathlib import Path
from unittest.mock import patch

import torch
import pytest

from fvtr.detail_losses import CONFIG
from fvtr.io.artifacts import sha256
from fvtr.training.trainer import train
import test_full_initialization as source_fixture
from test_scene_training import SceneData
from test_training_resume import TinyModel
from fvtr.models.depth_skip import CONFIG as SKIP, DepthSkip


class RecoveryProbe(TinyModel):
    def __init__(self, placement):
        super().__init__()
        self.backend = torch.nn.Module()
        self.backend.depth_skip = DepthSkip(
            {**SKIP, "version": 2, "placement": placement}
        )

    def forward(self, images, *, refinement_diagnostics=False):
        result = super().forward(images)
        b, v = images.shape[:2]
        base = images.new_zeros(b * v, 256, 2, 2)
        maps = {
            k: images.mean((2, 3, 4)).reshape(b * v, 1, 1, 1).expand(-1, c, 2, 2)
            for k, c in [("s2", 384), ("s3", 768)]
        }
        branch = self.backend.depth_skip
        stats = {} if refinement_diagnostics else None
        if branch.placement == "late":
            delta = branch(base, maps, stats)
        else:
            levels = branch.pyramid([base] * 4, maps, stats)
            delta = levels[0] + levels[1]
        off = result["depth"]
        result["depth"] = off * delta.mean((1, 2, 3)).reshape(b, v, 1, 1).exp()
        if stats is not None:
            result["refinement"] = {
                "depth_skip_off": off,
                **{k: x.reshape(b, v) for k, x in stats.items()},
            }
        return result


@pytest.mark.parametrize("recovery_arm", [None, "late", "pyramid"])
def test_detail_trainer_cold_resume_and_data_pins(recovery_arm):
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
        if recovery_arm:
            cfg["model"] = {
                **cfg["model"],
                "depth_skip": {**SKIP, "version": 2, "placement": recovery_arm},
            }
            cfg["train"]["loss_weights"].pop("detail")
            cfg["train"]["recovery_experiment"] = 1
            cfg["evaluation"].update(
                detail_metrics={"log_edge_threshold": 0.05},
                preview_sample_indices=[0],
                refinement_diagnostics={"version": 1, "preview_only": True},
                consolidate_windows=True,
            )
        with (
            patch("fvtr.training.trainer.create_dataset", SceneData),
            patch(
                "fvtr.training.trainer.build_model",
                lambda c: (
                    RecoveryProbe(c["depth_skip"]["placement"])
                    if recovery_arm
                    else TinyModel()
                ),
            ),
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
            if recovery_arm:
                bad = copy.deepcopy(cfg)
                bad["model"]["depth_skip"]["placement"] = (
                    "pyramid" if recovery_arm == "late" else "late"
                )
                with pytest.raises(IOError, match="[Cc]ontract"):
                    train(bad)
        pointer = json.loads((fixture.root / "run/final.json").read_text())
        state = torch.load(fixture.root / "run" / pointer["path"], weights_only=False)
        assert state["contract"]["schema"] == (
            "fvtr-training-v11" if recovery_arm else "fvtr-training-v10"
        )
        assert state["consumed_samples"] == 2 and state["scheduler"]["last_epoch"] == 2
        rows = [json.loads(x) for x in state["metrics_history"].splitlines()]
        assert all(
            ("detail_weighted_loss" in r) == (recovery_arm is None) for r in rows
        )
        if recovery_arm:
            for label in ("", "1v/"):
                report = json.loads(
                    (
                        fixture.root / f"run/evaluations/{label}all_step_00000002.json"
                    ).read_text()
                )
                assert len(report["samples"]) == 2
                assert (
                    "refinement" in report["samples"][0]
                    and "refinement" not in report["samples"][1]
                )
            assert (
                fixture.root
                / "run/samples/skip_off/step_00000002/sample_000000/geometry.npz"
            ).is_file()
        assert [r["step"] for r in rows if r["phase"] == "train"] == [1, 2]
    finally:
        fixture.doCleanups()
