"""Real trainer continuation and all campaign budgets with tiny CPU fixtures."""

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import test_full_initialization as init_fixture
import test_mvs_gate as gate_fixture
from test_scene_training import SceneData
from test_training_resume import TinyModel
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import Storage
from fvtr.training.campaign import read_gate
from fvtr.training.completion import read_complete
from fvtr.training.quality_report import build_campaign, measurement_summary
from fvtr.training.trainer import train
from test_quality_v16 import config


class QualityTelemetryProbe(TinyModel):
    # Only the trainer protocol is substituted here. Real restoration modules,
    # frozen/joint parameter sets and head gradients have separate executable tests.
    def forward(self, images, *, quality_auxiliary=False):
        result = super().forward(images)
        if self.training or quality_auxiliary:
            result["quality_coarse_depth"] = result["depth"] * 1.1
        return result


class AnchorData(SceneData):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fingerprint = kwargs["manifest"]
        self.window_policy = kwargs.get("window_policy")


def test_real_trainer_quality_metrics_pinned_old_anchors_and_exact_cold_resume():
    case = init_fixture.FullInitializationTest()
    case.setUp()
    try:
        cfg = config("joint8")
        base = case.root / "base.pt"
        base.write_bytes(b"base identity")
        cfg["model"] = dict(
            name="tiny",
            encoder_checkpoint=str(base),
            omega_checkpoint=str(base),
            detail_recovery=cfg["model"]["detail_recovery"],
        )
        case.config = cfg["model"]
        case.hashes = dict(encoder_sha256=sha256(base), omega_sha256=sha256(base))
        path, receipt = case.prepare(model=QualityTelemetryProbe())
        cfg["initialization"] = dict(
            full_model_receipt=str(path),
            expected_source_sha256=receipt["pointer"]["sha256"],
        )
        cfg["data"] = dict(
            dataset="dl3dv",
            manifest="main",
            resolution=[16, 16],
            views=8,
            seed=42,
            max_stride=1,
            backend="local",
        )
        cfg["evaluation"] = dict(
            protocol_version=2,
            at_start=True,
            at_steps=[1, 2],
            consolidate_windows=True,
            synchronized_errors=True,
            detail_metrics={"log_edge_threshold": 0.05},
            preview_sample_indices=[0],
            scene_preview=True,
            additional=[
                dict(
                    name="4v",
                    views=4,
                    windows="unused",
                    every=2,
                    data_override=dict(manifest="anchors"),
                )
            ],
            expected_data=dict(
                manifest_sha256="main",
                window_sha256="fixed-8",
                additional_window_sha256=["fixed-4"],
                additional_manifest_sha256=["anchors"],
            ),
        )
        cfg["train"].update(
            steps=2,
            warmup_steps=1,
            workers=0,
            loader_timeout_seconds=0,
            bf16=False,
            eval_every=2,
            save_every=1,
            encoder_activation_checkpointing=False,
            depth_head_activation_checkpointing=False,
        )
        cfg["train"].pop("parameter_groups")
        cfg["longrun"].update(minimum_free_gib=0, publication_timeout_seconds=60)
        cfg["runtime"] = dict(
            device="cpu",
            output_dir=str(case.root / "run"),
            destinations=[str(case.root / "a"), str(case.root / "b")],
            sync_seconds=60,
            resume=False,
        )
        with (
            patch("fvtr.training.trainer.create_dataset", AnchorData),
            patch(
                "fvtr.training.trainer.build_model", lambda c: QualityTelemetryProbe()
            ),
            patch("fvtr.training.quality.configure_quality_training"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            train(cfg, stop_after=1)
            Path(receipt["path"]).unlink()
            cfg["runtime"]["resume"] = True
            train(cfg)
            bad = copy.deepcopy(cfg)
            bad["train"]["quality_stage"] = "warmup"
            with pytest.raises(IOError, match="[Cc]ontract"):
                train(bad)
        pointer = json.loads((case.root / "run/final.json").read_text())
        state = torch.load(case.root / "run" / pointer["path"], weights_only=False)
        assert state["contract"]["schema"] == "fvtr-training-v12"
        assert (
            state["contract"]["evaluation"]["additional"][0]["manifest_sha256"]
            == "anchors"
        )
        rows = [json.loads(s) for s in state["metrics_history"].splitlines()]
        assert [r["step"] for r in rows if r["phase"] == "train"] == [1, 2]
        assert all(
            "surface_normal_loss" in r and "coarse_depth_absrel" in r for r in rows
        )
        final_windows = json.loads(
            (case.root / "run/evaluations/all_step_00000002.json").read_text()
        )
        assert "detail_contribution" in final_windows["samples"][0]
        assert (
            case.root
            / "run/samples/pre_detail/step_00000002/sample_000000/geometry.npz"
        ).is_file()
        assert "surface_normal_loss" in (case.root / "run/dashboard.html").read_text(
            encoding="utf-8"
        )
    finally:
        case.doCleanups()


@pytest.mark.parametrize("steps", [200, 1800, 2000])
def test_v12_all_final_budgets_pass_gate_and_full_completion(steps):
    case = gate_fixture.MVSGateTest()
    case.setUp()
    try:
        case.contract["schema"] = "fvtr-training-v12"
        case.contract["train"]["steps"] = steps
        case.digest = hashlib.sha256(
            json.dumps(case.contract, sort_keys=True).encode()
        ).hexdigest()
        case.write_run(steps, "complete")
        assert read_gate(case.storage, case.roots, steps, 4, 100)["step"] == steps
        assert read_complete(case.storage, case.roots, 4, 2)["step"] == steps
    finally:
        case.doCleanups()


def test_campaign_preserves_four_view_cohort_and_rejects_mismatched_timing(tmp_path):
    base = tmp_path / "runs"
    parent = "0" * 64
    for i, (phase, steps, views) in enumerate(
        (("warm4", 200, 4), ("joint4", 1800, 4), ("joint8", 2000, 8))
    ):
        directory = base / f"scannetpp_quality_v16_{phase}_case"
        cfg = config(phase)
        evaluation = cfg["evaluation"]
        evaluation["expected_data"] = dict(
            manifest_sha256="eight" if views == 8 else "four",
            window_sha256=f"w{views}",
            additional_window_sha256=[
                f"w{x['views']}" for x in evaluation["additional"]
            ],
        )
        if views == 8:
            evaluation["expected_data"]["additional_manifest_sha256"] = ["four"] * 3
        summary = dict(
            final_step=steps,
            initialization=dict(source_pointer=dict(sha256=parent)),
            data=cfg["data"],
            evaluation=evaluation,
            evaluations=[
                dict(step=s, depth_absrel=0.1 - s / 100000) for s in (0, steps)
            ],
            extra_evaluations=[
                dict(phase="val_4v", step=s, depth_absrel=0.1) for s in (0, steps)
            ],
        )
        parent = str(i + 1) * 64
        atomic_json(directory / "review/summary.json", summary)
        atomic_json(directory / "final.json", dict(step=steps, sha256=parent))
    result = build_campaign(Storage("local"), [str(base)], "case", tmp_path / "report")
    assert len(result["fixed_four_view"]) == 4
    assert len(result["eight_view_before_after"]) == 2
    assert (tmp_path / "report/report.html").is_file()
    last = base / "scannetpp_quality_v16_joint8_case/review/summary.json"
    summary = json.loads(last.read_text())
    summary["evaluation"]["expected_data"]["additional_manifest_sha256"][0] = "wrong"
    atomic_json(last, summary)
    with pytest.raises(ValueError, match="cohort"):
        build_campaign(Storage("local"), [str(base)], "case", tmp_path / "bad")
    timing = dict(
        status="complete",
        model_identity=dict(sha256="a" * 64),
        environment=dict(world_size=1),
        all_ranks=[
            dict(
                environment=dict(rank=0),
                timing=[
                    dict(
                        protocol="4v",
                        sample_index=i,
                        window_sha256="fixed",
                        output_tasks="depth_camera_points",
                        warm_seconds=dict(p50=0.2, p90=0.3),
                    )
                    for i in (0, 23, 47)
                ],
            )
        ],
    )
    assert (
        measurement_summary(timing, "a" * 64, {"4v": "fixed"})["4v"][
            "median_rank_window_p50_ms"
        ]
        == 200
    )
    with pytest.raises(ValueError, match="windows/tasks"):
        measurement_summary(timing, "a" * 64, {"4v": "wrong"})
