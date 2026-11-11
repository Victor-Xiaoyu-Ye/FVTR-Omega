"""Matched evidence budgets, immutable inputs, real lifecycle and OOM-only classification."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from test_capacity_preflight import capacity_config
from test_training_resume import TinyModel

from fvtr.experiments.paper_v18 import ARMS, INPUTS, SEEDS, config, phases
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.paper_inputs import stage_inputs
from fvtr.io.storage import Storage
from fvtr.measurement_capacity import (
    MeasurementCapacityLimit,
    capacity_call,
    device_oom,
)
from fvtr.training.capacity import probe
from fvtr.training.completion import read_measurement_complete
from fvtr.training.evaluation_specs import evaluation_specs
from fvtr.training.quality import quality_contract
from fvtr.training.refinement import recovery_contract

PROJECT = Path(__file__).resolve().parents[1]


def test_all_control_arms_match_budget_data_and_backend_policy():
    for seed in SEEDS:
        configs = [config(PROJECT, f"control_{arm}_s{seed}") for arm in ARMS]
        for cfg in configs:
            assert "initialization" not in cfg
            assert cfg["data"] == configs[0]["data"]
            assert cfg["evaluation"] == configs[0]["evaluation"]
            assert cfg["data"]["views"] == 2 and "view_counts" not in cfg["data"]
            assert cfg["train"]["seed"] == cfg["data"]["seed"] == seed
            for key in (
                "steps",
                "warmup_steps",
                "loss_weights",
                "sample_offset",
                "accumulation_steps",
            ):
                assert cfg["train"][key] == configs[0]["train"][key]
            assert cfg["train"]["steps"] == 2000
            assert (
                not cfg["model"]["freeze_encoder"]
                and not cfg["model"]["freeze_backend"]
            )
            assert [s["views"] for s in evaluation_specs(cfg)] == [2, 8]
            # Exercise the same cross-module contract hooks as train(), not just
            # equality between three configurations sharing the same mistake.
            contract = {"schema": "fvtr-training-v9", "evaluation": {}}
            assert quality_contract(cfg, contract) is False
            recovery_contract(cfg, contract)
            assert contract["schema"] == "fvtr-training-v9"
            assert not cfg["evaluation"].get("consolidate_windows")
        assert "depth_upsampler" not in configs[0]["model"]
        assert (
            configs[1]["model"]["depth_upsampler"]
            == configs[2]["model"]["depth_upsampler"]
        )
        assert (
            configs[1]["model"]["depth_upsampler_seed"]
            == configs[2]["model"]["depth_upsampler_seed"]
        )


def test_native_all_checkpoints_share_old_anchors_and_new_eight():
    a, b = (config(PROJECT, f"native_{arm}") for arm in ("joint4", "joint8"))
    assert a == b  # Only the separately pinned trained checkpoint differs.
    for v in (1, 2, 4, 8):
        omega = config(PROJECT, f"omega_{v}v")
        spec = next(s for s in evaluation_specs(a) if s["views"] == v)
        assert spec["windows"] == omega["evaluation"]["windows"]
        assert omega["data"]["resolution"] == [1216, 1792]
        assert "quality_experiment" not in omega["train"]
        assert "quality" not in omega["train"]["loss_weights"]
        assert len(evaluation_specs(omega)) == 1
    assert len(phases(2)) == 12 and len(phases(1)) == 9


def test_snapshot_reuse_checks_full_bundle_and_reviewed_payload(tmp_path):
    root = tmp_path / "owner/fvtr_omega/dependencies/experiments/test"
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "manifest.json").write_text('{"scene_id": "same"}')
    atomic_json(
        snapshot / "bundle.json",
        {
            "schema": "fvtr-experiment-v1",
            "files": [
                {"path": "manifest.json", "sha256": sha256(snapshot / "manifest.json")}
            ],
        },
    )
    digest = sha256(snapshot / "bundle.json")
    destination = root / "snapshots" / digest
    destination.parent.mkdir(parents=True)
    snapshot.rename(destination)
    spec = {
        "experiment": "test",
        "bundle": digest,
        "files": {"manifest.json": sha256(destination / "manifest.json")},
    }
    with patch.dict(INPUTS, fixture=spec):
        receipt = stage_inputs(
            "fixture",
            tmp_path / "cache",
            str(tmp_path / "owner"),
            str(tmp_path / "mirror"),
            "local",
        )
        assert receipt["source_audit_rerun"] is False
        # No remote SDK or source processing when the local copy is verified.
        with patch(
            "fvtr.io.dependencies.Storage", side_effect=AssertionError("remote")
        ):
            stage_inputs("fixture", tmp_path / "cache", "absent", "absent2", "local")
        spec["files"]["manifest.json"] = "0" * 64
        with pytest.raises(ValueError, match="reviewed protocol"):
            stage_inputs("fixture", tmp_path / "cache", "absent", "absent2", "local")


def test_fresh_base_capacity_runs_adam_restore_without_parent(tmp_path):
    cfg = capacity_config(tmp_path)
    cfg.pop("initialization")
    cfg["capacity_initialization"] = "pretrained_base"
    with (
        patch("fvtr.training.capacity.build_model", return_value=TinyModel()),
        patch(
            "fvtr.training.capacity.initialize_full_model",
            side_effect=AssertionError("unexpected parent"),
        ),
    ):
        probe(cfg, tmp_path / "probe")
    report = json.loads((tmp_path / "probe/rank0/result.json").read_text())
    assert report["status"] == "passed" and report["updates"] == 3
    assert (
        report["optimizer_state_tensors"] > 0
        and report["checkpoint_roundtrip"]["status"] == "passed"
    )


def test_oom_recording_never_hides_io_or_host_failures():
    rt = SimpleNamespace(rank=0, all_objects=lambda row: [row, None])

    def fail(exc):
        raise exc

    assert not device_oom(MemoryError("host full"))
    with pytest.raises(MeasurementCapacityLimit):
        capacity_call(rt, lambda: fail(torch.OutOfMemoryError("NPU out of memory")))
    for exc in (
        OSError("404"),
        RuntimeError("HCCL disconnect"),
        ValueError("bad shape"),
    ):
        with pytest.raises(RuntimeError, match="not a capacity"):
            capacity_call(rt, lambda: fail(exc))


@pytest.mark.parametrize("limited", [False, True])
def test_native_completion_requires_all_rank_dual_evidence(tmp_path, limited):
    roots = [str(tmp_path / x) for x in ("a", "b")]
    status = "capacity_limited" if limited else "complete"
    hashes = {"encoder_sha256": "a" * 64, "omega_sha256": "a" * 64}
    for root in roots:
        for rank in range(2):
            local = Path(root) / (f"workers/rank{rank}" if rank else "")
            atomic_json(
                local / "rank_status.json",
                {"rank": rank, "status": status, "unix_time": 10},
            )
            atomic_json(
                local / "publication_status.json",
                {"status": "synced", "errors": [], "unix_time": 11},
            )
            environments = [{"rank": i, "world_size": 2} for i in range(2)]
            doc = {
                "schema": "fvtr-reconstruction-measurement-v1",
                "status": status,
                "config": {"model": {"name": "omega_reference"}},
                "base_hashes": hashes,
                "model_identity": {"kind": "pretrained_base", "base_hashes": hashes},
                "environment": environments[rank],
                "errors": [{"device_oom": True}, None],
                "all_ranks": environments
                if limited
                else [{"environment": e} for e in environments],
            }
            atomic_json(
                local / ("capacity_limit.json" if limited else "measurement.json"), doc
            )
        atomic_json(
            Path(root) / "launcher/node0/exit.json", {"exit_code": 0, "unix_time": 12}
        )
    storage = Storage("local", retries=1)
    result = read_measurement_complete(storage, roots, 2, 1, allow_capacity_limit=True)
    assert result["checkpoint"]["outcome"] == status
    path = Path(roots[1]) / "workers/rank1/rank_status.json"
    path.unlink()
    with pytest.raises(FileNotFoundError):
        read_measurement_complete(storage, roots, 2, 1, allow_capacity_limit=True)


def test_ready_wait_rejects_stale_attempt(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "ready", PROJECT / "scripts/wait_launch_ready.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    storage = Storage("local", retries=1)
    root = str(tmp_path / "sync")
    mod.wait_ready(storage, root, 0, 1, 8, tmp_path / "ready.json", 1)
    with pytest.raises(ValueError, match="fresh PAPER_ATTEMPT_ID"):
        mod.wait_ready(storage, root, 0, 1, 8, tmp_path / "ready.json", 1)


def test_partial_report_compares_only_matched_completed_arms(tmp_path, monkeypatch):
    from test_reconstruction_comparison import measurement

    monkeypatch.syspath_prepend(str(PROJECT / "scripts"))
    from paper_suite import collect

    roots = [str(tmp_path / name) for name in ("owner", "platform")]
    for arm in ARMS:
        document = measurement(patches=448 if arm == "dino_native" else 28)
        for root in roots:
            run = Path(root) / f"measure_paper_v18_control_{arm}_s3407_test"
            atomic_json(run / "rank_status.json", {"status": "complete"})
            atomic_json(run / "measurement.json", document)
    report = collect(
        "test",
        1,
        tmp_path / "report",
        roots,
        [str(tmp_path / "published1"), str(tmp_path / "published2")],
        "local",
    )
    assert report["status"] == "partial"
    assert report["tables"] == ["attribution_s3407"]
    assert (tmp_path / "published1/attribution_s3407/report.html").is_file()
    broken = (
        Path(roots[1])
        / "measure_paper_v18_control_fastvit_s4_s3407_test/measurement.json"
    )
    value = json.loads(broken.read_text())
    value["output_tasks"] = "different"
    atomic_json(broken, value)
    with pytest.raises(ValueError, match="two identical"):
        collect(
            "test",
            1,
            tmp_path / "report",
            roots,
            [str(tmp_path / "published1"), str(tmp_path / "published2")],
            "local",
        )
