"""Interventions preserve parameters, confidence, RNG and frame layout."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from test_measurement_launcher import STUB, MeasurementLauncherTest
from torch import nn

from fvtr.diagnostics.recovery_probe import (
    CHECKPOINTS,
    MANIFEST_SHA,
    MODES,
    WINDOW_SHA,
    depth_change,
    intervention,
    weight_audit,
)
from fvtr.models import vendor  # noqa: F401 - register pinned Omega
from fvtr.models.depth_skip import CONFIG, DepthSkip

from vggt_omega.models.heads import DenseHead  # isort: skip

ROOT = Path(__file__).resolve().parents[1]


def module_from_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("placement", ["late", "pyramid"])
def test_controls_rollback_and_real_dense_head_confidence(placement):
    torch.manual_seed(17)
    head = DenseHead(dim_in=16, features=256, out_channels=[8] * 4).eval()
    skip = DepthSkip({**CONFIG, "version": 2, "placement": placement}).eval()
    with torch.no_grad():
        for block in skip.stages.values():
            nn.init.normal_(block[-1].weight, std=0.01)
            nn.init.normal_(block[-1].bias, std=0.01)
    images = torch.zeros(1, 2, 3, 64, 128)
    features = [
        torch.randn(1, 2, 19, 16) if i in (4, 11, 17, 23) else None for i in range(24)
    ]
    maps = {"s2": torch.randn(1, 2, 384, 4, 8), "s3": torch.randn(1, 2, 768, 2, 4)}

    def forward():
        return head(
            features,
            images,
            17,
            grid_hw=(1, 2),
            frames_chunk_size=1,
            depth_feature_refiner=skip,
            encoder_features=maps,
        )

    with torch.no_grad():
        before = weight_audit(skip)
        rng = torch.get_rng_state().clone()
        base = forward()
        no_skip = head(features, images, 17, grid_hw=(1, 2), frames_chunk_size=1)
        results = {}
        for mode in MODES:
            with intervention(skip, mode):
                results[mode] = forward()
            torch.testing.assert_close(results[mode][1], base[1], atol=0, rtol=0)
        torch.testing.assert_close(results["normal"], base, atol=0, rtol=0)
        torch.testing.assert_close(results["repeat"], base, atol=0, rtol=0)
        torch.testing.assert_close(results["skip_off"], no_skip, atol=0, rtol=0)
        assert not torch.equal(results["spatial_shuffle"][0], base[0])
        with pytest.raises(RuntimeError), intervention(skip, "zero_input"):
            raise RuntimeError("simulate failed forward")
        torch.testing.assert_close(forward(), base, atol=0, rtol=0)
        assert weight_audit(skip) == before and torch.equal(torch.get_rng_state(), rng)


def test_bias_only_and_feature_only_exact_decomposition():
    skip = DepthSkip(CONFIG).eval()
    block = skip.stages["s2"]
    with torch.no_grad():
        nn.init.normal_(block[-1].weight, std=0.01)
        nn.init.normal_(block[-1].bias, std=0.02)
        x = torch.randn(2, 384, 4, 5)
        base = block(x)
        with intervention(skip, "bias_only"):
            bias = block(x)
        with intervention(skip, "feature_only"):
            feature = block(x)
        torch.testing.assert_close(
            bias, block[-1].bias[None, :, None, None].expand_as(base)
        )
        torch.testing.assert_close(bias + feature, base)
    with pytest.raises(ValueError, match="no_grad"), intervention(skip, "normal"):
        pass


def test_depth_change_excludes_invalid_holes_and_recovers_constant_offset():
    gt = torch.ones(1, 2, 6, 8)
    gt[..., 4:] = 2
    valid = torch.ones_like(gt, dtype=torch.bool)
    valid[..., 0, 0] = False
    reference = gt.clone()
    current = gt * 1.1
    current[..., 0, 0] = 999
    result = depth_change(current, reference, {"depth": gt, "valid": valid})
    assert result["signed_log_change"] == pytest.approx(
        float(torch.tensor(1.1).log()), abs=1e-7
    )
    assert result["centered_log_change_rms"] < 1e-7
    assert result["edge_mean_abs_log_change"] == pytest.approx(
        result["mean_abs_log_change"], abs=1e-7
    )


def test_prepare_missing_snapshot_never_audits(tmp_path, monkeypatch):
    script = module_from_script("prepare_recovery_probe_inputs")
    monkeypatch.setattr(script, "resolve_ready", lambda *args: None)
    with pytest.raises(FileNotFoundError, match="refuses to rebuild/audit"):
        script.prepare(tmp_path, ["obs://test/inputs"])


def test_launcher_routes_diagnostic_with_keepalive_and_pinned_cache(tmp_path):
    helper = MeasurementLauncherTest()
    helper.prepare(tmp_path)
    script = tmp_path / "scripts/cluster/diagnose_recovery_v13.sh"
    shutil.copyfile(ROOT / "scripts/cluster" / script.name, script)
    (tmp_path / "scripts/prepare_recovery_probe_inputs.py").write_text(
        STUB, encoding="utf-8"
    )
    env = helper.environment(
        tmp_path,
        DIAG_ID="probe_test",
        RECOVERY_ARM="pyramid",
        SUITE_RUN_BASE=(tmp_path / "runs").as_posix(),
        MEASURE_TIMING_ONLY="1",
        MEASURE_COMPONENTS="1",
    )
    events = helper.run_launcher(script, env)
    launch = helper.named(events, "launch_distributed.py")[0]
    assert any(x.endswith("/scripts/diagnose_recovery_v13.py") for x in launch["args"])
    assert (
        "--stop-after" not in launch["args"] and "--timing-only" not in launch["args"]
    )
    assert launch["environment"]["TASK_MODE"] == "diagnose"
    prepare = helper.named(events, "prepare_inference_checkpoint.py")[0]["args"]
    assert helper.option(prepare, "--expected-sha256") == CHECKPOINTS["pyramid"]
    assert "measure_recovery_v13_pyramid_recovery_20261103_01" in helper.option(
        prepare, "--cache"
    )
    assert helper.named(events, "prepare_recovery_probe_inputs.py")
    assert len(helper.named(events, "run_cpu_job.py")) == 4


def test_cli_smoke_all_modes_dual_outputs_without_optimizer(tmp_path, monkeypatch):
    import sys

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = module_from_script("diagnose_recovery_v13")
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backend = nn.Module()
            self.backend.depth_skip = DepthSkip(CONFIG)
            with torch.no_grad():
                for block in self.backend.depth_skip.stages.values():
                    block[-1].bias.fill_(0.01)

        def forward(self, images):
            b, v, _, h, w = images.shape
            features = {
                k: images.reshape(b * v, 3, h, w)
                .mean(1, keepdim=True)
                .expand(-1, c, -1, -1)
                for k, c in [("s2", 384), ("s3", 768)]
            }
            fused = torch.zeros(b * v, 256, h, w)
            depth = (
                self.backend.depth_skip(fused, features)
                .mean(1)
                .reshape(b, v, h, w)
                .exp()
            )
            return {
                "depth": depth,
                "extrinsics": torch.eye(4)[:3].expand(b, v, 3, 4).clone(),
                "intrinsics": torch.eye(3).expand(b, v, 3, 3).clone(),
                "confidence": torch.ones_like(depth),
            }

    class Dataset:
        fingerprint = MANIFEST_SHA
        window_fingerprint = WINDOW_SHA
        views = 2

        def __len__(self):
            return 48

        def __getitem__(self, i):
            depth = torch.ones(2, 8, 8)
            depth[..., 4:] = 2
            return {
                "images": torch.ones(2, 3, 8, 8) * 0.5,
                "depth": depth,
                "valid": torch.ones(2, 8, 8, dtype=torch.bool),
                "scene_id": str(i),
                "frame_ids": ["a", "b"],
            }

    def loss(pred, batch, *args, **kwargs):
        value = (pred["depth"] - batch["depth"]).abs().mean()
        return (
            value,
            {"depth_absrel": value, "scene_point_l1": value},
            {"depth": batch["depth"], "valid": batch["valid"]},
        )

    monkeypatch.setattr(script, "build_model", lambda cfg: Model())
    monkeypatch.setattr(script, "load_inference_weights", lambda *args: {"step": 1000})
    monkeypatch.setattr(script, "create_dataset", lambda **kwargs: Dataset())
    monkeypatch.setattr(script, "reconstruction_loss", loss)
    output = tmp_path / "local"
    roots = [str(tmp_path / "remote_a"), str(tmp_path / "remote_b")]
    cfg = {
        "model": {"depth_skip": {"placement": "late"}},
        "data": {"views": 2},
        "train": {"bf16": False, "loss_weights": {}},
        "evaluation": {
            "windows": "unused",
            "detail_metrics": {"log_edge_threshold": 0.05},
        },
        "runtime": {"device": "cpu", "output_dir": str(output), "destinations": roots},
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps({"pointer": {"sha256": CHECKPOINTS["late"], "step": 1000}})
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--config",
            str(config),
            "--source-receipt",
            str(receipt),
            "--cpu-threads",
            "1",
        ],
    )
    script.main()
    result = json.loads((output / "diagnostic.json").read_text())
    assert result["optimizer_steps"] == 0 and len(result["cases"]) == 6
    assert all(set(c["modes"]) == set(MODES) for c in result["cases"])
    for root in roots:
        assert json.loads((Path(root) / "diagnostic.json").read_text()) == result
        assert (Path(root) / "report.html").is_file()
    original_status = (output / "rank_status.json").read_bytes()
    with pytest.raises(RuntimeError, match="Fresh output check"):
        script.main()
    assert (output / "rank_status.json").read_bytes() == original_status
    assert json.loads((output / "diagnostic.json").read_text()) == result
