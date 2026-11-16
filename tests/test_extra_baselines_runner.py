"""Optional public-model hooks preserve geometry, provenance and quality-only scope."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_paper_matrix_runner import FixedWindows, LocalRuntime

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.paper_eval import extended_data, results, runner
from fvtr.paper_eval.study import BASE_HASHES, CHECKPOINT_SHA, input_spec


def extra_script():
    path = Path(__file__).resolve().parents[1] / "scripts/measure_extra_baselines.py"
    spec = importlib.util.spec_from_file_location("extra_baseline_test_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Patch14Reconstructor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(2.0))
        self.identity = {"model_revision": "fixture", "weights_sha256": "fixture"}
        self.shapes = []

    def forward(self, images):
        assert not self.training and not torch.is_grad_enabled()
        assert not self.value.requires_grad
        b, v, _, h, w = images.shape
        assert h % 14 == w % 14 == 0
        self.shapes.append(list(images.shape))
        k = images.new_tensor([[15, 0, (w - 1) / 2], [0, 15, (h - 1) / 2], [0, 0, 1]])
        e = torch.eye(4, device=images.device)[:3].expand(b, v, 3, 4).clone()
        e[:, 1, 0, 3] = -0.1
        return {
            "depth": self.value.expand(b, v, h, w),
            "intrinsics": k.expand(b, v, 3, 3),
            "extrinsics": e,
            "patch_tokens_per_view": h * w // 196,
        }


def fixture_run(tmp_path, monkeypatch, model_name="mapanything"):
    (tmp_path / "model.safetensors").write_bytes(b"explicit synthetic test weights")
    data, model, runtime = FixedWindows(), Patch14Reconstructor(), LocalRuntime("cpu")
    data.identity = {"recovery": "fixture", "original_window_sha256": "d" * 64}
    monkeypatch.setattr(runner, "Runtime", lambda device: runtime)
    args = SimpleNamespace(
        output=str(tmp_path),
        model=model_name,
        bundle=str(tmp_path),
        content_hw=[12, 18],
        views=2,
        replica=1,
        replicas=8,
        cpu_threads=1,
        device="cpu",
        warmup=1,
        iterations=1,
        cloud_points=256,
    )
    hooks = {
        "model_loader": lambda args: model,
        "identity_callback": extra_script().identity,
        "dataset_loader": lambda args: data,
        "patch_multiple": 14,
    }
    return args, hooks, data, model, runtime


@pytest.mark.parametrize("name", ["vggt", "pi3x", "mapanything"])
def test_public_quality_only_keeps_real_scoring_without_any_benchmark(
    tmp_path, monkeypatch, name
):
    args, hooks, data, model, runtime = fixture_run(tmp_path, monkeypatch, name)

    def forbidden(*args, **kwargs):
        raise AssertionError("Quality-only must not initialize timing or old loaders")

    monkeypatch.setattr(runner, "benchmark_model", forbidden)
    monkeypatch.setattr(runner, "load_model", forbidden)
    monkeypatch.setattr(runner, "dataset", forbidden)
    result = runner.run_replica(args, **hooks, measure_timing=False)

    assert result["status"] == "complete", result.get("traceback")
    assert runtime.closed and runtime.seed_used == 3407
    assert result["timing"] == []
    assert result["model_identity"] == sha256(tmp_path / "model.safetensors")
    assert result["baseline_identity"] == model.identity
    assert result["dataset_identity"] == data.identity
    assert result["model_state"] == "public_pretrained_no_target_domain_finetuning"
    assert result["input_modalities"] == ["rgb"]
    assert result["transform"]["network_hw"] == [14, 28]
    assert result["transform"]["padding_tblr"] == [1, 1, 5, 5]
    assert model.shapes == [[1, 2, 3, 126, 126]] + [[1, 2, 3, 14, 28]] * 6
    assert data.requested == [1, 9, 17, 25, 33, 41]
    for row, index in zip(result["rows"], data.requested):
        assert row["sample_index"] == index
        assert row["frame_ids"] == [
            f"frame_{index:04d}_reference",
            f"frame_{index:04d}_second",
        ]
        assert row["valid_pixels"] == 432
        assert row["depth_absrel"] == pytest.approx(0, abs=1e-7)
        assert row["cloud_fscore_1cm"] == pytest.approx(1)
        assert row["camera_relative_rotation_deg"] == pytest.approx(0, abs=1e-7)
    assert json.loads((tmp_path / "result.json").read_text()) == result


def test_optional_hooks_still_support_explicit_resident_input_timing(
    tmp_path, monkeypatch
):
    args, hooks, data, model, runtime = fixture_run(tmp_path, monkeypatch)
    result = runner.run_replica(args, **hooks, measure_timing=True)
    assert result["status"] == "complete", result.get("traceback")
    assert runtime.closed
    assert len(model.shapes) == 10  # Smoke, cold, warmup, timed, six quality forwards.
    assert len(result["timing"]) == 1
    assert result["timing"][0]["sample_index"] == data.requested[0] == 1
    assert result["timing"][0]["output_tasks"] == "depth_camera_points"
    assert result["timing"][0]["warm_seconds"]["p50"] > 0


@pytest.mark.parametrize(
    "invalid", ["missing_callback", "overwrites_views", "invalid_padding"]
)
def test_hook_contract_failure_is_recorded_before_reading_samples(
    tmp_path, monkeypatch, invalid
):
    args, hooks, data, _, runtime = fixture_run(tmp_path, monkeypatch)
    if invalid == "missing_callback":
        hooks.pop("identity_callback")
    elif invalid == "overwrites_views":
        hooks["identity_callback"] = lambda *args: {"model_identity": "x", "views": 8}
    else:
        hooks["patch_multiple"] = True
    result = runner.run_replica(args, **hooks, measure_timing=False)
    assert result["status"] == "failed" and result["error_type"] == "ValueError"
    assert not data.requested
    if invalid == "overwrites_views":
        assert runtime.closed
    assert json.loads((tmp_path / "result.json").read_text()) == result


def reports(*, timing=False):
    return [
        {
            "status": "complete",
            "model": "mapanything",
            "model_identity": "a" * 64,
            "views": 2,
            "content_hw": [1168, 1752],
            "window_sha256": "c" * 64,
            "replica": replica,
            "environment": {"device": "cpu"},
            "timing": [{"sample_index": replica}] if timing else [],
            "rows": [
                {
                    "sample_index": i,
                    "scene_id": str(i // 4),
                    "frame_ids": ["a", "b"],
                    "depth_absrel": i / 100,
                    "camera_relative_rotation_deg": 0.0,
                }
                for i in range(replica, 48, 8)
            ],
        }
        for replica in range(8)
    ]


def test_quality_only_summary_requires_all_windows_and_does_not_create_timing():
    rows = reports()
    summary = results.summarize(rows, quality_only=True)
    assert summary["status"] == "complete"
    assert summary["sample_count"] == 48 and summary["scene_count"] == 12
    assert summary["quality"]["depth_absrel"] == pytest.approx(0.235)
    assert summary["timing"] == []
    with pytest.raises(ValueError, match="time its first fixed window"):
        results.summarize(rows)  # Historical default still requires timing.
    with pytest.raises(ValueError, match="cannot contain timing"):
        results.summarize(reports(timing=True), quality_only=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        results.summarize(rows, quality_only=True, timing_only=True)


@pytest.mark.parametrize(
    "change", ["missing_sample", "duplicate_replica", "different_model", "nonfinite"]
)
def test_quality_only_cannot_relax_scientific_coverage(change):
    rows = reports()
    if change == "missing_sample":
        rows[0]["rows"].pop()
    elif change == "duplicate_replica":
        rows[1]["replica"] = 0
    elif change == "different_model":
        rows[1]["model_identity"] = "b" * 64
    else:
        rows[0]["rows"][0]["depth_absrel"] = float("nan")
    with pytest.raises(ValueError):
        results.summarize(rows, quality_only=True)


def test_capacity_limited_cell_never_becomes_partial_quality():
    rows = reports()
    rows[3]["status"] = "capacity_limit"
    rows[3]["rows"] = []
    summary = results.summarize(rows, quality_only=True)
    assert summary["status"] == "capacity_limit"
    assert summary["quality"] is None and summary["timing"] is None


def test_archived_dataset_identity_is_serializable_and_retains_original_window(
    tmp_path,
):
    """Exercise the real recovered-data constructor, not a mock identity property."""
    source = reports()
    original = input_spec(2)["files"]["manifests/scannetpp_eval_2v.json"]
    files, proofs, records = {}, [], {}

    def write(name, value):
        atomic_json(tmp_path / name, value)
        files[name] = sha256(tmp_path / name)

    for name, weight in (
        ("ours", CHECKPOINT_SHA),
        ("omega", BASE_HASHES["omega_sha256"]),
    ):
        witnesses = copy.deepcopy(source)
        for replica in witnesses:
            replica.update(model=name, model_identity=weight, window_sha256=original)
        path = f"provenance/{name}.json"
        write(path, {"status": "complete", "replicas": witnesses})
        proofs.append({"model": name, "file": path, "sha256": files[path]})
    windows = [
        {key: row[key] for key in ("sample_index", "scene_id", "frame_ids")}
        for r in source
        for row in r["rows"]
    ]
    windows.sort(key=lambda row: row["sample_index"])
    for scene in range(12):
        path = f"records/{scene}.json"
        write(
            path,
            {
                "id": str(scene),
                "split": "val",
                "frames": ["a", "b"],
                "payload_sha256": {"a": {}, "b": {}},
            },
        )
        records[str(scene)] = path
    write(
        "windows/2v.json",
        {"windows": windows, "evidence": proofs, "original_window_sha256": original},
    )
    atomic_json(
        tmp_path / "bundle.json",
        {
            "schema": extended_data.SCHEMA,
            "parent_manifest_sha256": extended_data.PARENT_MANIFEST_SHA256,
            "windows": {"2": "windows/2v.json"},
            "records": records,
            "files": files,
        },
    )
    digest = sha256(tmp_path / "bundle.json")
    dataset = extended_data.ArchivedScanNetWindows(
        tmp_path,
        2,
        "obs://test-only/source/",
        backend="local",
        expected_sha256=digest,
    )
    identity = dataset.identity
    assert isinstance(identity, dict) and json.loads(json.dumps(identity)) == identity
    assert len(dataset) == 48
    assert identity["bundle_sha256"] == digest
    assert identity["original_window_sha256"] == original
    assert identity["window_sha256"] == dataset.window_fingerprint != original
    assert identity["ordered_window_identity_sha256"] == dataset.window_identity_sha256
    assert identity["source_root"] == "obs://test-only/source"
