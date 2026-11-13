"""CPU end-to-end runner contract: real transforms, scoring, timing and exports."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from fvtr.paper_eval import runner


class FixedWindows:
    window_fingerprint = "c" * 64

    def __init__(self):
        self.requested = []

    def __len__(self):
        return 48

    def __getitem__(self, index):
        self.requested.append(index)
        # Two views with a genuine translation baseline, native 24x36 content
        # surrounded by padding. The runner resizes content to12x18, then pads
        # the model input to64x64; padding must never enter the quality target.
        images = torch.zeros(2, 3, 28, 44)
        images[..., 2:26, 4:40] = 0.5
        depth = torch.zeros(2, 28, 44)
        depth[..., 2:26, 4:40] = 2.0
        intrinsics = torch.tensor(
            [[30.0, 0, 21.5], [0, 30.0, 13.5], [0, 0, 1.0]]
        ).repeat(2, 1, 1)
        camera = torch.eye(4).repeat(2, 1, 1)
        camera[1, 0, 3] = 0.1
        return {
            "images": images,
            "depth": depth,
            "valid": depth > 0,
            "intrinsics": intrinsics,
            "camera_to_world": camera,
            "content_rect": torch.tensor([2, 4, 24, 36]),
            "scene_id": f"scene{index // 4}",
            "frame_ids": [f"frame_{index:04d}_reference", f"frame_{index:04d}_second"],
            "sample_index": index,
            "reference_index": 0,
        }


class TinyReconstructor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.depth_value = torch.nn.Parameter(torch.tensor(2.0))
        self.forward_calls = 0
        self.context_active = False
        self.context_exited = False

    @contextmanager
    def scene_parallel_disabled(self):
        self.context_active = True
        try:
            yield
        finally:
            self.context_active = False
            self.context_exited = True

    def forward(self, images):
        assert self.context_active
        assert not self.training and not torch.is_grad_enabled()
        b, views, _, height, width = images.shape
        assert views == 2 and (height, width) in ((64, 64), (128, 128))
        self.forward_calls += 1
        k = torch.tensor(
            [[15.0, 0, 31.5], [0, 15.0, 31.5], [0, 0, 1.0]], device=images.device
        )
        camera = torch.eye(4, device=images.device).repeat(b, views, 1, 1)
        camera[:, 1, 0, 3] = 0.1
        return {
            "depth": self.depth_value.expand(b, views, height, width),
            "intrinsics": k.expand(b, views, 3, 3),
            "extrinsics": torch.linalg.inv(camera),
            "patch_tokens_per_view": 1,
        }


class LocalRuntime:
    def __init__(self, device):
        assert device == "cpu"
        self.device = torch.device(device)
        self.closed = False
        self.seed_used = None

    def seed(self, value):
        self.seed_used = value
        torch.manual_seed(value)

    def sync(self):
        pass

    def close(self):
        self.closed = True


def test_replica_runs_real_scoring_timing_and_six_complete_previews(
    tmp_path, monkeypatch
):
    data, model, runtime = FixedWindows(), TinyReconstructor(), LocalRuntime("cpu")
    monkeypatch.setattr(runner, "load_model", lambda *args: model)
    monkeypatch.setattr(runner, "dataset", lambda *args: data)
    monkeypatch.setattr(runner, "Runtime", lambda device: runtime)
    args = SimpleNamespace(
        output=str(tmp_path),
        model="ours",
        content_hw=[12, 18],
        views=2,
        replica=0,
        replicas=8,
        cpu_threads=1,
        device="cpu",
        cache="unused",
        deps="unused",
        da3_bundle=None,
        backend="local",
        warmup=1,
        iterations=1,
        cloud_points=256,
    )

    result = runner.run_replica(args)

    assert result["status"] == "complete", result.get("traceback", result)
    assert runtime.closed and runtime.seed_used == 3407
    assert model.context_exited and not model.context_active
    assert (
        model.forward_calls == 10
    )  # smoke + cold + warmup + timed + six quality forwards
    assert result["device_smoke"]["status"] == "passed"
    assert data.requested == [0, 8, 16, 24, 32, 40]
    assert [row["sample_index"] for row in result["rows"]] == data.requested
    assert result["window_sha256"] == FixedWindows.window_fingerprint
    assert result["model_identity"] == runner.CHECKPOINT_SHA
    assert result["transform"]["network_hw"] == [64, 64]
    assert result["transform"]["padding_tblr"] == [26, 26, 23, 23]
    assert len(result["timing"]) == 1
    timing = result["timing"][0]
    assert timing["sample_index"] == 0
    assert timing["warmup"] == timing["iterations"] == 1
    assert timing["output_tasks"] == "depth_camera_points"
    assert timing["warm_seconds"]["p50"] > 0
    assert timing["memory"]["available"] is False
    assert timing["memory"]["peak_allocated_bytes"] is None
    assert json.loads((tmp_path / "result.json").read_text()) == result
    assert len(json.loads((tmp_path / "progress.json").read_text())["rows"]) == 6

    samples = sorted((tmp_path / "samples").iterdir())
    assert len(samples) == 6
    for row, folder in zip(result["rows"], samples):
        index = row["sample_index"]
        assert row["frame_ids"] == [
            f"frame_{index:04d}_reference",
            f"frame_{index:04d}_second",
        ]
        assert row["valid_pixels"] == 2 * 12 * 18
        assert row["depth_absrel"] == pytest.approx(0.0, abs=1e-7)
        assert row["camera_relative_rotation_deg"] == pytest.approx(0.0, abs=1e-7)
        assert row["cloud_fscore_1cm"] == pytest.approx(1.0)
        assert row["pose_auc_5"] == pytest.approx(1.0)
        with Image.open(folder / "depth_comparison.png") as image:
            image.verify()
        metadata = json.loads((folder / "preview.json").read_text())
        assert metadata["points"] == 432 and metadata["reference_frame"] == 0
        for filename in ("prediction.ply", "reference.ply"):
            header, payload = (folder / filename).read_bytes().split(b"end_header\n", 1)
            assert b"format binary_little_endian 1.0" in header
            assert b"element vertex 432\n" in header
            assert len(payload) == 432 * 15
