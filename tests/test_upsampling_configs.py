"""Scientific differences between the four v10 arms must remain explicit."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("lr2", "lr_multi", "hr1", "hr2")


def configurations():
    return {
        arm: yaml.safe_load(
            (ROOT / "configs" / f"dl3dv_upsampling_v10_{arm}.yaml").read_text()
        )
        for arm in ARMS
    }


def test_identical_learned_architecture_and_initialization():
    configs = configurations()
    first = configs["lr2"]
    for cfg in configs.values():
        assert cfg["model"] == first["model"]
        assert cfg["model"]["depth_upsampler"] == {"type": "pixelshuffle", "scale": 4}
        assert cfg["model"]["joint_finetune"] == {"encoder_norm": "frozen_stats"}
        assert not cfg["model"]["freeze_encoder"] and not cfg["model"]["freeze_backend"]
        assert cfg["initialization"] == first["initialization"]
        assert cfg["initialization"]["continue_sample_stream"] is False
        assert cfg["train"]["sample_offset"] == 0
        assert cfg["train"]["parameter_groups"] == first["train"]["parameter_groups"]
        assert cfg["train"]["loss_weights"] == first["train"]["loss_weights"]
        assert cfg["data"]["manifest"] == first["data"]["manifest"]
        assert cfg["train"]["steps"] == 6000
        assert cfg["runtime"]["require_dual_write"]


def test_views_and_resolution_are_bounded_and_single_frame_has_no_pose_gate():
    configs = configurations()
    assert configs["lr_multi"]["data"]["view_counts"] == [2, 4, 8, 16]
    for arm, cfg in configs.items():
        hr = arm.startswith("hr")
        assert cfg["data"]["resolution"] == ([512, 896] if hr else [256, 448])
        assert cfg["data"]["views"] == (1 if arm == "hr1" else 2)
        if arm != "lr_multi":
            assert "view_counts" not in cfg["data"]
            assert "view_scene_policy" not in cfg["data"]
        evaluation = cfg["evaluation"]
        assert evaluation["protocol_version"] == 2
        views = {cfg["data"]["views"]} | {
            item["views"] for item in evaluation["additional"]
        }
        assert views == ({1, 2} if hr else {1, 2, 4, 8, 16})
        assert "scene_groups" not in evaluation  # Old group hashes are not reusable.
        assert "pose_selection" not in evaluation
        assert cfg["train"]["pose_metrics"] is (arm != "hr1")


def test_model_input_scaling_retains_patch_compression_and_same_fov():
    for cfg in configurations().values():
        h, w = cfg["data"]["resolution"]
        assert h % 64 == w % 64 == 0
        assert h * 448 == w * 256
        fastvit = (h // 64) * (w // 64)
        dino = (h // 16) * (w // 16)
        assert dino == 16 * fastvit
