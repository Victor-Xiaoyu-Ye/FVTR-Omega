"""Exercise the ScanNet++ real shell path without an accelerator or OBS."""

from pathlib import Path

import yaml

from test_mvs_launcher import ROOT, invoke, setup


def test_scannet_full_chain_and_dataset_isolation(tmp_path):
    script, env = setup(tmp_path, "scannetpp")
    # A leftover environment flag from the abandoned MVS run must not select it.
    env["MVS_PREPARE"] = "1"
    result, events = invoke(script, env)
    assert result.returncode == 0, result.stderr
    assert events == [
        "train:0:64:1",
        "gate:64",
        "approval:64",
        "train:1:0:1",
        "gate:1000",
        "complete:",
        "report:",
    ]


def test_scannet_rejected_pilot_does_not_continue(tmp_path):
    script, env = setup(tmp_path, "scannetpp")
    env["FAIL_ACTION"] = "gate:64"
    result, events = invoke(script, env)
    assert result.returncode == 19
    assert events == ["train:0:64:1", "gate:64"]
    Path(env["TEST_EVENTS"]).unlink()
    env.update(START_STAGE="train", FAIL_ACTION="approval:64")
    result, events = invoke(script, env)
    assert result.returncode == 19 and events == ["approval:64"]


def test_scannet_rejected_final_still_publishes_review(tmp_path):
    script, env = setup(tmp_path, "scannetpp")
    env.update(START_STAGE="train", FAIL_ACTION="gate:1000")
    result, events = invoke(script, env)
    assert result.returncode == 19
    assert events == ["approval:64", "train:1:0:1", "gate:1000", "complete:", "report:"]


def test_scannet_dataset_changes_preserve_hr2_model_and_budget():
    cfg = yaml.safe_load((ROOT / "configs/scannetpp_v11_native.yaml").read_text())
    previous = yaml.safe_load((ROOT / "configs/mvs_synth_v11_1080p.yaml").read_text())
    assert cfg["model"] == previous["model"]
    assert cfg["initialization"] == previous["initialization"]
    assert cfg["train"] == previous["train"]
    assert cfg["data"]["dataset"] == "scannetpp"
    assert cfg["data"]["content_resolution"] == [1168, 1752]
    assert cfg["data"]["resolution"] == [1216, 1792]
    assert cfg["data"]["min_valid_fraction"] == 0.1
    assert cfg["data"]["invalid_geometry"] == {"policy": "error"}
    assert cfg["evaluation"]["at_start"]
    assert cfg["evaluation"]["at_steps"] == [64]
