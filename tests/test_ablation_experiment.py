from pathlib import Path

import pytest
import yaml

from fvtr.experiments import ablation_v19 as study

PROJECT = Path(__file__).resolve().parents[1]


def make(mode):
    inputs = {str(v): {"local": f"/cache/inputs/{v}"} for v in (1, 2, 4, 8, 16)}
    return study.config(
        PROJECT,
        mode,
        inputs=inputs,
        deps="/cache/deps",
        source_receipt="/cache/joint4-source.json",
        output="/cache/run",
        destinations=["/output/run", "obs://bucket/run"],
    ), inputs


def test_ablation_changes_only_routing_and_disabled_optimizer_groups():
    full, _ = make("full")
    assert full["train"]["steps"] == 4096
    assert full["initialization"]["expected_source_sha256"] == study.PARENT_SHA
    assert full["initialization"]["expected_source_step"] == 1800
    assert study.CORE_ARMS == ("no_spatial_recovery", "no_query_context")
    for mode in study.ARMS:
        cfg, _ = make(mode)
        assert cfg["evaluation"] == full["evaluation"]
        assert cfg["data"] == full["data"]
        assert cfg["initialization"] == full["initialization"]
        assert cfg["train"]["loss_weights"] == full["train"]["loss_weights"]
        expected_groups = [
            g
            for g in full["train"]["parameter_groups"]
            if g["name"] not in study.DISABLED_GROUPS[mode]
        ]
        assert cfg["train"].pop("parameter_groups") == expected_groups
        cfg["train"]["parameter_groups"] = full["train"]["parameter_groups"]
        cfg["model"]["module_ablation"]["mode"] = "full"
        assert cfg == full


def test_trusted_four_has_matching_data_contract_and_no_stale_additional():
    cfg, inputs = make("no_query_context")
    trusted = study.trusted_four(cfg, inputs)
    assert trusted["data"]["views"] == 4
    assert trusted["data"]["window_policy"] == "covisible4_v1"
    assert trusted["evaluation"]["expected_data"] == study.expected_data(4, [])
    assert trusted["evaluation"]["additional"] == []
    assert trusted["model"] == cfg["model"]
    assert "${" not in yaml.safe_dump(trusted)


def test_unknown_modes_and_changed_template_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        make("remove_stuff")
    path = tmp_path / "configs"
    path.mkdir()
    (path / "scannetpp_main16_v17.yaml").write_text("model: {}")
    with pytest.raises(ValueError, match="template changed"):
        study.config(
            tmp_path,
            "full",
            inputs={},
            deps="deps",
            source_receipt="src",
            output="out",
            destinations=["a", "b"],
        )
