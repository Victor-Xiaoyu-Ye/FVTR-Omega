"""A declared weights-only bridge never weakens trained-state identity checks."""

import copy

import pytest
import torch
from test_scene_memory_initialization import (
    HASHES,
    PARENT,
    assert_state,
    extended_config,
    model_for,
    source_receipt,
)

from fvtr.io.inference_checkpoint import load_inference_weights
from fvtr.models.full_initialization import full_model_metadata, initialize_full_model
from fvtr.models.module_ablation import MODES


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("parent_has_context", [False, True])
def test_explicit_intervention_inherits_complete_parent_without_optimizer_restore(
    tmp_path, mode, parent_has_context
):
    source_config = extended_config(1) if parent_has_context else copy.deepcopy(PARENT)
    source = model_for(source_config)
    target_config = dict(extended_config(8), module_ablation=dict(version=1, mode=mode))
    target = model_for(target_config)
    path, receipt = source_receipt(tmp_path, source_config, source)
    metadata, _ = full_model_metadata(path, target_config)
    assert metadata["module_ablation_extension"] == "module_ablation_v1_weights_only"
    original_rng = torch.get_rng_state().clone()
    result = initialize_full_model(target, path, target_config, HASHES)[
        "verified_source"
    ]
    assert result["module_ablation_transition"] == dict(
        source="legacy_full", target=target_config["module_ablation"]
    )
    assert_state(target, source.state_dict())
    torch.testing.assert_close(original_rng, torch.get_rng_state(), rtol=0, atol=0)
    # Ordinary checkpoint loading cannot turn a full model into an intervention.
    with pytest.raises(ValueError, match="configuration differs"):
        load_inference_weights(target, target_config, receipt, HASHES)


@pytest.mark.parametrize("mode", MODES)
def test_same_mode_checkpoint_loads_exactly_and_cross_mode_is_rejected(tmp_path, mode):
    config = dict(extended_config(8), module_ablation=dict(version=1, mode=mode))
    source = model_for(config)
    path, receipt = source_receipt(tmp_path, config, source)
    target = model_for(config)
    load_inference_weights(target, config, receipt, HASHES)
    assert_state(target, source.state_dict())
    other = "no_scene_context" if mode == "full" else "full"
    changed = dict(config, module_ablation=dict(version=1, mode=other))
    with pytest.raises(ValueError, match="different intervention"):
        initialize_full_model(model_for(changed), path, changed, HASHES)


@pytest.mark.parametrize("damage", ["missing", "extra", "dtype"])
def test_bridge_preserves_complete_tensor_validation(tmp_path, damage):
    config = extended_config(8)
    source = model_for(config)

    def mutate(state):
        key = "backend.scene_tokens.geometry_output.weight"
        if damage == "missing":
            del state[key]
        elif damage == "extra":
            state["backend.unexpected"] = torch.zeros(1)
        else:
            state[key] = state[key].double()

    path, _ = source_receipt(tmp_path, config, source, mutate)
    changed = dict(config, module_ablation=dict(version=1, mode="no_scene_context"))
    target = model_for(changed)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError):
        initialize_full_model(target, path, changed, HASHES)
    assert_state(target, before)
