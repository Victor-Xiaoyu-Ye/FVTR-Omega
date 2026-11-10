"""Only complete declared scene/memory modules may extend a strict parent state."""

import copy
import hashlib
import json
from unittest.mock import patch

import pytest
import torch
from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.inference_checkpoint import load_inference_weights
from fvtr.models.full_initialization import full_model_metadata, initialize_full_model
from fvtr.models.hr_memory import CONFIG as MEMORY_CONFIG
from fvtr.models.hr_memory import HighResMemory
from fvtr.models.scene_tokens import CONFIG as SCENE_CONFIG
from fvtr.models.scene_tokens import SceneTokens

HASHES = {"encoder_sha256": "1" * 64, "omega_sha256": "2" * 64}
PARENT = {
    "name": "tiny_geometry",
    "scene_parallel_size": 1,
    "high_res_memory": False,
    "joint_finetune": {"encoder_norm": "frozen_stats"},
}


@pytest.fixture(autouse=True)
def small_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_num_threads(previous)


def extended_config(sp=8):
    return dict(
        PARENT,
        scene_parallel_size=sp,
        high_res_memory=dict(MEMORY_CONFIG),
        scene_tokens=dict(SCENE_CONFIG),
    )


def model_for(config):
    model = torch.nn.Module()
    model.encoder = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    model.adapter = torch.nn.Linear(2, 2)
    model.backend = torch.nn.Module()
    model.backend.camera_head = torch.nn.Linear(2, 1)
    model.backend.dense_head = torch.nn.Linear(2, 1)
    if config.get("high_res_memory"):
        model.backend.hr_memory = HighResMemory(config["high_res_memory"])
    if config.get("scene_tokens"):
        model.backend.scene_tokens = SceneTokens(config["scene_tokens"])
    return model


def source_receipt(tmp_path, config, model, mutate=None):
    contract = dict(model=copy.deepcopy(config), train=dict(steps=1800), **HASHES)
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    state = dict(
        model=copy.deepcopy(model.state_dict()),
        step=1800,
        contract=contract,
        contract_sha256=digest,
        optimizer={"must_not_restore": 1},
        scheduler={"must_not_restore": 1},
    )
    if mutate:
        mutate(state["model"])
    path = tmp_path / "source.pt"
    torch.save(state, path)
    pointer = dict(
        schema="fvtr-checkpoint-v1",
        step=1800,
        bytes=path.stat().st_size,
        sha256=sha256(path),
        path="checkpoints/step_00001800_source.pt",
        contract_sha256=digest,
    )
    receipt = dict(schema="fvtr-inference-source-v1", path=str(path), pointer=pointer)
    metadata_path = tmp_path / "receipt.json"
    atomic_json(metadata_path, receipt)
    return metadata_path, receipt


def assert_state(model, expected):
    for key, value in expected.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("sp", [2, 4, 8])
@pytest.mark.parametrize("explicit_disabled", [False, True])
def test_full_initialization_inherits_all_old_tensors_and_exactly_two_new_modules(
    tmp_path, sp, explicit_disabled
):
    config = dict(PARENT)
    if not explicit_disabled:
        config.pop("high_res_memory")
        config.pop("scene_parallel_size")
    source = model_for(config)
    with torch.no_grad():
        for i, value in enumerate(source.state_dict().values()):
            value.fill_(i + 1)
    path, _ = source_receipt(tmp_path, config, source)
    requested = extended_config(sp)
    target = model_for(requested)
    before = copy.deepcopy(target.state_dict())
    optimizer = torch.optim.AdamW(target.parameters(), lr=0.001)
    old_optimizer = copy.deepcopy(optimizer.state_dict())
    old_rng = torch.get_rng_state().clone()
    metadata, _ = full_model_metadata(path, requested)
    assert metadata["high_res_memory_extension"] == "high_res_memory_v2_if_missing"
    assert metadata["scene_tokens_extension"] == "scene_tokens_v2_if_missing"
    result = initialize_full_model(
        target, path, requested, dict(HASHES, initialization=metadata)
    )
    verified = result["verified_source"]
    expected = sorted(
        key
        for key in before
        if key.startswith(("backend.hr_memory.", "backend.scene_tokens."))
    )
    assert verified["new_initialized_tensors"] == expected
    assert verified["tensor_validation"]["initialized_tensors"] == expected
    assert verified["tensor_validation"]["tensors"] == len(before)
    assert verified["tensor_validation"]["persistent_buffers"] == 3
    assert verified["scene_parallel_transition"] == dict(source_size=1, target_size=sp)
    assert_state(target, source.state_dict())
    assert_state(target, {key: before[key] for key in expected})
    assert target.backend.hr_memory.output.weight.count_nonzero() == 0
    assert target.backend.hr_memory.output.bias.count_nonzero() == 0
    assert optimizer.state_dict() == old_optimizer
    torch.testing.assert_close(torch.get_rng_state(), old_rng, rtol=0, atol=0)


@pytest.mark.parametrize("source_sp", [1, 8])
def test_trained_context_modules_are_inherited_not_reset(tmp_path, source_sp):
    config = extended_config(source_sp)
    source = model_for(config)
    with torch.no_grad():
        for param in source.parameters():
            param.uniform_(-0.2, 0.3)
    path, _ = source_receipt(tmp_path, config, source)
    requested = extended_config()
    target = model_for(requested)
    result = initialize_full_model(target, path, requested, HASHES)["verified_source"]
    assert_state(target, source.state_dict())
    assert result["tensor_validation"]["initialized_tensors"] == []
    assert "new_initialized_tensors" not in result
    if source_sp == 8:
        assert "scene_parallel_transition" not in result


@pytest.mark.parametrize(
    "kind",
    [
        "missing_old_parameter",
        "missing_old_buffer",
        "extra",
        "partial_new",
        "dtype",
        "buffer_dtype",
        "layout",
        "not_tensor",
    ],
)
def test_bad_parent_state_fails_without_mutating_any_target_tensor(tmp_path, kind):
    source = model_for(PARENT)

    def mutate(state):
        if kind == "missing_old_parameter":
            del state["backend.camera_head.weight"]
        elif kind == "missing_old_buffer":
            del state["encoder.1.running_mean"]
        elif kind == "extra":
            state["backend.unlisted.weight"] = torch.ones(1)
        elif kind == "partial_new":
            state["backend.hr_memory.output.bias"] = torch.zeros(256)
        elif kind == "dtype":
            state["backend.camera_head.weight"] = state[
                "backend.camera_head.weight"
            ].double()
        elif kind == "buffer_dtype":
            state["encoder.1.num_batches_tracked"] = state[
                "encoder.1.num_batches_tracked"
            ].double()
        elif kind == "layout":
            state["backend.camera_head.weight"] = state[
                "backend.camera_head.weight"
            ].to_sparse()
        elif kind == "not_tensor":
            state["backend.camera_head.weight"] = "not a tensor"

    path, _ = source_receipt(tmp_path, PARENT, source, mutate)
    target = model_for(extended_config())
    before = copy.deepcopy(target.state_dict())
    with patch.object(target, "load_state_dict", wraps=target.load_state_dict) as load:
        with pytest.raises(ValueError):
            initialize_full_model(target, path, extended_config(), HASHES)
        load.assert_not_called()
    assert_state(target, before)


def test_partial_already_trained_module_is_not_reinitialized(tmp_path):
    requested = extended_config()
    source = model_for(requested)
    path, _ = source_receipt(
        tmp_path,
        requested,
        source,
        lambda state: state.pop("backend.scene_tokens.tokens"),
    )
    target = model_for(requested)
    with pytest.raises(ValueError, match="Source tensor keys differ"):
        initialize_full_model(target, path, requested, HASHES)


def test_nonzero_new_residual_and_undeclared_missing_module_are_rejected(tmp_path):
    path, receipt = source_receipt(tmp_path, PARENT, model_for(PARENT))
    requested = extended_config()
    target = model_for(requested)
    with torch.no_grad():
        target.backend.hr_memory.output.weight.fill_(0.1)
    with pytest.raises(ValueError, match="zero residual"):
        initialize_full_model(target, path, requested, HASHES)
    target = model_for(requested)
    with pytest.raises(ValueError, match="configuration differs"):
        load_inference_weights(target, requested, receipt, HASHES)
    with pytest.raises(ValueError, match="configuration differs"):
        load_inference_weights(
            target,
            requested,
            receipt,
            HASHES,
            initialize_high_res_memory=True,
            allow_scene_parallel_change=True,
        )


@pytest.mark.parametrize(
    "kind",
    ["activation", "norm", "bad_sp", "other_source_sp", "bad_memory", "bad_scene"],
)
def test_only_declared_context_and_sp1_topology_changes_are_permitted(tmp_path, kind):
    source_config = dict(PARENT)
    requested = extended_config()
    if kind == "activation":
        requested["activation_checkpointing"] = True
    elif kind == "norm":
        requested["joint_finetune"] = dict(encoder_norm="train")
    elif kind == "bad_sp":
        requested["scene_parallel_size"] = 3
    elif kind == "other_source_sp":
        source_config["scene_parallel_size"] = 2
    elif kind == "bad_memory":
        requested["high_res_memory"] = dict(MEMORY_CONFIG, version=1)
    elif kind == "bad_scene":
        requested["scene_tokens"] = dict(SCENE_CONFIG, tokens=17)
    path, _ = source_receipt(tmp_path, source_config, model_for(source_config))
    target = model_for(extended_config())
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError):
        initialize_full_model(target, path, requested, HASHES)
    assert_state(target, before)
