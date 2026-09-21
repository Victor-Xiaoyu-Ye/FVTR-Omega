"""Restore every adapted tensor of a partial-Omega run, without optimizer state."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from fvtr.io.artifacts import atomic_json, sha256


def stage_tensor_names(state, config):
    policy = config.get("partial_unfreeze")
    if (
        not config.get("freeze_encoder")
        or config.get("freeze_backend")
        or not isinstance(policy, dict)
        or set(policy) != {"aggregator_last_pairs", "camera_last_blocks"}
    ):
        raise ValueError(
            "Stage export requires the explicit frozen-encoder partial policy"
        )
    prefixes = [
        "adapter.",
        "backend.camera_head.camera_branch.",
        "backend.camera_head.token_norm.",
        "backend.camera_head.trunk_norm.",
    ]
    for stack, key in (
        ("backend.aggregator.frame_blocks", "aggregator_last_pairs"),
        ("backend.aggregator.inter_frame_blocks", "aggregator_last_pairs"),
        ("backend.camera_head.trunk", "camera_last_blocks"),
    ):
        indices = sorted(
            {
                int(n[len(stack) + 1 :].split(".")[0])
                for n in state
                if n.startswith(stack + ".")
            }
        )
        count = policy[key]
        if (
            type(count) is not int
            or not 0 <= count <= len(indices)
            or indices != list(range(len(indices)))
        ):
            raise ValueError("Stage source block layout or policy differs")
        prefixes.extend(f"{stack}.{i}." for i in indices[len(indices) - count :])
    for prefix in prefixes:
        if not any(n.startswith(prefix) for n in state):
            raise ValueError(f"Missing stage source module: {prefix}")
    return sorted(n for n in state if n.startswith(tuple(prefixes)))


def export_stage(state, pointer, source_run, output):
    if (
        state["step"] != pointer["step"]
        or state["contract_sha256"] != pointer["contract_sha256"]
    ):
        raise ValueError("Checkpoint/pointer identity mismatch")
    contract = state["contract"]
    names = stage_tensor_names(state["model"], contract["model"])
    tensors = {n: state["model"][n].detach().cpu().contiguous() for n in names}
    if any(
        t.is_floating_point() and not torch.isfinite(t).all() for t in tensors.values()
    ):
        raise ValueError("Nonfinite stage initialization tensors")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    weights = output / "stage.safetensors"
    metadata = output / "stage.json"
    if weights.exists() or metadata.exists():
        raise FileExistsError("Use a new stage export directory")
    consumed = (
        contract["train"].get("sample_offset", 0)
        + state["consumed_microbatches"]
        * contract["world_size"]
        * contract["train"]["scenes_per_rank"]
    )
    if state.get("consumed_samples", consumed) != consumed:
        raise ValueError("Source sample counters disagree")
    save_file(tensors, str(weights))
    meta = dict(
        schema="fvtr-stage-init-v1",
        weights=weights.name,
        sha256=sha256(weights),
        encoder_sha256=contract["encoder_sha256"],
        omega_sha256=contract["omega_sha256"],
        source_run=source_run,
        source_pointer=pointer,
        source_model=contract["model"],
        source_consumed_samples=consumed,
        tensor_names=names,
        tensor_elements=sum(t.numel() for t in tensors.values()),
        semantics="all parameters and persistent buffers in the source partial policy modules; other frozen tensors come from pinned base weights; optimizer/scheduler/RNG are reset",
    )
    atomic_json(metadata, meta)
    return meta


def stage_metadata(path, model_config, checkpoint_hashes=None):
    path = Path(path)
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("schema") != "fvtr-stage-init-v1":
        raise ValueError("Unsupported stage initialization")
    name = meta["weights"]
    if Path(name).name != name or any(c in name for c in ("/", "\\", ":")):
        raise ValueError("Stage weights must be a sibling file")
    weights = path.parent / name
    if sha256(weights) != meta["sha256"]:
        raise ValueError("Stage SHA256 mismatch")
    for key in ("encoder", "omega"):
        actual = (
            checkpoint_hashes[f"{key}_sha256"]
            if checkpoint_hashes
            else sha256(model_config[f"{key}_checkpoint"])
        )
        if actual != meta[f"{key}_sha256"]:
            raise ValueError(f"Stage was trained with different {key} weights")
    return meta, weights


def initialize_stage(model, metadata_path, model_config, checkpoint_hashes=None):
    meta, path = stage_metadata(metadata_path, model_config, checkpoint_hashes)
    current = model.state_dict()
    expected = stage_tensor_names(current, meta["source_model"])
    tensors = load_file(str(path), device="cpu")
    if sorted(tensors) != expected or meta["tensor_names"] != expected:
        raise ValueError("Stage tensor set differs from the source partial policy")
    for name, value in tensors.items():
        if value.shape != current[name].shape or value.dtype != current[name].dtype:
            raise ValueError(f"Stage tensor shape/dtype mismatch: {name}")
    model.load_state_dict({**current, **tensors}, strict=True)
    return meta
