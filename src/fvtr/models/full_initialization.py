"""Initialize all model tensors from a pinned run, with fresh training state."""

import json
from pathlib import Path

from fvtr.io.artifacts import validate_checkpoint_pointer
from fvtr.io.inference_checkpoint import load_inference_weights


def full_model_metadata(path, model_config=None, checkpoint_hashes=None):
    """Read only the small receipt, including during exact checkpoint resume.

    The content identity is independent of node-local staging locations. Full
    checkpoint SHA, base hashes, model policy, shapes and state identity are
    verified by ``load_inference_weights`` before fresh initialization.
    """
    receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    if receipt.get("schema") != "fvtr-inference-source-v1":
        raise ValueError("Unsupported full model initialization receipt")
    pointer = receipt.get("pointer", {})
    digest = pointer.get("contract_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Full model source requires a valid contract SHA256")
    pointer = validate_checkpoint_pointer(pointer, digest)
    if not isinstance(receipt.get("path"), str) or not receipt["path"]:
        raise ValueError("Full model receipt requires a checkpoint path")
    # Whitelist immutable pointer fields; arbitrary receipt extensions and local
    # paths must never enter a distributed training contract.
    identity = {
        key: pointer[key]
        for key in ("schema", "step", "bytes", "sha256", "path", "contract_sha256")
    }
    metadata = dict(
        schema="fvtr-full-model-init-v1",
        source_pointer=identity,
        semantics="all model parameters and persistent buffers; fresh optimizer/scheduler/RNG/sample stream",
    )
    if model_config and model_config.get("module_ablation") is not None:
        from .module_ablation import validate_policy

        validate_policy(model_config["module_ablation"])
        metadata["module_ablation_extension"] = "module_ablation_v1_weights_only"
        metadata["semantics"] += (
            "; explicit module intervention with complete inherited tensor state; never optimizer resume"
        )
    if model_config and "depth_skip" in model_config:
        from .depth_skip import skip_placement

        skip_placement(model_config["depth_skip"])
        version = model_config["depth_skip"]["version"]
        metadata["extension"] = f"depth_skip_v{version}_if_missing"
        metadata["semantics"] += (
            "; preserve trained depth skip or initialize the complete new skip with zero residual"
        )
    if model_config and "detail_recovery" in model_config:
        from .detail_recovery import CONFIG

        if model_config["detail_recovery"] != CONFIG:
            raise ValueError("Invalid detail recovery initialization policy")
        metadata["detail_extension"] = "detail_recovery_v1_if_missing"
    if model_config and model_config.get("high_res_memory"):
        from .hr_memory import CONFIG

        policy = model_config["high_res_memory"]
        if policy != CONFIG or any(type(policy[key]) is not int for key in CONFIG):
            raise ValueError("Invalid high_res_memory initialization policy")
        metadata["high_res_memory_extension"] = "high_res_memory_v2_if_missing"
        metadata["semantics"] += (
            "; preserve trained HR memory or initialize complete zero-residual HR memory"
        )
    if model_config and "scene_tokens" in model_config:
        from .scene_tokens import CONFIG

        policy = model_config["scene_tokens"]
        if policy != CONFIG or any(type(policy[key]) is not int for key in CONFIG):
            raise ValueError("Invalid scene_tokens initialization policy")
        metadata["scene_tokens_extension"] = "scene_tokens_v2_if_missing"
    if model_config and model_config.get("scene_parallel_size", 1) != 1:
        size = model_config["scene_parallel_size"]
        if type(size) is not int or size not in (2, 4, 8):
            raise ValueError("Full model initialization supports only fixed SP2/4/8")
        metadata["scene_parallel_extension"] = (
            "scene_parallel_v1_weights_only_if_changed"
        )
        metadata["semantics"] += (
            "; topology-only SP1 to fixed SP2/4/8 permitted, never optimizer resume"
        )
    return metadata, receipt


def validate_full_model_source(metadata, initialization):
    """Require an explicit source pin and reject an accidental stage restart."""
    pointer = metadata["source_pointer"]
    if not initialization.get("expected_source_sha256"):
        raise ValueError("Full model initialization requires expected_source_sha256")
    for field in ("sha256", "step", "contract_sha256"):
        key = "expected_source_" + field
        if key in initialization and initialization[key] != pointer[field]:
            raise ValueError(f"Full model initialization differs from pinned {field}")
    if initialization.get("continue_sample_stream", False):
        raise ValueError("Full model initialization starts a fresh sample stream")


def initialize_full_model(model, metadata_path, model_config, checkpoint_hashes):
    metadata, receipt = full_model_metadata(metadata_path, model_config)
    if (
        "initialization" in checkpoint_hashes
        and checkpoint_hashes["initialization"] != metadata
    ):
        raise ValueError("Full model receipt changed after training contract creation")
    hashes = {key: checkpoint_hashes[key] for key in ("encoder_sha256", "omega_sha256")}
    source = load_inference_weights(
        model,
        model_config,
        receipt,
        hashes,
        initialize_depth_skip=metadata.get("extension")
        in ("depth_skip_v1_if_missing", "depth_skip_v2_if_missing"),
        initialize_detail_recovery=metadata.get("detail_extension")
        == "detail_recovery_v1_if_missing",
        initialize_high_res_memory=metadata.get("high_res_memory_extension")
        == "high_res_memory_v2_if_missing",
        initialize_scene_tokens=metadata.get("scene_tokens_extension")
        == "scene_tokens_v2_if_missing",
        allow_scene_parallel_change=metadata.get("scene_parallel_extension")
        == "scene_parallel_v1_weights_only_if_changed",
        allow_module_ablation_change=metadata.get("module_ablation_extension")
        == "module_ablation_v1_weights_only",
    )
    return dict(metadata, verified_source=source)
