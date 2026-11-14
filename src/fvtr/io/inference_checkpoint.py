"""Pin an own-run checkpoint for inference without restoring training state."""

import hashlib
import json
from pathlib import Path

from .artifacts import sha256, stage_checked, validate_checkpoint_pointer
from .storage import join


def prepare_inference_checkpoint(storage, roots, alias, cache, expected_sha256=None):
    if alias not in {"latest", "best", "best_depth", "best_pose", "final"}:
        raise ValueError("Unsupported checkpoint alias")
    roots = list(dict.fromkeys(roots))
    if not roots:
        raise ValueError("At least one source run is required")
    errors = []
    pointer = None
    for root in roots:
        try:
            candidate = json.loads(storage.read_control(join(root, alias + ".json")))
            candidate = validate_checkpoint_pointer(
                candidate, candidate.get("contract_sha256")
            )
            if expected_sha256 and candidate["sha256"] != expected_sha256:
                raise ValueError("Checkpoint differs from requested SHA256")
            pointer = candidate
            break
        except Exception as exc:
            errors.append(dict(root=root, error=str(exc)))
    if pointer is None:
        raise IOError(f"Cannot select inference checkpoint: {errors}")
    destination = Path(cache).resolve() / (pointer["sha256"] + ".pt")
    if not destination.is_file() or sha256(destination) != pointer["sha256"]:
        stage_checked(
            storage,
            destination,
            [join(root, pointer["path"]) for root in roots],
            pointer["sha256"],
        )
    if destination.stat().st_size != pointer["bytes"]:
        raise ValueError("Checkpoint byte count differs from pointer")
    return dict(
        schema="fvtr-inference-source-v1",
        roots=roots,
        alias=alias,
        path=str(destination),
        pointer=pointer,
    )


def load_inference_weights(
    model,
    model_config,
    receipt,
    base_hashes,
    *,
    initialize_depth_skip=False,
    initialize_detail_recovery=False,
    initialize_high_res_memory=False,
    initialize_scene_tokens=False,
    allow_scene_parallel_change=False,
    allow_module_ablation_change=False,
    include_training_contract=False,
):
    """Only SHA-verified checkpoints from the user's own training runs are trusted."""
    from .npu_checkpoint import load_trusted_cpu

    if receipt.get("schema") != "fvtr-inference-source-v1":
        raise ValueError("Unsupported inference source receipt")
    pointer = receipt["pointer"]
    validate_checkpoint_pointer(pointer, pointer.get("contract_sha256"))
    path = Path(receipt["path"])
    if path.stat().st_size != pointer["bytes"] or sha256(path) != pointer["sha256"]:
        raise ValueError("Inference checkpoint SHA256/size mismatch")
    state = load_trusted_cpu(path)
    contract = state["contract"]
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    if (
        digest != pointer["contract_sha256"]
        or state["contract_sha256"] != digest
        or state["step"] != pointer["step"]
    ):
        raise ValueError("Checkpoint/pointer training identity mismatch")
    requested = {k: v for k, v in model_config.items() if not k.endswith("_checkpoint")}
    source_policy = dict(requested)
    ablation_transition = None
    if allow_module_ablation_change:
        from fvtr.models.module_ablation import validate_policy

        target_policy = requested.get("module_ablation")
        if target_policy is None:
            raise ValueError("Ablation initialization requires an explicit target policy")
        validate_policy(target_policy)
        source_ablation = contract["model"].get("module_ablation")
        if source_ablation is None:
            if "module_ablation" in contract["model"]:
                raise ValueError("A null source ablation policy is not a declared legacy model")
            source_policy.pop("module_ablation")
            ablation_transition = dict(source="legacy_full", target=target_policy)
        elif source_ablation != target_policy:
            raise ValueError("Cannot initialize one intervention from a different intervention")
    context_extensions = []
    if initialize_high_res_memory or initialize_scene_tokens:
        from fvtr.models.hr_memory import CONFIG as MEMORY_CONFIG
        from fvtr.models.hr_memory import HighResMemory
        from fvtr.models.scene_tokens import CONFIG as SCENE_CONFIG
        from fvtr.models.scene_tokens import SceneTokens

        for enabled, policy, name, config, module_type in (
            (
                initialize_high_res_memory,
                "high_res_memory",
                "hr_memory",
                MEMORY_CONFIG,
                HighResMemory,
            ),
            (
                initialize_scene_tokens,
                "scene_tokens",
                "scene_tokens",
                SCENE_CONFIG,
                SceneTokens,
            ),
        ):
            if not enabled:
                continue
            actual = source_policy.get(policy)
            if actual != config or any(type(actual[key]) is not int for key in config):
                raise ValueError(f"Invalid {policy} initialization policy")
            if contract["model"].get(policy) == actual:
                # A trained context branch is inherited in full, never reset.
                continue
            disabled_memory = (
                policy == "high_res_memory" and contract["model"].get(policy) is False
            )
            if policy in contract["model"] and not disabled_memory:
                raise ValueError(f"Source {policy} configuration differs")
            if disabled_memory:
                source_policy[policy] = False
            else:
                source_policy.pop(policy)
            module = getattr(model.backend, name, None)
            if not isinstance(module, module_type):
                raise ValueError(
                    f"Initialization requires the complete declared {policy} module"
                )
            if policy == "high_res_memory" and (
                module.output.weight.detach().count_nonzero().item()
                or module.output.bias.detach().count_nonzero().item()
            ):
                raise ValueError(
                    "New high_res_memory requires a zero residual output projection"
                )
            if policy == "scene_tokens" and (
                module.geometry_output.weight.detach().count_nonzero().item()
                or module.geometry_output.bias.detach().count_nonzero().item()
            ):
                raise ValueError("New scene_tokens requires zero geometry residual initialization")
            context_extensions.append(name)
    topology_transition = None
    if allow_scene_parallel_change:
        target_size = requested.get("scene_parallel_size", 1)
        source_size = contract["model"].get("scene_parallel_size", 1)
        if type(target_size) is not int or target_size not in (2, 4, 8):
            raise ValueError("Topology initialization requires explicit fixed SP2/4/8")
        if type(source_size) is not int or source_size not in (1, target_size):
            raise ValueError(
                "Only SP1 to fixed SP2/4/8 weights-only initialization is allowed"
            )
        if source_size != target_size:
            topology_transition = dict(source_size=source_size, target_size=target_size)
            if "scene_parallel_size" in contract["model"]:
                source_policy["scene_parallel_size"] = source_size
            else:
                source_policy.pop("scene_parallel_size")
    if initialize_detail_recovery:
        from fvtr.models.detail_recovery import CONFIG

        if source_policy.get("detail_recovery") != CONFIG:
            raise ValueError("Invalid detail recovery policy")
        if "detail_recovery" in contract["model"]:
            initialize_detail_recovery = False
        else:
            source_policy.pop("detail_recovery")
    if initialize_depth_skip:
        from fvtr.models.depth_skip import skip_placement

        skip_placement(source_policy.pop("depth_skip", None))
        if contract["model"].get("depth_skip") == requested.get("depth_skip"):
            # A later stage must retain an already trained skip, never reset it.
            source_policy["depth_skip"] = requested["depth_skip"]
            initialize_depth_skip = False
    if contract["model"] != source_policy:
        raise ValueError("Evaluation model configuration differs from trained model")
    for key, value in base_hashes.items():
        if contract.get(key) != value:
            raise ValueError(f"Inference base weight mismatch: {key}")
    payload = state["model"]
    current = model.state_dict()
    added = []
    if initialize_depth_skip or initialize_detail_recovery or context_extensions:
        added = sorted(set(current) - set(payload))
        expected = set()
        for enabled, name in (
            (initialize_depth_skip, "depth_skip"),
            (initialize_detail_recovery, "detail_recovery"),
            *((True, name) for name in context_extensions),
        ):
            if enabled:
                expected.update(
                    f"backend.{name}." + key
                    for key in getattr(model.backend, name).state_dict()
                )
        if set(added) != expected or not expected or set(payload) - set(current):
            raise ValueError(
                "Initialization may add only the complete declared depth skip/detail/context modules"
            )
        payload = {**payload, **{key: current[key] for key in added}}
    # load_state_dict(strict=True) checks keys/shapes, but silently casts dtypes.
    # Validate the ENTIRE payload before mutating any parameter or persistent
    # buffer, including same-architecture continuations with no new modules.
    missing, unexpected = set(current) - set(payload), set(payload) - set(current)
    if missing or unexpected:
        raise ValueError(
            f"Source tensor keys differ: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    import torch

    inventory = []
    for key, expected in current.items():
        tensor = payload[key]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != expected.shape
            or tensor.dtype != expected.dtype
            or tensor.layout != expected.layout
        ):
            raise ValueError(f"Source tensor shape/dtype/layout differs: {key}")
        inventory.append(
            [key, list(tensor.shape), str(tensor.dtype), str(tensor.layout)]
        )
    model.load_state_dict(payload, strict=True)
    persistent_buffers = set(dict(model.named_buffers())) & set(current)
    return dict(
        tensor_validation=dict(
            policy="exact_keys_shapes_dtypes_layouts_and_persistent_buffers",
            tensors=len(current),
            persistent_buffers=len(persistent_buffers),
            initialized_tensors=added,
            inventory_sha256=hashlib.sha256(
                json.dumps(inventory, sort_keys=True).encode()
            ).hexdigest(),
        ),
        kind="trained_checkpoint",
        step=state["step"],
        sha256=pointer["sha256"],
        contract_sha256=digest,
        training_manifest_sha256=contract.get("manifest_sha256"),
        training_source=state.get("source_tree"),
        training_config=contract["train"],
        training_data={
            key: contract.get(key) for key in ("views", "view_counts", "resolution")
        },
        **({"new_initialized_tensors": added} if added else {}),
        **(
            {"scene_parallel_transition": topology_transition}
            if topology_transition
            else {}
        ),
        **(
            {"module_ablation_transition": ablation_transition}
            if ablation_transition
            else {}
        ),
        **({"training_contract": contract} if include_training_contract else {}),
    )
