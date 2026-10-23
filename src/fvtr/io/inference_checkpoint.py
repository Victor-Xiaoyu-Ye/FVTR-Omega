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


def load_inference_weights(model, model_config, receipt, base_hashes):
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
    if contract["model"] != requested:
        raise ValueError("Evaluation model configuration differs from trained model")
    for key, value in base_hashes.items():
        if contract.get(key) != value:
            raise ValueError(f"Inference base weight mismatch: {key}")
    model.load_state_dict(state["model"], strict=True)
    return dict(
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
    )
