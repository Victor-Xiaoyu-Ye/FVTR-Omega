"""Strict own-arm final inference through the matched paper geometry protocol."""

import copy
import json
import os
from pathlib import Path

import yaml

from fvtr.data.scannetpp import data_transform_spec, data_transform_sha256
from fvtr.experiments.ablation_v19 import ARMS, PARENT_SHA, PARENT_STEP, STEPS
from fvtr.io.artifacts import sha256, validate_checkpoint_pointer
from fvtr.io.inference_checkpoint import load_inference_weights
from fvtr.models import build_model
from fvtr.models.module_ablation import validate_policy
from fvtr.training.longrun import source_fingerprint

from .study import BASE_HASHES, MODEL_POLICY, digest, input_spec


def validate_training_config(cfg):
    """Reject changing a full checkpoint's policy only for measurement."""
    model = {k: v for k, v in cfg["model"].items() if not k.endswith("_checkpoint")}
    intervention = model.get("module_ablation")
    mode = validate_policy(intervention)
    if mode not in ARMS or model != dict(MODEL_POLICY, module_ablation=intervention):
        raise ValueError(
            "Measurement requires an explicit, complete retrained ablation policy"
        )
    data, train, initialization = cfg["data"], cfg["train"], cfg["initialization"]
    if (
        data.get("dataset") != "scannetpp"
        or data.get("views") != 16
        or data.get("resolution") != [1216, 1792]
        or data.get("content_resolution") != [1168, 1752]
        or data.get("window_policy") != "covisible16_connected_v1"
        or train.get("steps") != STEPS
        or initialization.get("expected_source_sha256") != PARENT_SHA
        or initialization.get("expected_source_step") != PARENT_STEP
    ):
        raise ValueError(
            "Ablation measurement requires the matched native16/common-parent training"
        )
    return model, mode


def validate_trained_contract(cfg, verified):
    model, mode = validate_training_config(cfg)
    contract = verified["training_contract"]
    parent = contract.get("initialization", {}).get("source_pointer", {})
    transform = data_transform_spec()
    expected = {
        "schema": "fvtr-training-v12",
        "module_ablation_version": 1,
        "model": model,
        "train": cfg["train"],
        "views": 16,
        "resolution": [1216, 1792],
        "data_transform": transform,
        "data_transform_sha256": data_transform_sha256(transform),
        "dataset": "scannetpp",
        "world_size": 64,
        "manifest_sha256": input_spec(16)["files"]["manifests/scannetpp.json"],
    }
    for name, value in expected.items():
        if contract.get(name) != value:
            raise ValueError(f"Trained ablation contract differs: {name}")
    if parent.get("sha256") != PARENT_SHA or parent.get("step") != PARENT_STEP:
        raise ValueError(
            "Trained ablation did not initialize from the common joint4 parent"
        )
    if (
        contract.get("evaluation", {}).get("window_sha256")
        != input_spec(16)["files"]["manifests/scannetpp_eval_16v.json"]
    ):
        raise ValueError("Trained ablation fixed validation windows differ")
    if contract.get("longrun", {}).get("scientific_source") != source_fingerprint(
        scientific_only=True
    ):
        raise ValueError(
            "Ablation scientific implementation differs from trained source"
        )
    source = verified.get("training_source")
    if (
        not isinstance(source, dict)
        or source.get("version") != 1
        or type(source.get("files")) is not int
        or source["files"] < 1
        or not isinstance(source.get("sha256"), str)
        or len(source["sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in source["sha256"])
    ):
        raise ValueError("Trained ablation lacks its scientific source receipt")
    return {
        "model_identity": verified["sha256"],
        "module_ablation_mode": mode,
        "training_contract_sha256": verified["contract_sha256"],
        "training_parent_sha256": PARENT_SHA,
        "training_source_tree": source,
        "training_config_sha256": digest({"model": model, "train": cfg["train"]}),
    }


def load_ablation_model(training_config, source_receipt, deps):
    text = os.path.expandvars(Path(training_config).read_text(encoding="utf-8"))
    if "${" in text:
        raise ValueError("Unresolved variable in trained ablation configuration")
    cfg = yaml.safe_load(text)
    validate_training_config(cfg)
    receipt = json.loads(Path(source_receipt).read_text(encoding="utf-8"))
    if (
        receipt.get("schema") != "fvtr-inference-source-v1"
        or receipt.get("alias") != "final"
    ):
        raise ValueError("Ablation measurement requires a freshly staged final receipt")
    pointer = validate_checkpoint_pointer(
        receipt["pointer"], receipt["pointer"].get("contract_sha256")
    )
    if pointer["step"] != STEPS:
        raise ValueError(
            "Ablation measurement requires the completed final4096 checkpoint"
        )
    model_config = copy.deepcopy(cfg["model"])
    base = Path(deps) / "checkpoints"
    model_config.update(
        encoder_checkpoint=str(base / "fastvithd_apple.safetensors"),
        omega_checkpoint=str(base / "vggt_omega_1b_416_reproduce.pt"),
    )
    hashes = {
        name.removesuffix("_checkpoint") + "_sha256": sha256(path)
        for name, path in model_config.items()
        if name.endswith("_checkpoint")
    }
    if hashes != BASE_HASHES:
        raise ValueError("Ablation base weights differ from the matched paper protocol")
    model = build_model(model_config)
    verified = load_inference_weights(
        model, model_config, receipt, hashes, include_training_contract=True
    )
    # No initialization/topology/ablation bridge: every trained tensor and the
    # intervention policy must match exactly before any device inference.
    return model, validate_trained_contract(cfg, verified)


def run_ablation_replica(args):
    from .runner import run_replica

    if (
        args.model != "ours"
        or args.content_hw != [1168, 1752]
        or args.views not in (1, 2, 4, 8, 16)
        or args.replicas != 8
        or not 0 <= args.replica < 8
        or int(os.environ.get("WORLD_SIZE", "1")) != 1
    ):
        raise ValueError(
            "Matched ablation inference requires eight independent native-resolution replicas"
        )
    identity = {}

    def loader(arguments):
        model, verified = load_ablation_model(
            arguments.training_config, arguments.source_receipt, arguments.deps
        )
        identity.update(verified)
        return model

    return run_replica(args, model_loader=loader, identity_callback=lambda *_: identity)
