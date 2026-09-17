"""Checksummed adapter-only warm starts; never restore optimizer or RNG here."""

import json
from pathlib import Path

from safetensors.torch import load_file

from fvtr.io.artifacts import sha256


def adapter_metadata(path, model_config, checkpoint_hashes=None):
    path = Path(path)
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("schema") != "fvtr-adapter-init-v1":
        raise ValueError("Unsupported adapter initialization")
    name = meta["weights"]
    if Path(name).name != name or "/" in name or "\\" in name or ":" in name:
        raise ValueError("Adapter weights must be a sibling file")
    weights = path.parent / name
    if sha256(weights) != meta["sha256"]:
        raise ValueError("Adapter SHA256 mismatch")
    for key in ("encoder", "omega"):
        actual = (
            checkpoint_hashes[f"{key}_sha256"]
            if checkpoint_hashes
            else sha256(model_config[f"{key}_checkpoint"])
        )
        if actual != meta[f"{key}_sha256"]:
            raise ValueError(f"Adapter was trained with different {key} weights")
    return meta, weights


def initialize_adapter(model, metadata_path, model_config, checkpoint_hashes=None):
    meta, path = adapter_metadata(metadata_path, model_config, checkpoint_hashes)
    model.adapter.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return meta
