"""Small declarative config overlays; no executable interpolation or eval."""

import copy
import os
from pathlib import Path
import yaml


def merge(base, update):
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def load_config(path, overrides=(), _seen=()):
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError("Configuration inheritance cycle")
    current = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = current.pop("extends", None)
    cfg = (
        merge(load_config(path.parent / parent, _seen=(*_seen, path)), current)
        if parent
        else current
    )
    for override in overrides:
        key, separator, text = override.partition("=")
        if not separator or not key:
            raise ValueError("Overrides must be dotted.key=YAML-value")
        value = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            value = value.setdefault(part, {})
        value[parts[-1]] = yaml.safe_load(text)

    def expand(value):
        if isinstance(value, str):
            value = os.path.expandvars(value)
            if "${" in value:
                raise ValueError("Unresolved environment variable in configuration")
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        return value

    # Expand only after the full overlay has been assembled.
    return expand(cfg) if not _seen else cfg
