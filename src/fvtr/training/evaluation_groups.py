"""Optional pinned scene groups for diagnostics; never changes sampled windows."""

import json
from pathlib import Path

from fvtr.io.artifacts import sha256


def load_groups(config, dataset):
    spec = config.get("scene_groups")
    if not spec:
        return {}, None
    digest = sha256(spec["path"])
    if digest != spec["sha256"]:
        raise ValueError("Evaluation scene group SHA256 differs")
    data = json.loads(Path(spec["path"]).read_text(encoding="utf-8"))
    if data["window_sha256"] != dataset.window_fingerprint:
        raise ValueError("Scene groups refer to different evaluation windows")
    groups = data["groups"]
    ids = [scene for rows in groups.values() for scene in rows]
    if len(ids) != len(set(ids)) or any(
        not name.isidentifier() or not rows for name, rows in groups.items()
    ):
        raise ValueError("Evaluation groups must be nonempty and disjoint")
    expected = {w["scene_id"] for w in dataset.windows}
    if set(ids) != expected:
        raise ValueError("Evaluation groups must cover the exact validation scenes")
    return {name: set(rows) for name, rows in groups.items()}, digest
