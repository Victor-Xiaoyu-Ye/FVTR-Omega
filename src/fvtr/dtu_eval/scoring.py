"""Versioned resumable CPU scoring, with pose/surface coverage kept separate."""

import json
import time
from pathlib import Path

import numpy as np

from fvtr.io.artifacts import atomic_json, sha256, stage_checked
from fvtr.io.storage import join

from .metrics import score as score_scene
from .protocol import SCENES
from .reports import publish_file, read_pair

SCORING_SCHEMA = "fvtr-dtu-scoring-v2"


def evidence_prefix(model, views, identity):
    return f"evidence/scoring-v2/{model}_{views}v/{identity}"


def valid_worker(directory, identity, expected):
    path = Path(directory) / "result.json"
    if not path.exists():
        return False
    value = json.loads(path.read_text())
    if value.get("identity") != identity or value.get("status") not in (
        "complete",
        "capacity_limit",
    ):
        return False
    if sorted(row["scene"] for row in value["rows"]) != sorted(expected):
        raise ValueError("DTU worker scene coverage differs")
    for row in value["rows"]:
        if row["status"] == "complete":
            if Path(row["path"]).name != row["path"]:
                raise ValueError("DTU prediction path must be a local filename")
            target = Path(directory) / row["path"]
            if not target.is_file() or sha256(target) != row["sha256"]:
                return False
        elif row["status"] != "capacity_limit":
            return False
    return True


def seal_worker(storage, roots, directory, worker, prefix, emit):
    """Archive all replica predictions before any potentially expensive scoring."""
    artifacts = {}
    for row in worker["rows"]:
        if row["status"] == "complete":
            path = Path(directory) / row["path"]
            if sha256(path) != row["sha256"]:
                raise ValueError("DTU prediction changed before publication")
            relative = f"artifacts/{worker['identity']}/{row['sha256']}/prediction.npz"
            artifacts[row["scene"]] = publish_file(storage, roots, path, relative)
    receipt = {"schema": SCORING_SCHEMA, "worker": worker, "artifacts": artifacts}
    emit(prefix + "/predictions.json", receipt)
    return artifacts


def restore_worker(storage, roots, directory, prefix, identity, expected):
    receipt = read_pair(storage, roots, prefix + "/predictions.json")
    if receipt is None:
        return False
    if (
        receipt.get("schema") != SCORING_SCHEMA
        or receipt["worker"].get("identity") != identity
    ):
        raise ValueError("DTU archived prediction identity differs")
    worker = receipt["worker"]
    if sorted(r["scene"] for r in worker["rows"]) != sorted(expected):
        raise ValueError("DTU archived prediction coverage differs")
    directory = Path(directory)
    for row in worker["rows"]:
        if row["status"] != "complete":
            continue
        if Path(row["path"]).name != row["path"]:
            raise ValueError("Invalid archived DTU prediction filename")
        copies = receipt["artifacts"][row["scene"]]
        if len(copies) != 2 or any(c["sha256"] != row["sha256"] for c in copies):
            raise ValueError("Invalid DTU prediction SHA publication receipt")
        stage_checked(
            storage, directory / row["path"], [c["uri"] for c in copies], row["sha256"]
        )
    atomic_json(directory / "result.json", worker)
    return valid_worker(directory, identity, expected)


def score_row(
    row, directory, record, assets, vendor, identity, artifacts, prefix, emit, roots
):
    directory = Path(directory)
    path = directory / row["path"]
    if sha256(path) != row["sha256"]:
        raise ValueError("DTU prediction changed before scoring")
    relative = prefix + f"/scenes/{row['scene']}.json"
    previous_path = directory / f"{row['scene']}.metrics-v2.json"
    previous = read_pair(assets.storage, roots, relative)
    if previous is None and previous_path.exists():
        previous = json.loads(previous_path.read_text())
    if previous and (
        previous.get("identity") != identity
        or previous.get("prediction_sha256") != row["sha256"]
        or previous.get("schema") != SCORING_SCHEMA
    ):
        raise ValueError("DTU previous scene metric identity differs")
    preview_dir = directory / f"preview_{row['scene']}"
    preview_dir.mkdir(parents=True, exist_ok=True)

    def persist(metrics, *, previews_complete=False, preview_manifest=None):
        result = {
            **row,
            "status": {
                "complete": "complete",
                "pending": "surface_pending",
                "not_evaluable": "surface_not_evaluable",
            }[metrics["surface_status"]],
            "metrics": metrics,
            "artifacts": {"prediction": artifacts},
        }
        value = {
            "schema": SCORING_SCHEMA,
            "identity": identity,
            "prediction_sha256": row["sha256"],
            "metrics_complete": metrics["surface_status"] != "pending",
            "previews_complete": previews_complete,
            "publication_complete": False,
            "preview_manifest": preview_manifest,
            "row": result,
        }
        atomic_json(previous_path, value)
        emit(relative, value)
        return value

    ready_previews = False
    if previous and previous.get("previews_complete"):
        ready_previews = restore_previews(
            previous, preview_dir, assets.storage, roots, identity, row["sha256"]
        )
    if ready_previews:
        value = previous
        value["row"]["artifacts"] = {"prediction": artifacts}
    else:
        print(f"DTU CPU scoring: {row['scene']}", flush=True)
        started = time.monotonic()
        options = {}
        if previous and previous.get("metrics_complete"):
            options["cached_metrics"] = previous["row"]["metrics"]
        with np.load(path, allow_pickle=False) as prediction:
            metrics = score_scene(
                prediction,
                record,
                assets,
                vendor,
                preview_dir,
                progress=persist,
                **options,
            )
        metrics["score_elapsed_seconds"] = time.monotonic() - started
        inventory = {
            file.name: {"sha256": sha256(file), "bytes": file.stat().st_size}
            for file in sorted(preview_dir.glob("*"))
        }
        value = persist(metrics, previews_complete=True, preview_manifest=inventory)
    # Always verify/publish into the CURRENT two roots, including a new platform
    # output allocation. Historical publication is not evidence of this copy.
    value["publication_complete"] = False
    atomic_json(previous_path, value)
    for name in value["preview_manifest"]:
        file = preview_dir / name
        value["row"]["artifacts"][name] = publish_file(
            assets.storage, roots, file, f"artifacts/{identity}/{row['sha256']}/" + name
        )
    value["publication_complete"] = True
    atomic_json(previous_path, value)
    emit(relative, value)
    return value["row"]


def restore_previews(previous, directory, storage, roots, identity, prediction_sha):
    inventory = previous.get("preview_manifest")
    if inventory is None:
        return False
    for name, expected in inventory.items():
        if Path(name).name != name:
            raise ValueError("Invalid DTU preview filename")
        path = directory / name
        if (
            path.is_file()
            and sha256(path) == expected["sha256"]
            and path.stat().st_size == expected["bytes"]
        ):
            continue
        candidates = [
            join(root, f"artifacts/{identity}/{prediction_sha}/{name}")
            for root in roots
        ]
        available = [uri for uri in candidates if storage.object_size(uri) is not None]
        if not available:
            # Interrupted before this preview was archived. Recreate previews
            # from the sealed prediction while reusing completed surface metrics.
            return False
        stage_checked(storage, path, available, expected["sha256"])
        if path.stat().st_size != expected["bytes"]:
            raise ValueError("DTU preview size differs")
    return True


def aggregate(rows):
    if sorted(r["scene"] for r in rows) != sorted(SCENES):
        raise ValueError("DTU requires exact 22-scan coverage")
    surface = [r for r in rows if r["status"] == "complete"]
    pose = [
        r
        for r in rows
        if all(
            isinstance(r.get("metrics", {}).get(k), (int, float))
            and np.isfinite(r["metrics"][k])
            for k in (
                "camera_relative_rotation_deg",
                "camera_translation_direction_deg",
            )
        )
    ]

    def mean(group, names):
        if len(group) != len(SCENES):
            return None
        result = {
            key: float(np.mean([r["metrics"][key] for r in group])) for key in names
        }
        if not all(np.isfinite(v) for v in result.values()):
            raise ValueError("Nonfinite DTU aggregate")
        return result

    surface_keys = (
        [
            k
            for k in surface[0]["metrics"]
            if k.startswith("surface_")
            and isinstance(surface[0]["metrics"][k], (int, float))
        ]
        if surface
        else []
    )
    pose_keys = (
        [k for k in pose[0]["metrics"] if k.startswith(("camera_", "pose_auc_"))]
        if pose
        else []
    )
    return {
        "status": "complete" if len(surface) == len(SCENES) else "incomplete_surface",
        "scans_complete": len(surface),
        "surface_scans_complete": len(surface),
        "pose_scans_complete": len(pose),
        "scans_total": len(SCENES),
        "summary": mean(surface, surface_keys),
        "pose_summary": mean(pose, pose_keys),
    }
