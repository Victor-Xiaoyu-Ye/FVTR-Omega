"""Replay archived evaluation identities without rebuilding or inventing windows."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.storage import Storage

from .study import BASE_HASHES, CHECKPOINT_SHA, input_spec

SCHEMA = "fvtr-archived-baseline-windows-v1"
PARENT_MANIFEST_SHA256 = (
    "04ac77ef6fc85f3342bb8a1a09bf4d8cda8e9602d5da509649c3bb6cc5720711"
)


def _path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Archived bundle path escapes its root")
    return path


def archived_rows(cell, views, model):
    if cell.get("status") != "complete":
        raise ValueError("Only complete archived measurements can recover windows")
    replicas = cell["replicas"]
    if sorted(r["replica"] for r in replicas) != list(range(8)):
        raise ValueError("Archived evidence requires eight distinct replicas")
    expected_model = CHECKPOINT_SHA if model == "ours" else BASE_HASHES["omega_sha256"]
    expected_window = input_spec(views)["files"][
        f"manifests/scannetpp_eval_{views}v.json"
    ]
    rows = []
    for replica in replicas:
        if any(
            replica.get(key) != value
            for key, value in {
                "status": "complete",
                "model": model,
                "views": views,
                "content_hw": [1168, 1752],
                "window_sha256": expected_window,
                "model_identity": expected_model,
            }.items()
        ):
            raise ValueError(
                "Archived model/window identity differs from the reviewed matrix"
            )
        if [row["sample_index"] for row in replica["rows"]] != list(
            range(replica["replica"], 48, 8)
        ):
            raise ValueError("Archived samples are missing, reordered or duplicated")
        rows.extend(
            {key: row[key] for key in ("sample_index", "scene_id", "frame_ids")}
            for row in replica["rows"]
        )
    rows.sort(key=lambda row: row["sample_index"])
    if [row["sample_index"] for row in rows] != list(range(48)):
        raise ValueError("Expected all 48 archived sample indices")
    if sorted(Counter(row["scene_id"] for row in rows).values()) != [4] * 12:
        raise ValueError("Expected twelve scenes with four windows each")
    if any(
        len(row["frame_ids"]) != views or len(set(row["frame_ids"])) != views
        for row in rows
    ):
        raise ValueError("Archived frame count or uniqueness differs")
    return rows, expected_window


def export_windows(sealed_manifest, archived_run, output, views=(1, 2, 4, 8, 16)):
    """Export only consumed records and exact identities jointly witnessed by two models."""
    manifest_path = Path(sealed_manifest).resolve()
    if sha256(manifest_path) != PARENT_MANIFEST_SHA256:
        raise ValueError("Four-view source manifest differs from the reviewed snapshot")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenes = {s["id"]: s for s in manifest["scenes"]}
    if len(scenes) != len(manifest["scenes"]):
        raise ValueError("Duplicate scene descriptor")
    out, archive = Path(output).resolve(), Path(archived_run).resolve()
    out.mkdir(parents=True, exist_ok=True)
    files, windows, selected = {}, {}, set()
    for count in views:
        source_rows, proofs = [], []
        for model in ("ours", "omega"):
            cell_path = archive / "cells" / f"r1752x1168_{count}v_{model}" / "cell.json"
            cell = json.loads(cell_path.read_text(encoding="utf-8"))
            rows, original_sha = archived_rows(cell, count, model)
            source_rows.append(rows)
            relative = f"provenance/{count}v_{model}.json"
            _path(out, relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cell_path, _path(out, relative))
            files[relative] = sha256(cell_path)
            proofs.append({"model": model, "file": relative, "sha256": files[relative]})
        if source_rows[0] != source_rows[1]:
            raise ValueError("Omega and ours disagree on archived evaluation windows")
        rows = source_rows[0]
        for row in rows:
            descriptor = scenes.get(row["scene_id"], {})
            if descriptor.get("split") != "val":
                raise ValueError(
                    "Archived window refers to a missing or non-validation scene"
                )
            if not set(row["frame_ids"]).issubset(descriptor["frames"]):
                raise ValueError("Archived frame is absent from the sealed scene")
            selected.add(row["scene_id"])
        relative = f"windows/{count}v.json"
        atomic_json(
            _path(out, relative),
            {
                "schema": SCHEMA,
                "recovery": "archived_rows_recovery",
                "views": count,
                "original_window_sha256": original_sha,
                "windows": rows,
                "evidence": proofs,
                "resolution": [1216, 1792],
                "content_resolution": [1168, 1752],
            },
        )
        files[relative] = sha256(_path(out, relative))
        windows[str(count)] = relative
    records = {}
    for scene_id in sorted(selected):
        descriptor = scenes[scene_id]
        if descriptor["record_path"] != f"records/{scene_id}.json":
            raise ValueError("Invalid source scene record path")
        source = _path(manifest_path.parent, descriptor["record_path"])
        if sha256(source) != descriptor["record_sha256"]:
            raise ValueError("Sealed scene record SHA256 differs")
        record = json.loads(source.read_text(encoding="utf-8"))
        if (
            record["id"] != scene_id
            or record["split"] != "val"
            or record["frames"] != descriptor["frames"]
        ):
            raise ValueError("Record scene/split/frame identity differs")
        relative = f"records/{scene_id}.json"
        _path(out, relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, _path(out, relative))
        files[relative] = descriptor["record_sha256"]
        records[scene_id] = relative
    bundle = {
        "schema": SCHEMA,
        "recovery": "archived_rows_recovery",
        "parent_manifest_sha256": PARENT_MANIFEST_SHA256,
        "original_roots": manifest["roots"],
        "records": records,
        "windows": windows,
        "files": files,
        "geometry_audit_rerun": False,
    }
    atomic_json(out / "bundle.json", bundle)
    return {
        "directory": str(out),
        "sha256": sha256(out / "bundle.json"),
        "files": len(files),
    }


class ArchivedScanNetWindows:
    """Read only fixed archived windows; bucket relocation retains every payload SHA."""

    def __init__(self, bundle, views, source_root, backend="auto", *, expected_sha256):
        root = Path(bundle).resolve()
        if sha256(root / "bundle.json") != expected_sha256:
            raise ValueError("Recovered data bundle SHA256 differs")
        receipt = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
        if (
            receipt["schema"] != SCHEMA
            or receipt["parent_manifest_sha256"] != PARENT_MANIFEST_SHA256
        ):
            raise ValueError("Recovered data provenance differs")
        for name, expected in receipt["files"].items():
            if sha256(_path(root, name)) != expected:
                raise ValueError(f"Recovered payload SHA256 differs: {name}")
        window_path = receipt["windows"][str(views)]
        window = json.loads(_path(root, window_path).read_text(encoding="utf-8"))
        proofs = []
        for evidence in window["evidence"]:
            cell = json.loads(_path(root, evidence["file"]).read_text(encoding="utf-8"))
            rows, original_sha = archived_rows(cell, views, evidence["model"])
            if (
                rows != window["windows"]
                or original_sha != window["original_window_sha256"]
            ):
                raise ValueError("Recovered windows differ from archived evidence")
            proofs.append(evidence["model"])
        if sorted(proofs) != ["omega", "ours"]:
            raise ValueError("Both independent model witnesses are required")
        self.rows, self.views = window["windows"], views
        self.records = {
            name: json.loads(_path(root, path).read_text(encoding="utf-8"))
            for name, path in receipt["records"].items()
        }
        for row in self.rows:
            record = self.records[row["scene_id"]]
            if record["id"] != row["scene_id"] or record["split"] != "val":
                raise ValueError("Only sealed validation scenes are allowed")
            for frame_id in row["frame_ids"]:
                if (
                    frame_id not in record["frames"]
                    or frame_id not in record["payload_sha256"]
                ):
                    raise ValueError("Recovered frame is absent from sealed record")
        self.storage = Storage(backend)
        self.roots = {"source_root": source_root.rstrip("/")}
        self.window_fingerprint = receipt["files"][window_path]
        self.original_window_sha256 = window["original_window_sha256"]
        self.recovery = "archived_rows_recovery"
        self.bundle_sha256 = expected_sha256
        self.window_identity_sha256 = hashlib.sha256(
            json.dumps(self.rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.identity = {
            "recovery": self.recovery,
            "bundle_sha256": self.bundle_sha256,
            "window_sha256": self.window_fingerprint,
            "original_window_sha256": self.original_window_sha256,
            "ordered_window_identity_sha256": self.window_identity_sha256,
            "source_root": self.roots["source_root"],
            "payload_validation": "original_sealed_per_frame_sha256",
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import numpy as np
        import torch

        from fvtr.data.scannetpp import SUPERVISION, load_frame, transform_frame

        row = self.rows[index]
        scene = self.records[row["scene_id"]]
        loaded = []
        for frame_id in row["frame_ids"]:
            frame = load_frame(
                self.storage,
                self.roots,
                row["scene_id"],
                scene["frame_entries"][frame_id],
                scene["payload_sha256"][frame_id],
            )
            if frame["valid"].mean() < 0.1:
                raise ValueError(
                    "Fixed archived frame has insufficient native valid geometry"
                )
            loaded.append(transform_frame(frame))
        return {
            "images": torch.from_numpy(np.stack([f["rgb"] for f in loaded]))
            .permute(0, 3, 1, 2)
            .float()
            / 255,
            "depth": torch.from_numpy(np.stack([f["depth"] for f in loaded])),
            "valid": torch.from_numpy(np.stack([f["valid"] for f in loaded])),
            "intrinsics": torch.from_numpy(np.stack([f["intrinsics"] for f in loaded])),
            "camera_to_world": torch.from_numpy(
                np.stack([f["camera_to_world"] for f in loaded])
            ),
            "scene_id": row["scene_id"],
            "frame_ids": row["frame_ids"],
            "frame_indices": torch.tensor(
                [scene["source_indices"][f] for f in row["frame_ids"]]
            ),
            "reference_index": 0,
            "sample_index": row["sample_index"],
            "bytes_read": sum(f["bytes_read"] for f in loaded),
            "content_rect": torch.tensor([24, 20, 1168, 1752]),
            "supervision": SUPERVISION,
        }
