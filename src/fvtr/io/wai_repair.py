"""Repair declared WAI DL3DV payloads without changing metadata or training splits."""

import hashlib
import io
import json
import pickle
import time
from pathlib import Path, PurePosixPath

from .artifacts import atomic_json
from .storage import join

REQUIRED = ("image", "mvsanywhere_depth", "mvsanywhere_depth_confidence", "moge2_mask")


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Executable pickle globals are forbidden")

    def persistent_load(self, pid):
        raise ValueError("External pickle references are forbidden")


def safe_relative(value, single=False):
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or ":" in value
        or any(c in value for c in '?#<>|*"')
        or any(ord(c) < 32 for c in value)
        or value.startswith("/")
        or any(part in ("", ".", "..") for part in value.split("/"))
        or (single and len(PurePosixPath(value).parts) != 1)
    ):
        raise ValueError(f"Unsafe WAI relative path: {value!r}")
    return value


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_index(storage, root, expected_sha256):
    raw = storage.read_bytes(join(root, "sequence_list.pkl"), 4 * 1024**2)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("WAI sequence index SHA256 differs from the pinned recipe")
    names = DataOnlyUnpickler(io.BytesIO(raw)).load()
    if not isinstance(names, list) or not names:
        raise ValueError("WAI sequence index must be a nonempty list")
    names = [safe_relative(name, single=True) for name in names]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate scene in WAI sequence index")
    return sorted(names)


def payload_paths(meta, scene):
    if (
        meta.get("scene_name") != scene
        or meta.get("dataset_name", "").lower() != "dl3dv"
    ):
        raise ValueError("Scene metadata identity does not match DL3DV catalog")
    frames = meta.get("frames", [])
    if not frames or len({f["frame_name"] for f in frames}) != len(frames):
        raise ValueError("Empty or duplicate frame identities")
    fields = set()

    def visit(value):
        for item in value.values():
            if not isinstance(item, dict):
                raise ValueError("Invalid WAI frame modality")
            if "frame_key" in item:
                fields.add(item["frame_key"])
            else:
                visit(item)

    visit(meta.get("frame_modalities", {}))
    if not set(REQUIRED) <= fields:
        raise ValueError("Missing required DL3DV supervision fields")
    paths = set()
    for frame in frames:
        if any(key not in frame for key in fields):
            raise ValueError(f"Incomplete modality fields for {frame['frame_name']}")
        paths.update(safe_relative(frame[key]) for key in fields)
    covis = (
        meta.get("scene_modalities", {})
        .get("pairwise_covisibility", {})
        .get("scene_key")
    )
    if not covis:
        raise ValueError("Missing pairwise covisibility metadata")
    paths.add(safe_relative(covis))
    return sorted(paths)


def repair_scene(
    storage, source, target, scene, output, *, apply=False, verify_existing=False
):
    """One scene per shard; repeat checks on restart instead of trusting receipts."""
    safe_relative(scene, single=True)
    output = Path(output) / scene
    output.mkdir(parents=True, exist_ok=True)
    source, target = join(source, scene), join(target, scene)
    report = dict(
        scene=scene,
        source=source,
        target=target,
        apply=apply,
        verify_existing=verify_existing,
        status="checking",
        objects=0,
        copied=0,
        verified_existing=0,
        present_unverified=0,
        missing=0,
        fully_checksummed=False,
    )
    atomic_json(output / "status.json", report)
    try:
        src_meta = json.loads(
            storage.read_bytes(join(source, "scene_meta.json"), 32 * 1024**2)
        )
        dst_meta = json.loads(
            storage.read_bytes(join(target, "scene_meta.json"), 32 * 1024**2)
        )
        if src_meta != dst_meta:
            raise ValueError(
                "Source and destination scene metadata differ; refusing repair"
            )
        report["metadata_sha256"] = fingerprint(src_meta)
        paths = payload_paths(src_meta, scene)
        # LIST once per scene, avoiding one HEAD per existing file during planning.
        inventories = []
        for root in (source, target):
            inventories.append(
                {
                    r["uri"][len(root.rstrip("/")) + 1 :]: r["size"]
                    for r in storage.list(root, delimiter="")
                    if not r["directory"] and not r["uri"].endswith("/")
                }
            )
        src_files, dst_files = inventories
        absent = [p for p in paths if p not in src_files or src_files[p] == 0]
        if absent:
            raise ValueError(f"Source missing/empty declared objects: {absent[:8]}")
        report["objects"] = len(paths)
        with (output / "objects.jsonl").open("w", encoding="utf-8") as ledger:
            for index, path in enumerate(paths):
                src, dst = join(source, path), join(target, path)
                row = dict(path=path)
                size = dst_files.get(path)
                if path in dst_files and size is None and (apply or verify_existing):
                    # MoXing LIST omits sizes; distinguish empty payloads before
                    # deciding to verify or repair them.
                    size = storage.object_size(dst)
                present = path in dst_files and size != 0
                if (apply or verify_existing) and size is None:
                    present = False
                if present and not verify_existing:
                    row["status"] = "present_unverified"
                    report["present_unverified"] += 1
                elif present:
                    expected = storage.checksum(src)
                    if storage.checksum(dst) != expected:
                        raise IOError(
                            f"Existing object differs from source: {path}; not overwritten"
                        )
                    row.update(status="verified_existing", **expected)
                    report["verified_existing"] += 1
                elif not apply:
                    row["status"] = "missing"
                    report["missing"] += 1
                else:
                    # Do not overwrite a nonempty file created since the listing.
                    expected = storage.checksum(src)
                    if storage.object_size(dst) not in (None, 0):
                        if storage.checksum(dst) != expected:
                            raise IOError(f"Concurrent destination differs: {path}")
                        row.update(status="verified_existing", **expected)
                        report["verified_existing"] += 1
                    else:
                        storage.copy(src, dst)
                        if storage.checksum(dst) != expected:
                            raise IOError(f"Copied object SHA256 mismatch: {path}")
                        row.update(status="copied_verified", **expected)
                        report["copied"] += 1
                ledger.write(json.dumps(row) + "\n")
                if index % 100 == 0:
                    ledger.flush()
                    atomic_json(output / "status.json", report)
        for root in (source, target):
            current = json.loads(
                storage.read_bytes(join(root, "scene_meta.json"), 32 * 1024**2)
            )
            if fingerprint(current) != report["metadata_sha256"]:
                raise ValueError("Scene metadata changed during repair")
        report["status"] = "planned" if not apply else "payloads_present"
        report["fully_checksummed"] = apply and report["present_unverified"] == 0
    except Exception as error:
        report.update(status="failed", error=str(error))
    report["unix_time"] = time.time()
    atomic_json(output / "status.json", report)
    return report
