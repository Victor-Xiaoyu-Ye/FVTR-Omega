"""Bound derived ScanNet++ records without changing their JSON contents."""

import hashlib
import json
import os
import uuid
from pathlib import Path

# Match both descriptor validation and bounded reads in data/scannetpp.py.
RECORD_LIMIT = 8 * 1024**2


def write_four_view_record(path, record):
    """Keep legacy bytes when possible; compact large records before publishing."""
    # atomic_json uses text-mode newlines; preserve its small-record byte format.
    raw = (
        json.dumps(record, indent=2, ensure_ascii=False)
        .replace("\n", os.linesep)
        .encode("utf-8")
    )
    pretty_bytes = len(raw)
    if pretty_bytes > RECORD_LIMIT:
        raw = json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        details = {
            "scene_id": record["id"],
            "pretty_bytes": pretty_bytes,
            "compact_bytes": len(raw),
            "limit_bytes": RECORD_LIMIT,
            "frames": len(record["frames"]),
            "windows": len(record["training_windows"]),
        }
        if len(raw) > RECORD_LIMIT:
            raise ValueError(
                f"Four-view scene record exceeds reader bound after compaction: {details}"
            )
        print(
            json.dumps({"event": "four_view_record_compacted", **details}), flush=True
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial." + uuid.uuid4().hex)
    try:
        temporary.write_bytes(raw)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"record_sha256": hashlib.sha256(raw).hexdigest(), "record_bytes": len(raw)}
