"""Verify derived records against the pinned parent and exact cached window plan."""

import hashlib
import json
import time
from pathlib import Path

from .artifacts import sha256
from .dependencies import read_bundle, verify_local
from .experiment import fingerprint
from .scannet_records import RECORD_LIMIT


class PreparedRecords:
    def __init__(self, source, recipe, windows):
        self.source = Path(source)
        self.windows = windows
        if sha256(self.source / "manifests/scannetpp.json") != recipe[
            "parent_manifest_sha256"
        ] or (sha256(self.source / "bundle.json") != recipe["parent_bundle_sha256"]):
            raise ValueError("Prepared record parent differs from the pinned recipe")
        self.manifest = json.loads(
            (self.source / "manifests/scannetpp.json").read_text(encoding="utf-8")
        )
        self.recipe = recipe
        self.descriptors = {row["id"]: row for row in self.manifest["scenes"]}
        if len(self.descriptors) != len(self.manifest["scenes"]) or (
            list(self.descriptors) != recipe["scene_ids"]
            or set(windows) != set(self.descriptors)
        ):
            raise ValueError("Prepared record/window plan scene coverage differs")

    def validate_manifest(self, manifest):
        descriptors = manifest["scenes"]
        names = [row["id"] for row in descriptors]
        if names != sorted(set(names)) or not set(names).issubset(self.descriptors):
            raise ValueError("Prepared manifest scene order/coverage differs")
        expected = dict(
            self.manifest,
            scenes=descriptors,
            window_policy=self.recipe["window_policy"],
            parent_manifest_sha256=self.recipe["parent_manifest_sha256"],
        )
        if manifest != expected:
            raise ValueError("Prepared manifest differs from the pinned parent")

    @staticmethod
    def read(root, desc):
        if desc.get("record_path") != f"records/{desc['id']}.json":
            raise ValueError("Prepared record path differs from its scene")
        raw = (Path(root) / "manifests" / desc["record_path"]).read_bytes()
        if (
            len(raw) != desc["record_bytes"]
            or not 0 < len(raw) <= RECORD_LIMIT
            or (hashlib.sha256(raw).hexdigest() != desc["record_sha256"])
        ):
            raise ValueError(f"Prepared record SHA256/size differs: {desc['id']}")
        return json.loads(raw)

    def record(self, local, desc):
        name = desc["id"]
        parent_desc = self.descriptors[name]
        # Only serialization size/SHA change when training_windows is appended.
        if {
            k: v for k, v in desc.items() if k not in ("record_sha256", "record_bytes")
        } != {
            k: v
            for k, v in parent_desc.items()
            if k not in ("record_sha256", "record_bytes")
        }:
            raise ValueError(f"Prepared record descriptor differs from parent: {name}")
        original = self.read(self.source, parent_desc)
        expected = dict(original, training_windows=self.windows[name])
        actual = self.read(local, desc)
        if actual != expected:
            raise ValueError(f"Prepared record differs from parent/window plan: {name}")
        return actual


class VerifiedSemanticCache:
    """Memoize only after all current local bytes match the exact bundle SHA set."""

    def __init__(self, validator, files):
        self.validator, self.files = validator, files
        self.checked = set()

    def __call__(self, local, recipe):
        local = Path(local)
        started = time.monotonic()
        print(
            f"Input semantic validation: checking payload SHA; local={local}",
            flush=True,
        )
        bundle = read_bundle(local / "bundle.json", self.files, "fvtr-experiment-v1")
        verify_local(local, bundle)
        key = (str(local.resolve()), fingerprint(recipe), sha256(local / "bundle.json"))
        if key in self.checked:
            print(
                f"Input semantic validation reused: identical verified payload; local={local}",
                flush=True,
            )
            return
        self.validator(local, recipe)
        self.checked.add(key)
        print(
            f"Input semantic validation finished: elapsed_seconds={time.monotonic() - started:.1f}; local={local}",
            flush=True,
        )
